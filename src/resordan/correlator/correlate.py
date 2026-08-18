import numpy as np
from radardef.tools.mpi_tools import CommBar, CommMock, CommObject
from sorts import propagator
from sorts.population import Population
from sorts.space_object import SpaceObject

from resordan.correlator.types import Measurement, PropagationFunc


def default_propagation_handling(obj: SpaceObject, t):
    """
    Get states for time t
    """
    prop = propagator.Sgp4(settings=propagator.Sgp4Settings(out_frame="ITRS"))

    states = prop.propagate(obj, t)
    return states


def within_field_of_view(states, rx, tx):
    if len(states.shape) > 2:
        size = np.prod(states.shape[2:])
        shape = states.shape
        states.shape = states.shape[:2] + (size,)
        ok = [
            np.logical_and(
                rx.field_of_view(states[:, :, 0]),
                tx.field_of_view(states[:, :, 0]),
            )
        ]
        for j in range(1, size):
            ok += [
                np.logical_and(
                    rx.field_of_view(states[:, :, j]),
                    tx.field_of_view(states[:, :, j]),
                )
            ]
        ok = np.stack(ok, axis=1)
        states.shape = shape
        ok.shape = shape[1:]
    else:
        ok = np.logical_and(
            rx.field_of_view(states),
            tx.field_of_view(states),
        )
    return ok


def residual_distribution_metric(r, v, r_ref, v_ref, **kwargs):
    """Using the simulated and the measured ranges and rage-rates calculate a de-correlation metric.

    :param numpy.ndarray t: Times in seconds corresponding to measurement and object simulated data.
    :param numpy.ndarray r: Measured ranges in meters
    :param numpy.ndarray v: Measured rage-rates in meters per second
    :param numpy.ndarray r_ref: Object simulated ranges in meters
    :param numpy.ndarray v_ref: Object simulated rage-rates in meters per second
    :return: Metric value, smaller values indicate better match.
    :rtype: float
    """
    residual_r_mu = np.mean(r_ref - r)
    residual_v_mu = np.mean(v_ref - v)

    metric = np.abs(residual_r_mu) + np.abs(residual_v_mu)

    return metric


def estimated_measurements(state_ecef, rx_ecef, tx_ecef):
    index_tuple = (slice(None),) + tuple(None for x in range(len(state_ecef.shape) - 1))

    r_tx = tx_ecef[index_tuple] - state_ecef[:3, :, ...]
    r_rx = rx_ecef[index_tuple] - state_ecef[:3, :, ...]

    r_tx_n = np.linalg.norm(r_tx, axis=0)
    r_rx_n = np.linalg.norm(r_rx, axis=0)
    r_sim = r_tx_n + r_rx_n

    v_tx = -np.sum(r_tx * state_ecef[3:, :, ...], axis=0) / r_tx_n
    v_rx = -np.sum(r_rx * state_ecef[3:, :, ...], axis=0) / r_rx_n

    v_sim = v_tx + v_rx

    return r_sim, v_sim


def correlate(
    measurements: list[Measurement],
    population: Population,
    n_closest: int = 1,
    propagation_handling: PropagationFunc = default_propagation_handling,
    progress: CommBar | bool = False,
    comm: CommObject = CommMock(),
) -> None:
    if n_closest > len(population):
        raise ValueError(
            f"Cannot generate n_closest={n_closest} greater than population size {len(population)}"
        )

    if progress:
        progress_bar = CommBar(
            desc="Correlating",
            tot=len(population),
            parent_progress=progress if isinstance(progress, CommBar) else None,
        )
    else:
        progress_bar = None

    # Go through each object in population:
    for space_object in population:
        # Alternative for efficency;
        #   Get space objest state for all ts from measurements and then index from it,
        best_correlations = []
        for measurement in measurements:
            space_object_state = propagation_handling(
                space_object, measurement.t + measurement.epoch.timestamp()
            )
            # TODO: How to handle if different tx and rx (whole system)
            rx_ecef = tx_ecef = measurement.radar_system.ecef
            visual_indices = within_field_of_view(
                space_object_state, measurement.radar_system, measurement.radar_system
            )

            if len(visual_indices.shape) > 1:
                visual_indices = np.sum(visual_indices, axis=tuple(range(1, len(visual_indices.shape)))) > 0

            r_est, v_est = estimated_measurements(
                space_object_state[:, visual_indices, ...], rx_ecef, tx_ecef
            )
            if visual_indices.size > 0:
                match = residual_distribution_metric(
                    measurement.range[visual_indices],
                    measurement.velocity[visual_indices],
                    r_est[visual_indices],
                    v_est[visual_indices],
                )

            else:
                match = 0

            best_correlations.append(
                (
                    measurement,
                    {
                        "object_id": space_object.object_id,
                        "match": match,
                        "visual_indicies": visual_indices,
                        "states": space_object_state,
                        "r_ref": r_est,
                        "v_ref": v_est,
                    },
                )
            )

            # Sort list and only keep n_closest correlations
            best_correlations.sort(key=lambda x: x[1]["match"], reverse=True)
            if len(best_correlations) > n_closest:
                best_correlations.pop()

        if progress_bar:
            progress_bar.update(1)

    if progress_bar:
        progress_bar.close()
