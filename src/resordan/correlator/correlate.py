import logging
from contextlib import contextmanager
from typing import Any

import numpy as np
import numpy.typing as npt
from radardef.radar_station import RadarStation
from radardef.tools.mpi_tools import CommBar, CommMock, CommObject
from sorts import propagator
from sorts.population import Population
from sorts.space_object import SpaceObject

from resordan.correlator.types import Correlation, Match, Measurement, Metric, PropagationFunc, StateValidity


def default_propagation_handling(obj: SpaceObject, t):
    """
    Get states for time t
    """
    prop = propagator.Sgp4(settings=propagator.Sgp4Settings(out_frame="ITRS"))

    states = prop.propagate(obj, t)
    return states


def within_field_of_view(
    states: npt.NDArray, rx: RadarStation, tx: RadarStation, **kwargs: Any
) -> npt.NDArray:
    if len(states.shape) > 2:
        size = int(np.prod(states.shape[2:]))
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


def residual_distribution_metric(
    t: npt.NDArray, r: npt.NDArray, v: npt.NDArray, r_ref: npt.NDArray, v_ref: npt.NDArray, **kwargs
):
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


class SuppressDecayedFilter(logging.Filter):
    def filter(self, record):
        # Block only the specific decay message
        return "mrt is less than 1.0" not in record.getMessage()


@contextmanager
def suppress_sgp4_decay():
    logger = logging.getLogger("sorts.propagator.pysgp4")
    decay_filter = SuppressDecayedFilter()
    logger.addFilter(decay_filter)
    try:
        yield
    finally:
        logger.removeFilter(decay_filter)


def correlate_population(
    measurement: Measurement,
    population: Population,
    n_closest: int = 1,
    propagation_handling: PropagationFunc = default_propagation_handling,
    state_validity: StateValidity = within_field_of_view,
    metric: Metric = residual_distribution_metric,
    progress: CommBar | bool = False,
    comm: CommObject = CommMock(),
) -> Correlation:
    if n_closest > len(population):
        raise ValueError(
            f"Cannot generate n_closest={n_closest} greater than population size {len(population)}"
        )

    if progress:
        progress_bar = CommBar(
            desc="Space objects to measurement matching",
            tot=len(population),
            parent_progress=progress if isinstance(progress, CommBar) else None,
        )
    else:
        progress_bar = None

    top_matches: list[Match] = []
    with suppress_sgp4_decay():  # Block annoying decay messages
        for space_object in population:
            space_object_state = propagation_handling(
                space_object, measurement.t + measurement.epoch.timestamp()
            )
            # TODO: How to handle if different tx and rx (whole system)
            rx_ecef = tx_ecef = measurement.radar_system.ecef
            valid_indices = state_validity(
                space_object_state, measurement.radar_system, measurement.radar_system
            )

            if len(valid_indices.shape) > 1:
                valid_indices = np.sum(valid_indices, axis=tuple(range(1, len(valid_indices.shape)))) > 0

            r_ref, v_ref = estimated_measurements(space_object_state[:, valid_indices, ...], rx_ecef, tx_ecef)
            if valid_indices.size > 0:
                match_value = metric(
                    t=measurement.t[valid_indices],
                    r=measurement.range[valid_indices],
                    v=measurement.velocity[valid_indices],
                    r_ref=r_ref[valid_indices],
                    v_ref=v_ref[valid_indices],
                )

                match = Match(
                    object_id=space_object.object_id,
                    match=match_value,
                    date=measurement.epoch,
                    valid_indices=valid_indices,
                    r_est=r_ref,
                    v_est=v_ref,
                    states=space_object_state,
                    r_meas=measurement.range,
                    v_meas=measurement.velocity,
                )

                top_matches.append(match)

            # Sort list and only keep n_closest correlations
            top_matches.sort(key=lambda x: x.match, reverse=True)
            if len(top_matches) > n_closest:
                top_matches.pop()

            if progress_bar:
                progress_bar.update(1)

    if progress_bar:
        progress_bar.close()

    return Correlation(
        measurement=measurement, tle_path="TODO", correlations=top_matches, n_closest=n_closest
    )
