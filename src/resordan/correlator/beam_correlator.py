#!/usr/bin/env python

import datetime as dt
from pathlib import Path
from typing import Any

import h5py
import hardtarget
import numpy as np
import numpy.typing as npt
import scipy.stats as st
import sorts
from astropy.time import Time
from hardtarget.target_estimation.gmf.types import GMFCfgParams, GMFProParams
from hardtarget.target_estimation.types import MFOutArgs
from radardef import RadarStation
from radardef.tools.mpi_tools import CommBar, CommMock, CommObject
from radardef.types import ExpDef
from scipy.optimize import curve_fit
from sorts.space_object import SpaceObject

from resordan.correlator.correlate import correlate_population
from resordan.correlator.types import Correlation, Measurement

# from resordan.plot.plot_beam_correlator import plot_analysis

"""
Correlation analysis between radar measurements and a catalogue of know objetcs.
This analysis attemps to attribute measurements to objects from a given catalogue.
This annalysis use a bi-modal distributin approach to select correlated objects.

Example:
"python beam_correlator.py eiscat_uhf \t #
    ~/path/to/spacetrack.tles \t # catalogue. Data 24h prior the experiment
    ~/path/to/leo_events.h5 \t # input
    ~/path/to/correlated_data.h5 -c # output"

"mpirun -n 6 ./beam_correlator.py eiscat_esr ~/data/{spacetrack.tles,leo.h5,correlation.h5} -c"
"""

# dtype for residuals
res_t = np.dtype(
    [("dr", np.float64), ("dv", np.float64), ("metric", np.float64), ("jitter_index", np.float64)]
)

t_jitter = np.linspace(-5, 5, num=11)

try:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
except ImportError:
    comm = None


def default_propagation_handling(obj: SpaceObject, t: npt.NDArray):
    """
    Get states for time t
    """
    prop = sorts.propagator.Sgp4(settings=sorts.propagator.Sgp4Settings(out_frame="ITRS"))

    states = prop.propagate(obj, t)
    return states


def jitter_propagation_handling(obj: SpaceObject, t, t_measurement_indices, measurements):
    """
    Get states for t_jitter
    """
    t_get = t[:, None] + t_jitter[None, :]

    ret_shape = t_get.shape
    t_get.shape = (t_get.size,)

    states = default_propagation_handling(obj, t_get, t_measurement_indices, measurements)
    states.shape = (6,) + ret_shape

    return states


def vector_diff_metric(
    t: npt.NDArray, r: npt.NDArray, v: npt.NDArray, r_ref: npt.NDArray, v_ref: npt.NDArray, **kwargs: Any
) -> npt.NDArray:
    """
    eq 1 of Kastinen et al. 2023, Acta Atronautica
    Return a vector of residuals for range and range rate
    """
    r_std = kwargs.get("r_std", None)
    v_std = kwargs.get("v_std", None)
    dr_scale = kwargs.get("dr_scale", 1)  # Should be configurable
    dv_scale = kwargs.get("dv_scale", 0.2)  # Should be configurable  create config?

    index_tuple = (slice(None),) + tuple(None for x in range(len(r_ref.shape) - 1))

    dr = r_ref - r[index_tuple]
    dv = v_ref - v[index_tuple]
    if r_std is not None:
        dr /= r_std[index_tuple]
    if v_std is not None:
        dv /= v_std[index_tuple]

    dr_scaled = dr / dr_scale
    dv_scaled = dv / dv_scale
    dr_mean_sq = np.mean(dr_scaled**2, axis=-1)
    dv_mean_sq = np.mean(dv_scaled**2, axis=-1)

    metric = np.sqrt(dr_mean_sq + dv_mean_sq)

    return metric


def save_correlated_data(
    out_pth, indices, metric, correlated_data, measurements, select, not_select, meta=None, save_states=False
):

    print(f"Saving correlation data to {out_pth}")
    out_pth.parent.mkdir(exist_ok=True, parents=True)
    with h5py.File(out_pth, "w") as ds:
        match_index = np.arange(indices.shape[0])
        observation_index = np.arange(indices.shape[1])

        # Create global attributes for dataset
        if meta is not None:
            for key in meta:
                ds.attrs[key] = meta[key]

        ds["object_index"] = np.array(list(correlated_data.keys()))
        ds_obj_ind = ds["object_index"]
        ds_obj_ind.make_scale("object_index")
        ds_obj_ind.attrs["long_name"] = "Object index in the used population"

        ds["correlated"] = select  # this
        ds_selected = ds["correlated"]
        ds_selected.make_scale("correlated")
        ds_selected.attrs["long_name"] = "correlated objects of the population, select"

        ds["uncorrelated"] = not_select
        ds_not_selected = ds["uncorrelated"]
        ds_not_selected.make_scale("uncorrelated")
        ds_not_selected.attrs["long_name"] = "uncorrelated objects of the population, no selected"

        cartesian_pos = ds.create_dataset(
            "cartesian_pos_axis",
            data=[s.encode() for s in ["x", "y", "z"]],
        )
        cartesian_pos.make_scale("cartesian_pos_axis")
        cartesian_pos.attrs["long_name"] = "Cartesian position axis names"

        cartesian_vel = ds.create_dataset(
            "cartesian_vel_axis",
            data=[s.encode() for s in ["vx", "vy", "vz"]],
        )
        cartesian_vel.make_scale("cartesian_vel_axis")
        cartesian_vel.attrs["long_name"] = "Cartesian velocity axis names"

        ds["maching_rank"] = match_index
        ds_mch_ind = ds["maching_rank"]
        ds_mch_ind.make_scale("maching_rank")
        mrln = "Matching rank numbering from best, lowest, to worst, hightest rank"
        ds_mch_ind.attrs["long_name"] = mrln

        ds["observation_index"] = observation_index  # this
        ds_obs_ind = ds["observation_index"]
        ds_obs_ind.make_scale("observation_index")
        ds_obs_ind.attrs["long_name"] = "Observation index in the input radar data"

        def _create_ia_var(base, name, long_name, data, scales, units=None):
            base[name] = data.copy()
            var = base[name]
            for ind in range(len(scales)):
                var.dims[ind].attach_scale(scales[ind])
            var.attrs["long_name"] = long_name
            if units is not None:
                var.attrs["units"] = units

        scales = [ds_mch_ind, ds_obs_ind]

        _create_ia_var(
            ds,
            "matched_object_index",
            "Index of the correlated object",
            # this
            indices,
            scales,
        )
        _create_ia_var(
            ds, "matched_object_metric", "Correlation metric for correlated object", metric, scales
        )
        _create_ia_var(
            ds,
            "matched_object_time",
            "Time of correlation",
            # this
            measurements[0]["times"].unix,
            [ds_obs_ind],
            units="unix",
        )

        # We currently only supply one dat dict to the correlator
        msi = 0  # measurement set index

        def stacker(x, key):
            return np.stack([val[msi][key] for val in x.values()], axis=0)

        scales = [ds_obj_ind, ds_obs_ind]
        _create_ia_var(
            ds, "simulated_range", "Simulated range", stacker(correlated_data, "r_ref"), scales, units="m"
        )
        _create_ia_var(
            ds,
            "simulated_range_rate",
            "Simulated range rate",
            stacker(correlated_data, "v_ref"),
            scales,
            units="m/s",
        )
        _create_ia_var(
            ds,
            "simulated_correlation_metric",
            "Calculated metric for simulated ITRS state",
            stacker(correlated_data, "match"),
            scales,
        )

        if save_states:
            # TODO - this probably could be done once, and then the array could be
            # copied if two independent indstancs are needed?
            def as_array(correlated_data):
                values = [val[msi]["states"][:3, ...].T for val in correlated_data.values()]
                return np.stack(values, axis=0)

            _create_ia_var(
                ds,
                "simulated_position",
                "Simulated ITRS positions",
                as_array(correlated_data),
                scales + [cartesian_pos],
                units="m",
            )
            _create_ia_var(
                ds,
                "simulated_velocity",
                "Simulated ITRS velocities",
                as_array(correlated_data),
                scales + [cartesian_vel],
                units="m/s",
            )


def bimodal(x, mu1, sigma1, A1, mu2, sigma2, A2):
    """
    Computes a bimodal distribution
    """
    return st.norm.pdf(x, mu1, sigma1) * np.abs(A1) + st.norm.pdf(x, mu2, sigma2) * np.abs(A2)


def population_analysis(
    correlations: list[Correlation],
    threshold=None,
):
    """
    Analyse the two distinct populations generated by the correlation

    ---------------
    Treshold = 'Treshold in elliptical distance to choose correlations'
    format = 'saved figure format'
    """

    if threshold is not None:
        threshold *= 1e-3

    # Loading metric data (should be measurements x top_n in shape...)
    m = np.array([corr.match for corrs in correlations for corr in corrs.correlations])
    print(m.shape)
    m = correlations[0].correlations[0].match
    log10_elip_dst = np.log10(m[np.logical_not(np.isnan(m))])
    num = int(np.round(np.sqrt(len(log10_elip_dst))))

    if num < 10:
        if threshold is None:
            print("treshold cannot be automatically determined: defaulting to 1")
            threshold = 10.0  # TODO: SHould be dependent on the weights and more.. default 10?
        threshold_est = None
    else:
        count, bins = np.histogram(log10_elip_dst, num)
        bin_centers = (bins[1:] + bins[:-1]) * 0.5

        start = (
            0,
            np.std(log10_elip_dst) * 0.5,
            np.max(count) * 0.5,
            np.max(bin_centers),
            np.std(log10_elip_dst) * 0.5,
            np.max(count) * 0.5,
        )
        params, cov = curve_fit(bimodal, bin_centers, count, start, maxfev=100000)

        # this is intersection and is better estimate i think
        log_threshold_sample = np.linspace(params[0], params[3], 1000)
        log_threshold_intersection = np.argmin(bimodal(log_threshold_sample, *params))
        threshold_est = 10 ** log_threshold_sample[log_threshold_intersection]

    # selection
    if threshold is None:
        threshold_ = threshold_est
    else:
        threshold_ = threshold

    select = np.logical_and(
        m < threshold_,
        np.logical_not(np.isnan(m)),
    ).flatten()
    not_select = np.logical_not(select)

    return select, not_select


def radar_sd_correlator(
    radar_station: RadarStation,
    catalog: str | Path,
    events_dir: str | Path,
    output: str | Path,
    clobber: bool = False,
    jitter: bool = False,
    savestates: bool = False,
    rangeratescaling: float = 0.2,
    rangescaling: float = 1.0,  # Make configurable instead??
    targetepoch: str | dt.datetime | dt.date | npt.NDArray | None = None,
    progress: CommBar | bool = False,
    comm: CommObject = CommMock(),
):
    """
    Compute Radar Cross Section and estimate SNR and diameter from measured SNR

    Params
    ------

    radarid: (str)
        identifier for radarsystem
    catalog: (str)
        path to TLE file
    clustered_events: (str)
        path to directory with pickled detection files
    output: (str)
        path to output directory

    """

    tle_pth = Path(catalog).resolve()
    output = Path(output).resolve()
    events_dir = Path(events_dir).resolve()

    if comm.rank == 0:
        events = [event for event in events_dir.iterdir() if event.is_dir]
        measurements = []
        for event in events:
            event_data: tuple[MFOutArgs, ExpDef, GMFCfgParams, GMFProParams] = next(
                hardtarget.load_analysed_data(event)
            )
            event_output, exp, _, _ = event_data

            measurement = generate_measurement_point(
                data=event_output, exp_def=exp, radar=radar_station, measurement_path=event
            )
            if measurement:
                measurements.append(measurement)

        pop = sorts.population.tle_catalog(tle_pth, degrees=True)

    else:
        measurements = pop = None

    measurements = comm.bcast(measurements, root=0)
    pop = comm.bcast(pop, root=0)

    # choosing TLEs close to the observation window
    if isinstance(targetepoch, str):
        targetepoch = Time(targetepoch, format="iso", scale="utc")
    else:
        targetepoch = Time(targetepoch, scale="utc")
    pop.unique(target_epoch=targetepoch.mjd)
    pop.out_frame = "ITRS"

    if jitter:
        propagation_handling = jitter_propagation_handling
    else:
        propagation_handling = default_propagation_handling

    # Correlate all objects in the catalogue

    if progress:
        progress_bar = CommBar(
            desc="Correlating measurements with population",
            tot=len(measurements),
            parent_progress=progress if isinstance(progress, CommBar) else None,
        )
    else:
        progress_bar = None

    correlations = []
    measurements = measurements[comm.rank : len(measurements) : comm.size]
    for measurement in measurements:
        correlations.append(
            correlate_population(
                measurement=measurement,
                population=pop,
                n_closest=3,
                propagation_handling=propagation_handling,
                metric=vector_diff_metric,
                progress=progress_bar if comm.size == 1 and progress_bar else False,
            )
        )

        if progress_bar:
            progress_bar.update(1)
            progress_bar.clear_sub_tasks()

    if progress_bar:
        progress_bar.close()
    else:
        comm.barrier()

    if comm.size > 1:
        gathered = comm.allgather(correlations)
        correlations = [item for sublist in gathered for item in sublist]
        print(f"\n\n[rank {comm.rank}] Gathered done!\n\n", flush=True)
        # FASTNAR HÄR!!!
    if comm.rank == 0:
        # Bi-modal distribution approach to select correlated objects
        print("\n\\POPULATION ANALYSIS \n\n")

        select, not_select = population_analysis(
            correlations,
            threshold=None,
        )

        # Save data
        if comm.rank == 0:
            save_correlated_data(
                output,
                indices,
                metric,
                correlated_data,
                measurements,
                select,
                not_select,
                meta=dict(
                    radar_name=radarid,
                    tx_lat=radar.lat,
                    tx_lon=radar.lon,
                    tx_alt=radar.alt,
                    rx_lat=radar.lat,
                    rx_lon=radar.lon,
                    rx_alt=radar.alt,
                    range_scaling=dr_scale,
                    range_rate_scaling=dv_scale,
                ),
                save_states=savestates,
            )


def generate_measurement_point(
    data: MFOutArgs, exp_def: ExpDef, radar: RadarStation, measurement_path: Path
) -> Measurement | None:

    indicies = data.snr_vec > 15  # TODO fix limit

    if np.sum(indicies) == 0:
        return None

    return Measurement(
        range=data.r_vec[indicies],
        velocity=data.v_vec[indicies],
        t=data.t[indicies],
        epoch=dt.datetime.fromtimestamp(data.epoch_us * 1e-6, dt.timezone.utc),
        path=measurement_path,
        exp_def=exp_def,
        radar_system=radar,
    )
