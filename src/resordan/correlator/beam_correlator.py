#!/usr/bin/env python

import datetime as dt
from pathlib import Path
from typing import Optional

import h5py
import hardtarget
import numpy as np
import numpy.typing as npt
import radardef
import scipy.stats as st
import sorts
from astropy.time import Time
from hardtarget.target_estimation.gmf.types import GMFCfgParams, GMFProParams
from hardtarget.target_estimation.types import MFOutArgs
from radardef import RadarStation
from radardef.tools.mpi_tools import CommMock, CommObject
from radardef.types import ExpDef
from scipy.optimize import curve_fit
from sorts.space_object import SpaceObject
from typing_extensions import Any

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


def default_propagation_handling(obj: SpaceObject, t, t_measurement_indices, measurements):
    """
    Get states for time t
    """
    prop = sorts.propagator.Sgp4(
        settings=sorts.propagator.Sgp4Settings(
            out_frame="ITRS",
        )
    )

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


def vector_diff_metric(t, r, v, r_ref, v_ref, **kwargs):
    """
    eq 1 of Kastinen et al. 2023, Acta Atronautica
    Return a vector of residuals for range and range rate
    """
    r_std = kwargs.get("r_std", None)
    v_std = kwargs.get("v_std", None)

    index_tuple = (slice(None),) + tuple(None for x in range(len(r_ref.shape) - 1))

    base_shape = r_ref.shape
    ret = np.empty(base_shape, dtype=res_t)

    ret["dr"] = r_ref - r[index_tuple]
    ret["dv"] = v_ref - v[index_tuple]
    if r_std is not None:
        ret["dr"] /= r_std[index_tuple]
        ret["dv"] /= v_std[index_tuple]

    ret["metric"] = np.hypot(
        ret["dr"] / kwargs["dr_scale"],
        ret["dv"] / kwargs["dv_scale"],
    )

    # Reduce jitter if it exists
    if len(base_shape) > 1:
        ret.shape = (base_shape[0], np.prod(base_shape[1:]))
        inds = np.argmin(ret["metric"], axis=1)
        ret = ret[np.arange(base_shape[0]), inds]
        ret["jitter_index"] = inds
    else:
        ret["jitter_index"] = np.nan

    return ret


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
    name,
    metric,
    measurements,
    out_path,
    threshold=None,
    range_rate_scaling=None,
    range_scaling=None,
    format=None,
):
    """
    Analyse the two distinct populations generated by the correlation

    ---------------
    Treshold = 'Treshold in elliptical distance to choose correlations'
    format = 'saved figure format'
    """
    # setting basic parameters
    if range_scaling is None:
        scale_x = 1.0
    else:
        scale_x = range_scaling
    if range_rate_scaling is None:
        scale_y = 0.2
    else:
        scale_y = range_rate_scaling
    if threshold is not None:
        threshold *= 1e-3
    if format is None:
        format = "png"

    # Loading metric data
    x = metric["dr"] * 1e-3
    y = metric["dv"] * 1e-3
    m = metric["metric"] * 1e-3
    inds = np.logical_not(np.logical_or(np.isnan(x), np.isnan(y)))
    xp = x[inds]
    yp = y[inds]

    log10_elip_dst = np.log10(m[np.logical_not(np.isnan(m))])
    num = int(np.round(np.sqrt(len(log10_elip_dst))))

    if num < 10:
        if threshold is None:
            print("treshold cannot be automatically determined: defaulting to 1")
            threshold = 1.0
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
        params, cov = curve_fit(bimodal, bin_centers, count, start)

        # this is intersection and is better estimate i think
        log_threshold_sample = np.linspace(params[0], params[3], 1000)
        log_threshold_intersection = np.argmin(bimodal(log_threshold_sample, *params))
        threshold_est = 10 ** log_threshold_sample[log_threshold_intersection]
        # threshold_est = 10**((params[0] + params[3])*0.5)

        print(f"ESTIMATED threshold: {threshold_est * 1e3}")

    # Loading clustering data
    r = measurements[0]["r"] / 2 / 1e3
    v = measurements[0]["v"] / 2 / 1e3
    t = measurements[0]["t"]
    epoch = measurements[0]["epoch"]
    t = t - t.min()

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

    if num < 10:
        plot_analysis(
            name,
            metric,
            epoch,
            xp,
            yp,
            scale_x,
            scale_y,
            threshold,
            threshold_,
            threshold_est,
            log10_elip_dst,
            r,
            t,
            v,
            select,
            not_select,
            out_path,
            format,
            None,
            None,
            None,
        )
    else:
        plot_analysis(
            name,
            metric,
            epoch,
            xp,
            yp,
            scale_x,
            scale_y,
            threshold,
            threshold_,
            threshold_est,
            log10_elip_dst,
            r,
            t,
            v,
            select,
            not_select,
            out_path,
            format,
            num,
            bins,
            params,
        )

    return select, not_select


def radar_sd_correlator(
    radarid,
    catalog,
    events_dir: str | Path,
    output: str | Path,
    clobber: bool = False,
    jitter: bool = False,
    savestates: bool = False,
    rangeratescaling: float = 0.2,
    rangescaling: float = 1.0,
    targetepoch: Optional[str | dt.datetime | dt.date | npt.NDArray] = None,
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

    dv_scale = rangeratescaling
    dr_scale = rangescaling
    meta_vars = ["r", "v", "dr_scale", "dv_scale"]

    radar = radardef.radar_stations.eiscat.EiscatVHF()
    # for station in radar.rx + radar.tx:
    #    station.min_elevation = 0

    tle_pth = Path(catalog).resolve()
    output = Path(output).resolve()
    events_dir = Path(events_dir).resolve()

    events = [event for event in events_dir.iterdir() if event.is_dir]
    measurements = []
    for event in events:
        try:
            event_data: tuple[MFOutArgs, ExpDef, GMFCfgParams, GMFProParams] = list(
                hardtarget.load_analysed_data(event)
            )[0]
        except:
            continue
        event_output, exp, _, _ = event_data
        measurement = generate_measurement_point(
            data=event_output, exp_def=exp, radar=radar, dr_scale=dr_scale, dv_scale=dv_scale
        )
        measurements.append(measurement)

    print("Loading TLE population")
    pop = sorts.population.tle_catalog(tle_pth, degrees=True)
    if targetepoch is not None:
        targetepoch = Time(targetepoch, format="iso", scale="utc").mjd

    # choosing TLEs close to the observation window
    pop.unique(target_epoch=targetepoch)

    # correlate requires output in ECEF
    pop.out_frame = "ITRS"
    print(f"Population size: {len(pop)}")
    print("Correlating measurements and population")

    if output.is_file() and not clobber:
        print("Loading correlation data from cache")
        with h5py.File(output, "r") as hf:
            metric = hf["matched_object_metric"]
            indices = hf["matched_object_index"]
            cdat = hf["object_index"]
            metric = metric[:]
            indices = indices[:]
            cdat = cdat[:]
    else:
        comm.barrier()

        if jitter:
            propagation_handling = jitter_propagation_handling
        else:
            propagation_handling = default_propagation_handling

        # Correlate all objects in the catalogue
        indices, metric, correlated_data = sorts.correlate(
            measurements=measurements,
            population=pop,
            n_closest=1,  # Number of closest matches to save
            meta_variables=meta_vars,
            metric=vector_diff_metric,
            sorting_function=lambda x: np.argsort(x["metric"], axis=0),
            metric_dtype=res_t,
            metric_reduce=None,
            scalar_metric=False,
            propagation_handling=propagation_handling,
            MPI=comm.size > 1,
            save_states=savestates,
        )

        # Bi-modal distribution approach to select correlated objects
        select, not_select = population_analysis(
            radarid,
            metric,
            measurements,
            output,
            threshold=None,
            range_rate_scaling=None,
            range_scaling=None,
            format=None,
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

    if comm.rank == 0:
        print("Individual measurement match metric:")
        for mind, (ind, dst) in enumerate(zip(indices.T, metric.T)):
            print(f"measurement = {mind}")
            for res in range(len(ind)):
                msg = (
                    f"-- result rank = {res}",
                    f" | object ind = {ind[res]}",
                    f" | metric = {dst[res]}",
                    f" | obj = {pop['oid'][ind[res]]}",
                )
                print(msg)


def generate_measurement_point(
    data: MFOutArgs,
    exp_def: ExpDef,
    radar: RadarStation,
    dr_scale: Optional[float] = None,
    dv_scale: Optional[float] = None,
) -> dict[str, Any]:
    measurement = {
        "r": data.r_vec,  # two way
        "v": data.v_vec,  # two way
        "t": data.t,
        "times": Time(data.t, format="unix", scale="utc"),
        "epoch": Time(data.epoch_us * 1e-6, format="unix", scale="utc"),
        "tx": sorts.radar.TX(
            lat=radar.lat,
            lon=radar.lon,
            alt=radar.alt,
            min_elevation=0,  # TODO
            beam=radar.beam,
            power=radar.power,
            bandwidth=1 / (exp_def.baud_length_usec * 1e-6),  # TODO WRONG
            duty_cycle=0.1,  # TODO WRONG
            pulse_length=(exp_def.t_tx_end_usec - exp_def.t_tx_start_usec) * 1e-6,
            ipp=exp_def.t_ipp_usec * 1e-6,
            n_ipp=len(data.t),
            frequency=exp_def.radar_frequency * 1e6,
            beam_parameters=radar.beam_parameters,
        ),
        "rx": sorts.radar.RX(
            lat=radar.lat,
            lon=radar.lon,
            alt=radar.alt,
            min_elevation=0,  # TODO
            beam=radar.beam,
            noise=1,  # TODO,
            frequency=exp_def.radar_frequency * 1e6,
            beam_parameters=radar.beam_parameters,
        ),
        "measurement_num": len(data.t),
    }

    if dr_scale:
        measurement["dr_scale"] = dr_scale

    if dv_scale:
        measurement["dv_scale"] = dv_scale

    return measurement
