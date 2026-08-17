import datetime as dt
import itertools
import logging
import warnings
from pathlib import Path

import hardtarget
import numpy as np
import numpy.typing as npt
from hardtarget.constants import Impl
from hardtarget.process.configuration import extract_config_from_dict, extract_config_section
from hardtarget.target_estimation.gmf.types import GMFCfgParams, GMFProParams
from hardtarget.target_estimation.types import MFOutArgs
from hardtarget.types import AnalysedResult
from radardef.components import DataLoader
from radardef.tools.mpi_tools import CommBar, CommMock, CommObject
from radardef.types import ExpDef

from resordan.clustering.types import Cluster, DetectorConfig, Event
from resordan.data_handling.store_data import store_cluster

logger = logging.getLogger(__name__)


def is_event_detected(
    r: npt.NDArray, v: npt.NDArray, a: npt.NDArray, t: npt.NDArray, cfg: DetectorConfig
) -> bool:
    """
    Run a polynomial fit on the range, velocity and acceleration to determine if it is valid event or not.

    Args:
        r: range samples
        v: velocity samples
        a: acceleration samples
        t: timepoint of each samples
        cfg: detector configurations

    Returns
        If an event is detected based on the output from the polynomial loss.

    """
    if t.size < cfg.min_n_samples:
        logger.warning(f"Not enough samples for polynomial fit ({t.size}).")
        return False

    # TODO: Check shapes
    # TODO: using stats to better the selection of events?
    # r_poly, r_stats = np.polynomial.Polynomial.fit(t, r, 2, full=True)
    # v_poly, v_stats = np.polynomial.Polynomial.fit(t, v, 1, full=True)
    # a_poly, a_stats = np.polynomial.Polynomial.fit(t, a, 0, full=True)

    # Fit polynomials: assuming the object has constant acceleration
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", np.exceptions.RankWarning)
        r_poly = np.polynomial.Polynomial.fit(t, r, 2)
        v_poly = np.polynomial.Polynomial.fit(t, v, 1)
        a_poly = np.polynomial.Polynomial.fit(t, a, 0)

    cr1: np.float64
    cr2: np.float64
    cr0, cr1, cr2 = r_poly.coef  # type: ignore[assignment]

    cv0: np.float64
    cv1: np.float64
    cv0, cv1 = v_poly.coef  # type: ignore[assignment]
    ca0 = a_poly.coef[0]

    # Compute loss from polynomial coefficients
    coef_loss_range_rate = np.abs(cr1 - cv0)
    coef_loss_acceleration = np.abs(2 * cr2 - cv1) + np.abs(2 * cr2 - ca0) + np.abs(cv1 - ca0)
    coef_loss = cfg.loss_weights[0] * coef_loss_range_rate + cfg.loss_weights[1] * coef_loss_acceleration

    logger.info(
        "Polynomial coefficient losses: "
        f"range_rate={coef_loss_range_rate}, "
        f"acceleration={coef_loss_acceleration}, "
        f"weighted_total={coef_loss}."
    )
    # Threshold loss (determine if this is a detected object)
    detected = coef_loss < cfg.loss_threshold
    return detected


def event_windows(r_vec: npt.NDArray, snr: npt.NDArray, cfg: DetectorConfig) -> list[npt.NDArray]:
    """
    Splits the data into windows of possible detected objects and range differences.

    Args:
        r_vec: Range vector
        snr: Signal to noise ratio per range
        cfg: configuration parameters

    Returns
        List of windows, where each windows is a numpy array of the grouped samples,


    """
    # Threshold SNR to get detection candidates
    snrdb = 10 * np.log10(snr)
    detected_inds = np.where(snrdb > cfg.snr_db_threshold)[0]

    if detected_inds.size < cfg.min_n_samples:
        logger.warning("No detections found.")
        return []
    else:
        logger.info(f"Found {detected_inds.size} timesteps with SNR > {cfg.snr_db_threshold} dB.")

    # Split windows based on if there is a to large gap between detections

    indicies_diff = np.diff(detected_inds)
    ipp_split = indicies_diff >= cfg.split_ipp_diff

    split_indicies = np.argwhere(ipp_split >= 1).flatten()
    ipp_windows = np.split(detected_inds, split_indicies + 1)

    windows = []

    for window in ipp_windows:
        if len(window) >= cfg.min_n_samples:
            # Split windows if there is a range gap within the window
            # r_meters = medfilt(r_vec[window].astype(int))  # Filter out temporary spikes
            r_meters = r_vec[window]
            r_diff = np.diff(r_meters)
            idx_splits = np.where(np.abs(r_diff) > cfg.split_range_diff)[0] + 1

            if idx_splits.size:
                sub_windows = np.split(window, idx_splits)
                for sub_window in sub_windows:
                    if len(sub_window) >= cfg.min_n_samples:
                        windows.append(sub_window)
            else:
                windows.append(window)

    return windows


def load_data(result: AnalysedResult, output: str | Path | None = None) -> MFOutArgs:
    """
    Load data from a general matched filter analysis based on if the data stored in ram or on disk.
    """

    if output:
        # No chunksize so will ju be one object
        echo_result: tuple[MFOutArgs, ExpDef, GMFCfgParams, GMFProParams] = list(
            hardtarget.load_analysed_data(result["file_dir"])
        )[0]
        gmf_out, exp, _, _ = echo_result
    else:
        # Gather data from echo search
        echo_result = hardtarget.stack_analysed_data(result["data"])
        gmf_out, exp, _, _ = echo_result

    return gmf_out


def extract_clustering_configurations(config: dict | Path | str) -> tuple[DetectorConfig, GMFCfgParams]:
    """
    From a path or dictionary extract the detection configuration and the general matched filter configuration.
    """

    if isinstance(config, Path) or isinstance(config, str):
        config = Path(config)
        detector_cfg = DetectorConfig(
            **extract_config_section(config, section="clustering", cfg_type=DetectorConfig)
        )
        gmf_cfg = GMFCfgParams(**extract_config_section(config, cfg_type=GMFCfgParams))
    else:
        detector_cfg = extract_config_from_dict(config, DetectorConfig)  # type: ignore[type-var]
        gmf_cfg = extract_config_from_dict(config, GMFCfgParams)

    return detector_cfg, gmf_cfg


def cluster_search(
    data: DataLoader,
    config: Path | dict | tuple[DetectorConfig, GMFCfgParams],
    start_time: np.datetime64 | float | str | dt.datetime | None = None,
    end_time: np.datetime64 | float | str | dt.datetime | None = None,
    relative_time: bool = False,
    progress: bool | CommBar = False,
    output: str | Path | None = None,
    implementation: Impl | None = None,
    comm: CommObject = CommMock(),
) -> tuple[Cluster, Path, Path]:
    """
    Gather cluster of resident space object events.

    Args:
        data: Data loader to raw data
        config: Path to configuration, dictionary of configuration paramters or a tuple of the configuration objects
        start_time (optional): Start time of analysis, datetime object, date string or seconds since epoch.
        end_time (optional): End time of analysis,datetime object, date string or seconds since epoch.
        relative_time (optional): If to use relative time, start and end time must be specified in ints or floats.
        progress (optional): If a progress bar should be visualized, if a comm object is used a sub bar will be created.
        output (optional): Output directory for the cluster, if None no files will be saved.
                           Path will be output/YYYY-MM-DD/HH-00-00/cluster
        comm (optional): Mpi communication object if analysis is expected to run on MPI or a specific Comm object.

    Returns:
        Cluster object, detailing each event and what time the cluster gathering spans over.

    """

    if isinstance(config, tuple):
        detector_cfg, gmf_cfg = config
    else:
        detector_cfg, gmf_cfg = extract_clustering_configurations(config)

    res = hardtarget.target_estimation(
        data=data,
        start_time=start_time,
        end_time=end_time,
        relative_time=relative_time,
        config=gmf_cfg,
        implementation=implementation,
        output=output,
        sub_directory="gmf_analysis",
        progress=progress,
        comm=comm,
    )

    if comm.rank == 0:
        gmf_out = load_data(res, output)
        r_vec = gmf_out.r_vec
        v_vec = gmf_out.v_vec
        a_vec = gmf_out.a_vec
        t = gmf_out.t
        snr = gmf_out.snr_vec
        epoch_us = gmf_out.epoch_us
    else:
        r_vec = v_vec = a_vec = t = snr = epoch_us = None

    r_vec = comm.bcast(r_vec, root=0)
    v_vec = comm.bcast(v_vec, root=0)
    a_vec = comm.bcast(a_vec, root=0)
    t = comm.bcast(t, root=0)
    snr = comm.bcast(snr, root=0)
    epoch_us = comm.bcast(epoch_us, root=0)

    windows = event_windows(r_vec, snr, detector_cfg)
    tot_windows = len(windows)
    windows = windows[comm.rank : tot_windows : comm.size]

    if progress:
        prog = CommBar(
            tot=tot_windows,
            desc="Polynomial fitting",
            parent_progress=progress if isinstance(progress, CommBar) else None,
        )
    else:
        prog = None

    events = []
    for window in windows:
        if is_event_detected(r_vec[window], v_vec[window], a_vec[window], t[window], detector_cfg):
            events.append(
                Event(
                    start_ipp=window[0] * gmf_cfg.n_ipp,
                    end_ipp=window[-1] * gmf_cfg.n_ipp,
                    event_indices=window,
                    event_date=np.datetime64(int(t[window[0]] * 1e6 + epoch_us), "us"),
                    event_search_executed=np.datetime64(dt.datetime.now()),
                    type="resident_space_object",
                )
            )

        if prog:
            prog.update(1)

    if prog:
        prog.close()

    # Gather events from all ranks
    if comm.size > 1:
        all_events = comm.gather(events, root=0)

        if comm.rank == 0:
            events = list(itertools.chain.from_iterable(all_events))  # type: ignore[arg-type]
        else:
            events = []

        events = comm.bcast(events, root=0)

    events.sort()
    if events:
        event_indicies = np.concatenate([event.event_indices for event in events])
    else:
        event_indicies = np.zeros((0,), dtype=np.int64)
    cluster = Cluster(
        events=events,
        event_indicies=event_indicies,
        config=(detector_cfg, gmf_cfg),
        exp_def=data.exp_def,
        clustering_start_us=(t[0] * 1e6 + epoch_us),
        clustering_end_us=(t[1] * 1e6 + epoch_us),
        file=data.path,
    )

    if comm.rank == 0 and output:
        output = Path(output)
        store_cluster(cluster, Path(output).resolve())

    return cluster, output, res["file_dir"]
