import datetime as dt
import itertools
import logging
from pathlib import Path
from typing import Optional

import hardtarget
import numpy as np
import numpy.typing as npt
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


def is_event_detected(gmf_data: MFOutArgs, inds: npt.NDArray, cfg: DetectorConfig) -> bool:
    """Run detection for a window of data."""
    if gmf_data.t.size < cfg.min_n_samples:
        logger.warning(f"Not enough samples for polynomial fit ({gmf_data.t.size}).")
        return False

    # TODO: Check shapes
    # TODO: using stats to better the selection of events?
    # r_poly, r_stats = np.polynomial.Polynomial.fit(t, r, 2, full=True)
    # v_poly, v_stats = np.polynomial.Polynomial.fit(t, v, 1, full=True)
    # a_poly, a_stats = np.polynomial.Polynomial.fit(t, a, 0, full=True)

    # Fit polynomials: assuming the object has constant acceleration
    r_poly = np.polynomial.Polynomial.fit(gmf_data.t[inds], gmf_data.r_vec[inds], 2)
    v_poly = np.polynomial.Polynomial.fit(gmf_data.t[inds], gmf_data.v_vec[inds], 1)
    a_poly = np.polynomial.Polynomial.fit(gmf_data.t[inds], gmf_data.a_vec[inds], 0)
    cr0, cr1, cr2 = r_poly.coef
    cv0, cv1 = v_poly.coef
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


def analyse_for_range_fragments(
    gmf_data: MFOutArgs, inds: npt.NDArray, split_time: float, cfg: DetectorConfig, exp_def: ExpDef
) -> list[Event]:

    events = []

    # Check for different ranges in one event
    r_round = np.round(gmf_data.r_vec[inds] / 1e3)
    bin_range = np.arange(np.nanmin(r_round), np.nanmax(r_round) + 2)
    hist, r_edge = np.histogram(r_round, bins=bin_range)
    idxh = np.where(hist > 0)[0]

    idx_delta = idxh[1:] - idxh[:-1]
    idx_win = np.where(np.abs(idx_delta) > 3)[0] + 1  # change
    idx_win = np.split(idxh, idx_win)

    to_sortime = []
    to_idx = []
    for idxw in idx_win:
        if r_edge[idxw[0]] < 350 or np.sum(hist[idxw]) < cfg.min_n_samples:
            continue

        # taking each group at a time
        new_r_win = gmf_data.r_vec[inds]
        min_range = (np.nanmin(r_edge[idxw]) - 2) * 1e3
        max_range = (np.nanmax(r_edge[idxw]) + 2) * 1e3
        select_r = np.where((new_r_win >= min_range) & (new_r_win <= max_range))[0]
        select_r_dif = select_r[1:] - select_r[:-1]
        select_win = np.where(np.abs(select_r_dif) > split_time)[0] + 1
        select_win = np.split(select_r, select_win)

        for select_windown in select_win:
            if len(select_windown) < cfg.min_n_samples:
                continue

            ridx = np.argmax(gmf_data.snr_vec[select_windown])
            to_sortime.append(gmf_data.t[select_windown[ridx]])
            to_idx.append(inds[select_windown])

    for idxs in np.argsort(to_sortime):
        if is_event_detected(gmf_data, to_idx[idxs], cfg):
            sub_win_start = gmf_data.t[to_idx[idxs][0]] + gmf_data.epoch_us
            sub_win_end = gmf_data.t[to_idx[idxs][-1]]
            events.append(
                Event(
                    start_ipp=gmf_data.t[to_idx[idxs][0]] * 1e6 // data.exp_def.t_ipp_usec,
                    end_ipp=gmf_data.t[to_idx[idxs][-1]] * 1e6 // data.exp_def.t_ipp_usec,
                    event_indices=to_idx[idxs],
                    event_date=np.datetime64(sub_win_start * 1e6, "us"),
                    event_search_executed=np.datetime64(dt.datetime.now()),
                    type="resident_space_object",
                )
            )

    return events


def event_windows(gmf_data: MFOutArgs, cfg: DetectorConfig):
    """
    windows, indicies split into windows, inds is full indicies array, t timepoint for each indicies

    """
    # Threshold SNR to get detection candidates
    snrdb = 10 * np.log10(gmf_data.snr_vec)
    detected_inds = np.where(snrdb > cfg.snr_db_threshold)[0]

    if detected_inds.size < 4:
        logger.warning("No detections found.")
        return [], np.empty((0,))
    else:
        logger.info(f"Found {detected_inds.size} timesteps with SNR > {cfg.snr_db_threshold} dB.")

    # Split detection candidates into windows
    # times = gmf_data.t[inds]
    # time_delta = times[1:] - times[:-1]
    # window_start = np.where(time_delta > cfg.segment_split_time)[0] + 1
    # windows = np.split(inds, window_start)

    # set the segment_split_time to half its value
    # split_time = cfg.segment_split_time / (stats.mode(time_delta))[0]

    indicies_diff = np.diff(detected_inds)
    r_diff = np.diff(gmf_data.r_vec[detected_inds])
    split_metric = [
        indicies_diff >= 4,
        np.abs(r_diff) >= 200,
    ]

    split_metric = np.sum(split_metric, 0)

    split_indicies = np.argwhere(split_metric >= 1).flatten()
    ipp_windows = np.split(detected_inds, split_indicies)

    windows = []

    for window in ipp_windows:
        if len(window) > 4:  # min_window_size
            windows.append(
                window
            )  # (np.amin(window), np.amax(window)))  # COuld add a ipp extend parameter here

    return windows, detected_inds


def load_data(result: AnalysedResult, output: Optional[str | Path] = None) -> MFOutArgs:

    if output:
        # No chunksize so will ju be one object
        echo_result: tuple[MFOutArgs, ExpDef, GMFCfgParams, GMFProParams] = list(
            hardtarget.load_analysed_data(result["file_dir"])
        )[0]
        gmf_out, exp, _, _ = echo_result
    else:
        # Gather data from echo search
        echo_result: tuple[MFOutArgs, ExpDef, GMFCfgParams, GMFProParams] = hardtarget.stack_analysed_data(
            result["data"]
        )
        gmf_out, exp, _, _ = echo_result

    return gmf_out


def extract_clustering_configurations(config: dict | Path) -> tuple[DetectorConfig, GMFCfgParams]:

    if isinstance(config, Path):
        detector_cfg = DetectorConfig(
            **extract_config_section(config, section="clustering", cfg_type=DetectorConfig)
        )
        gmf_cfg = GMFCfgParams(**extract_config_section(config, cfg_type=GMFCfgParams))

    else:
        detector_cfg = extract_config_from_dict(config, DetectorConfig)
        gmf_cfg = extract_config_from_dict(config, GMFCfgParams)

    return detector_cfg, gmf_cfg


def clustering(
    data: DataLoader,
    config: Path | dict | tuple[DetectorConfig, GMFCfgParams],
    start_time: Optional[np.datetime64 | int | str | dt.datetime] = None,
    end_time: Optional[np.datetime64 | int | str | dt.datetime] = None,
    relative_time: bool = False,
    progress: bool | CommBar = False,
    output: Optional[str | Path] = None,
    comm: CommObject = CommMock(),
):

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
        output=output,
        sub_directory="gmf_analysis",
        progress=progress,
        comm=comm,
    )

    gmf_out = load_data(res, output)
    windows, inds = event_windows(gmf_out, detector_cfg)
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
        if is_event_detected(gmf_out, window, detector_cfg):
            events.append(
                Event(
                    start_ipp=gmf_out.t[window[0]] * 1e6 // data.exp_def.t_ipp_usec,
                    end_ipp=-(gmf_out.t[window[-1]] * 1e6 // -data.exp_def.t_ipp_usec),
                    event_indices=window,
                    event_date=np.datetime64(int(gmf_out.t[window[0]] * 1e6 + gmf_out.epoch_us), "us"),
                    event_search_executed=np.datetime64(dt.datetime.now()),
                    type="resident_space_object",
                )
            )
            # else:
            # events.extend(
            #    analyse_for_range_fragments(gmf_out, window, 1, detector_cfg, data.exp_def)
            # )  # TODO: How to handle split time

        if prog:
            prog.update(1)

    if prog:
        prog.close()

    # Gather events from all ranks
    if comm.size > 1:
        all_events = comm.gather(events, root=0)

        if comm.rank == 0:
            events = list(itertools.chain.from_iterable(all_events))
        else:
            events = None

        events = comm.bcast(events, root=0)

    cluster = Cluster(
        events=events,
        event_indicies=inds,
        config=(detector_cfg, gmf_cfg),
        exp_def=data.exp_def,
        clustering_start_us=(gmf_out.t[0] * 1e6 + gmf_out.epoch_us),
        clustering_end_us=(gmf_out.t[1] * 1e6 + gmf_out.epoch_us),
        file=data.path,
    )

    if comm.rank == 0 and output:
        store_cluster(cluster, Path(output).resolve())

    return cluster
