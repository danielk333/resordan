from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from hardtarget.target_estimation.gmf.types import GMFCfgParams
from radardef.types import ExpDef


@dataclass
class DetectorConfig:
    """Config for clustering algorithm"""

    snr_db_threshold: float = 15
    loss_weights: tuple[float, float] = (1e-3, 1e-3)
    loss_threshold: float = 15
    min_n_samples: int = 5
    split_ipp_diff: int = 4
    split_range_diff: float = 500.0


class Event(NamedTuple):
    """Event specifications"""

    start_ipp: int
    end_ipp: int
    event_indices: npt.NDArray[np.int64]
    event_date: np.datetime64
    event_search_executed: np.datetime64
    type: str


class Cluster(NamedTuple):
    """Cluster specifications"""

    events: list[Event]
    event_indicies: npt.NDArray[np.int64]
    config: tuple[DetectorConfig, GMFCfgParams]
    exp_def: ExpDef
    clustering_start_us: int
    clustering_end_us: int
    file: Path
