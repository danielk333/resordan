import datetime as dt
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple, Protocol, TypeAlias

import numpy.typing as npt
from radardef.radar_station import RadarStation
from radardef.types.types import ExpDef
from sorts.space_object import SpaceObject


class Measurement(NamedTuple):
    range: npt.NDArray
    velocity: npt.NDArray
    t: npt.NDArray  # Seconds since local epoch
    epoch: dt.datetime  # Time in seconds since epoch (utc)
    path: Path
    exp_def: ExpDef
    radar_system: RadarStation  #| RadarSystem once available assume same tx and rx if only one station


class Match(NamedTuple):
    object_id: int
    match: float
    date: dt.datetime
    valid_indices: npt.NDArray
    r_est: npt.NDArray
    v_est: npt.NDArray
    states: npt.NDArray
    r_meas: npt.NDArray
    v_meas: npt.NDArray


class Correlation(NamedTuple):
    measurement: Measurement
    tle_path: Path
    correlations: list[Match]
    n_closest: int


class StateValidity(Protocol):
    def __call__(
        self, states: npt.NDArray, rx: RadarStation, tx: RadarStation, **kwargs: Any
    ) -> npt.NDArray:
        """ Returns each indicies that has han valid state"""
        ...


class Propagation(Protocol):
    def __call__(self, obj: SpaceObject, t: npt.NDArray) -> npt.NDArray: ...


class Metric(Protocol):
    def __call__(self, t:npt.NDArray, r: npt.NDArray, v: npt.NDArray, r_ref: npt.NDArray, v_ref: npt.NDArray, **kwargs)->
