import datetime as dt
from collections.abc import Callable
from typing import NamedTuple, TypeAlias

import numpy.typing as npt
from radardef.radar_station import RadarStation
from sorts.space_object import SpaceObject


class Measurement(NamedTuple):
    range: npt.NDArray
    velocity: npt.NDArray
    t: npt.NDArray
    epoch: dt.datetime
    radar_system: RadarStation  #| RadarSystem once available assume same tx and rx if only one station


class CorrelationMatch(NamedTuple):
    object_id: str
    match: float
    r_est: npt.NDArray
    v_est: npt.NDArray
    states: npt.NDArray


MeasurementValidityFunc: TypeAlias = Callable[
    [npt.NDArray, npt.NDArray, RadarStation, RadarStation | list[RadarStation]], npt.NDArray
]


PropagationFunc: TypeAlias = Callable[[SpaceObject, npt.NDArray], npt.NDArray]
