#!/usr/bin/env python
"""
Get TLE's published for the time period 24h before the observation day
or TLE for given objects.
"""

import datetime as dt
from pathlib import Path

import spacetrack


def fetch_publish_tle(
    epoch_dt: dt.datetime, st_user: str, st_passwd: str, output: Path | None = None
) -> list[str]:
    """
    Get TLE's published for the time period 24h before the observation date.

    Args:
        epoch_dt: Observation date
        st_user: Space track username
        st_passwd: Space track password
        output: File data should be stored in.
    """

    # Get published TLE's for the period 24 hour before the start of the experiment
    st = spacetrack.SpaceTrackClient(identity=st_user, password=st_passwd)
    dt0 = epoch_dt - dt.timedelta(hours=24)
    dt1 = epoch_dt - dt.timedelta(hours=1)
    drange = spacetrack.operators.inclusive_range(dt0, dt1)

    lines = list(st.gp_history(iter_lines=True, orderby="TLE_LINE1", format="tle", creation_date=drange))

    if output:
        store_tle(lines, output)

    return lines


def fetch_object_tle(
    norad_cat_id: int, drange: str, st_user: str, st_passwd: str, output: Path | None = None
) -> list[str]:
    # Get published TLE's for the given objects
    st = spacetrack.SpaceTrackClient(identity=st_user, password=st_passwd)
    lines = list(
        st.gp_history(
            norad_cat_id=norad_cat_id,
            iter_lines=True,
            orderby="TLE_LINE1",
            format="tle",
            creation_date=drange,
        )
    )
    if output:
        store_tle(lines, output)

    return lines


def store_tle(lines: list[str], file: Path) -> None:

    if not file.parent.is_dir():
        file.parent.mkdir(parents=True)

    lineno = 0
    with open(file, "w") as f:
        for line in lines:
            f.write(line + "\n")
            lineno += 1
