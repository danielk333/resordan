#!/usr/bin/env python
import datetime as dt
import re
from datetime import timedelta

import spacetrack

"""
Get TLE's published for the time period 24h before the observation day
or TLE for given objects.
"""


def fetch_publish_tle(epoch_dt, st_user, st_passwd):
    # Get published TLE's for the period 24 hour before the start of the experiment
    st = spacetrack.SpaceTrackClient(identity=st_user, password=st_passwd)
    dt0 = epoch_dt - dt.timedelta(hours=24)
    dt1 = epoch_dt - dt.timedelta(hours=1)
    drange = spacetrack.operators.inclusive_range(dt0, dt1)
    return list(st.tle_publish(iter_lines=True, orderby="TLE_LINE1", format="tle", publish_epoch=drange))


def fetch_object_tle(norad_cat_id, drange, st_user, st_passwd):
    # Get published TLE's for the given objects
    st = spacetrack.SpaceTrackClient(identity=st_user, password=st_passwd)
    return list(
        st.tle(norad_cat_id=norad_cat_id, iter_lines=True, orderby="TLE_LINE1", format="tle", epoch=drange)
    )


_iso_fmt = "%Y-%m-%dT%H:%M:%S"
_td_regx = re.compile(
    r"^((?P<days>[\.\d]+?)d)? *((?P<hours>[\.\d]+?)h)? "
    + r"*((?P<minutes>[\.\d]+?)m)? *((?P<seconds>[\.\d]+?)s)?$"
)


def parse_timedelta(time_str):
    """
    Parse a time string e.g. (2h13m) into a timedelta object.

    Modified from virhilo's answer at https://stackoverflow.com/a/4628148/851699

    :param time_str: A string identifying a duration.  (eg. 2h13m)
    :return datetime.timedelta: A datetime.timedelta object
    """
    parts = _td_regx.match(time_str)
    assert parts is not None, (
        f"Could not parse any time information from '{time_str}'.  "
        + "Examples of valid strings: '8h', '2d8h5m20s', '2m4s'"
    )
    time_params = {name: float(param) for name, param in parts.groupdict().items() if param}
    return timedelta(**time_params)
