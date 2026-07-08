import argparse
import datetime as dt
import getpass
import re
import subprocess
import sys

import spacetrack

from resordan.cli.commands import add_command
from resordan.space_track_data.space_track_download import fetch_object_tle, fetch_publish_tle


def parser_build(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "start_date",
        type=str,
        nargs="?",
        default="7d",
        help='Start date of snapshot [ISO] or timedelta ("24h", "12d", etc)',
    )
    parser.add_argument("end_date", type=str, nargs="?", default="now", help="End date of snapshot [ISO]")
    parser.add_argument("output", nargs="?", type=argparse.FileType("w"), default=sys.stdout)
    parser.add_argument(
        "--credentials",
        "-c",
        nargs=1,
        type=str,
        help="File containing username and password for space-track.org",
    )
    parser.add_argument(
        "--name", "-n", default=None, help='Name of the object to match with the "like" operator'
    )

    return parser


def main(args: argparse.Namespace) -> None:
    _iso_fmt = "%Y-%m-%dT%H:%M:%S"

    # end date argument can be ISO format datetime or 'now'
    if args.end_date == "now":
        dt1 = dt.datetime.now()
    else:
        dt1 = dt.datetime.strptime(args.end_date, _iso_fmt)

    # start date argument can be absolute or timedelta
    try:
        dt0 = dt1 - parse_timedelta(args.start_date)
    except AssertionError:
        dt0 = dt.datetime.strptime(args.start_date, _iso_fmt)

    # Read credentials
    if args.credentials is not None:
        sourcefile = (args.credentials)[0]
        proc = subprocess.Popen("sed -n '1p' " + sourcefile, stdout=subprocess.PIPE, shell=True)
        user = proc.stdout.read()
        proc = subprocess.Popen("sed -n '2p' " + sourcefile, stdout=subprocess.PIPE, shell=True)
        passwd = proc.stdout.read()
        user = user.strip().decode("utf-8")
        passwd = passwd.strip().decode("utf-8")
    else:
        user = input("Username for space-track.org:")
        passwd = getpass.getpass("Password for " + user + ":")

    # get published TLE for the time period 24h before the observation day
    # get TLE for the given objects
    if args.name is not None:
        drange = spacetrack.operators.inclusive_range(dt0, dt1)
        name_op = spacetrack.operators.like(args.name)
        lines = fetch_object_tle(name_op, drange, user, passwd)
    else:
        lines = fetch_publish_tle(dt1, user, passwd)

    # Write results
    lineno = 0
    for line in lines:
        args.output.write(line + "\n")
        lineno += 1


def parse_timedelta(time_str: str) -> dt.timedelta:
    """
    Parse a time string e.g. (2h13m) into a timedelta object.

    Modified from virhilo's answer at https://stackoverflow.com/a/4628148/851699

    Args:
        time_str: A string identifying a duration.  (eg. 2h13m)
    Returns:
         A datetime.timedelta object
    """

    _td_regx = re.compile(
        r"^((?P<days>[\.\d]+?)d)? *((?P<hours>[\.\d]+?)h)? "
        + r"*((?P<minutes>[\.\d]+?)m)? *((?P<seconds>[\.\d]+?)s)?$"
    )

    parts = _td_regx.match(time_str)
    assert parts is not None, (
        f"Could not parse any time information from '{time_str}'.  "
        + "Examples of valid strings: '8h', '2d8h5m20s', '2m4s'"
    )
    time_params = {name: float(param) for name, param in parts.groupdict().items() if param}
    return dt.timedelta(**time_params)


add_command(
    name="download-tle",
    function=main,
    parser_build=parser_build,
    add_parser_args=dict(
        description=" Download tle snapshot from space-track",
    ),
)
