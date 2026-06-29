def main(input_args=None):
    parser = argparse.ArgumentParser(description="Download tle snapshot from space-track")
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

    if input_args is None:
        args = parser.parse_args()
    else:
        args = parser.parse_args(input_args)

    # end date argument can be ISO format datetime or 'now'
    if args.end_date == "now":
        dt1 = datetime.now()
    else:
        dt1 = datetime.strptime(args.end_date, _iso_fmt)

    # start date argument can be absolute or timedelta
    try:
        dt0 = dt1 - parse_timedelta(args.start_date)
    except AssertionError:
        dt0 = datetime.strptime(args.start_date, _iso_fmt)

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
