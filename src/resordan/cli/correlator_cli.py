def main_rcs_estimator(input_args=None):
    parser = argparse.ArgumentParser(
        description="Estimate RCS \
        values for target using correlation and TLE"
    )

    parser.add_argument("radar", type=str, help="The observing radar system")
    parser.add_argument("catalog", type=str, help="TLE catalog path")
    parser.add_argument(
        "correlation_events",
        type=str,
        help="Path to \
        correlated events",
    )
    parser.add_argument(
        "correlation_data",
        type=str,
        help="Path to \
        correlation data",
    )
    parser.add_argument("output", type=str, help="Results output location")

    parser.add_argument(
        "--event",
        default="",
        help="To pick a specific event name.",
    )
    parser.add_argument(
        "--min-gain",
        default=10.0,
        metavar="MIN",
        type=float,
        help="The minimum amount of dB one way gain at which to evalute \
        SNR and RCS",
    )
    parser.add_argument(
        "--min-snr",
        default=5.0,
        metavar="MIN",
        type=float,
        help="The minimum amount of measured SNR dB at which to evalute \
        SNR and RCS",
    )
    parser.add_argument(
        "--jitter-width",
        default=1.5,  # it was 5.0
        metavar="JITTER",
        type=float,
        help="The number of seconds to jitter back and forth",
    )
    parser.add_argument(
        "-v",
        action="store_true",
        help="Verbose output",
    )
    parser.add_argument(
        "-f",
        "--format",
        default="png",
        help="Plot format",
    )

    credentials = "discos_credentials.txt"
    proc = subprocess.Popen("sed -n '1p' " + credentials, stdout=subprocess.PIPE, shell=True)
    token = proc.stdout.read()
    token = token.strip().decode("utf-8")

    if input_args is None:
        args = parser.parse_args()
    else:
        args = parser.parse_args(input_args)

    # rcs estimate
    rcs_estimator(
        args.radar,
        args.catalog,
        args.correlation_events,
        args.correlation_data,
        args.output,
        token,
        jitter_width=args.jitter_width,
        min_gain=args.min_gain,
        min_snr=args.min_snr,
        fileformat=args.format,
        verbose=args.v,
    )


def main_correlator(input_args=None):

    parser = argparse.ArgumentParser(description="Calculate TLE catalog correlation for a beampark")
    parser.add_argument("radar", type=str, help="The observing radar system")
    parser.add_argument("catalog", type=str, help="TLE catalog path")
    parser.add_argument("input", type=str, help="Observation data folder/file")
    parser.add_argument("output", type=str, help="Results output location")
    parser.add_argument("-c", "--clobber", action="store_true", help="Override output location if it exists")
    parser.add_argument("--stdev", action="store_true", help="Use measurement errors")
    parser.add_argument("--jitter", action="store_true", help="Use time jitter")
    parser.add_argument(
        "--range-rate-scaling",
        default=0.2,
        type=float,
        help="Scaling used on range rate in the sorting function of the correlator",
    )
    parser.add_argument(
        "--range-scaling",
        default=1.0,
        type=float,
        help="Scaling used on range in the sorting function of the correlator",
    )
    parser.add_argument("--save-states", action="store_true", help="Save simulated states")
    parser.add_argument(
        "--target-epoch",
        type=str,
        default=None,
        help="When filtering unique TLEs use this target epoch [ISO]",
    )

    if input_args is None:
        args = parser.parse_args()
    else:
        args = parser.parse_args(input_args)

    radar_sd_correlator(
        args.radar,
        args.catalog,
        args.input,
        args.output,
        stdev=args.stdev,
        jitter=args.jitter,
        savestates=args.save_states,
        clobber=args.clobber,
        rangeratescaling=args.range_rate_scaling,
        rangescaling=args.range_scaling,
        targetepoch=args.target_epoch,
    )
