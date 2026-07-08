import argparse

from resordan.cli.commands import add_command


def parser_build(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:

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

    return parser


def main(args: argparse.Namespace) -> None:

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


add_command(
    name="rcs-estimation",
    function=main,
    parser_build=parser_build,
    add_parser_args=dict(
        description=" Estimate RCS \
        values for target using correlation and TLE",
    ),
)
