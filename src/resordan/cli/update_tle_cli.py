import argparse
from pathlib import Path

from radardef import RadarDef

from resordan.cli.commands import add_command
from resordan.correlator.update_tle import load_observations, load_tle, update_tle


def parser_build(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "tle",
        type=Path,
        help="File with TLE",
    )
    parser.add_argument(
        "observations",
        type=Path,
        help="hdf5 file with observations",
    )
    parser.add_argument(
        "radar",
        type=str,
        help="radar used for the observations",
    )
    parser.add_argument(
        "-tx",
        "--tx_radar",
        type=str,
        default=None,
        help="transmitting radar used for the observations, specify only if rx and tx radar differ",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output path for new TLE",
    )
    parser.add_argument(
        "-p",
        "--plot",
        action="store_true",
        help="Plot update difference",
    )

    return parser


def main(args: argparse.Namespace) -> None:

    line1, line2 = load_tle(args.tle)
    times, r, v = load_observations(args.observations)

    rx_ecef = RadarDef().get_radar(args.radar).ecef
    if args.tx_radar:
        tx_ecef = RadarDef().get_radar(args.tx_radar).ecef
    else:
        tx_ecef = rx_ecef

    new_tle = update_tle(line1, line2, times, r, v, rx_ecef, tx_ecef, plot=args.plot)

    if args.output is None:
        print("\n".join(new_tle))
    else:
        with open(args.output, "w") as fh:
            fh.write(new_tle[0] + "\n")
            fh.write(new_tle[1])


add_command(
    name="update_tle",
    function=main,
    parser_build=parser_build,
    add_parser_args=dict(
        description="Update TLE using observations",
    ),
)
