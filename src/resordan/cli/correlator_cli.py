import argparse

from resordan.cli.commands import add_command
from resordan.correlator import radar_sd_correlator


def parser_build(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:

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

    return parser


def main(args: argparse.Namespace) -> None:

    radar_sd_correlator(
        args.radar,
        args.catalog,
        args.input,
        args.output,
        jitter=args.jitter,
        savestates=args.save_states,
        clobber=args.clobber,
        rangeratescaling=args.range_rate_scaling,
        rangescaling=args.range_scaling,
        targetepoch=args.target_epoch,
    )


add_command(
    name="correlate",
    function=main,
    parser_build=parser_build,
    add_parser_args=dict(
        description=" Estimate RCS \
        values for target using correlation and TLE",
    ),
)
