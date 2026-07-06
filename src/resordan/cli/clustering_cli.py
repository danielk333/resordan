import argparse

from radardef import RadarDef
from radardef.tools.mpi_tools import get_mpi

from resordan.cli.commands import add_command
from resordan.clustering.clustering import cluster_search


def parser_build(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Adds mandatory and optional positional arguments to the parser."""

    parser.add_argument("data", help="path to source directory with rx data")
    parser.add_argument("config", help="path to config file")
    parser.add_argument("-o", "--output", default=".", help="path to output directory")
    parser.add_argument("-p", "--progress", action="store_true", help="enable progress bar")
    parser.add_argument("-s", "--start_time", default=None, type=str)
    parser.add_argument("-e", "--end_time", default=None, type=str)
    parser.add_argument("--relative_time", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print results to screen")

    return parser


def main(args: argparse.Namespace) -> None:

    data = RadarDef().load_data(args.data)

    if not data:
        raise ValueError(f"Not possible to load data at {args.data}")

    cluster_search(
        data=data,
        config=args.config,
        start_time=float(args.start_time) if args.relative_time else args.start_time,
        end_time=float(args.end_time) if args.relative_time else args.end_time,
        relative_time=args.relative_time,
        progress=args.progress,
        output=args.output,
        comm=get_mpi(),
    )


add_command(
    name="clustering",
    function=main,
    parser_build=parser_build,
    add_parser_args=dict(
        description="Script for running cluster search",
    ),
)
