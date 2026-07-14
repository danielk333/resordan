import argparse
from pathlib import Path
from typing import Optional

from hardtarget.plotting.load_data import load_analysed_data

from resordan.data_handling.load_data import load_cluster
from resordan.plot.plot_cluster import plot_cluster


def parser_build(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Adds mandatory and optional positional arguments to the parser."""

    parser.add_argument("gmf_path", help="path to gmf data")
    parser.add_argument("cluster_path", help="path to cluster")

    parser.add_argument("-s", "--start_time", default=None, type=str)
    parser.add_argument("-e", "--end_time", default=None, type=str)
    parser.add_argument("--relative_time", action="store_true")
    parser.add_argument("--chunk_size", type=int, default=None)
    parser.add_argument("--detection_limit", type=float, default=None)
    return parser


def main(args: argparse.Namespace) -> None:
    plot_analysis(
        Path(args.gmf_path),
        Path(args.cluster_path),
        args.start_time,
        args.end_time,
        args.relative_time,
        args.chunk_size,
        args.detection_limit,
    )


def plot_analysis(
    gmf_path: Path,
    cluster_path: Path,
    start_time: Optional[int | float | str] = None,
    end_time: Optional[int | float | str] = None,
    relative_time: bool = False,
    chunk_size: Optional[int] = None,
    detection_limit: Optional[float] = None,
) -> None:

    data_generator = load_analysed_data(  # type: ignore[var-annotated]
        data_dir=gmf_path,
        start_time=float(start_time) if relative_time and start_time else start_time,
        end_time=float(end_time) if relative_time and end_time else end_time,
        relative_time=relative_time,
        chunk_size=chunk_size,
    )

    cluster = load_cluster(cluster_path)

    for data in data_generator:
        out, exp, cfg, pro = data
        plot_cluster(cluster=cluster, gmf_analysis=out, config=cfg)
