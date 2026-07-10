import datetime as dt
from pathlib import Path
from typing import Optional

import hardtarget
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from hardtarget.target_estimation.types import MFOutArgs
from matplotlib.axes import Axes
from radardef.components import DataLoader

from resordan.clustering.types import Cluster


def plot_cluster(
    cluster: Cluster,
    gmf_analysis: MFOutArgs,
    data: Optional[DataLoader] = None,
    save_as_image: bool = False,
    save_location: Optional[str | Path] = None,
) -> None:
    """
    Plot event detections along with the raw data.

    Args:
        data (optional): Dataloader to data source. If Dataloader available then a plot of the raw data will be included.

    """

    # Calculate start and end sample of search
    n_ipps = len(gmf_analysis.r_vec)

    # Create a 3x3 grid that's 16 times 9 inches big
    fig, axs = plt.subplots(2, 3)
    fig.set_size_inches(16, 9)

    # Create title
    if isinstance(data, DataLoader):
        data_path = data.path.name if data.path.is_file() else data.path
    else:
        data_path = "Stored events"

    event_save = f"Events saved: {len(cluster.events)}" if len(cluster.events) > 0 else "No events found"
    analyse_time = dt.datetime.fromtimestamp(cluster.clustering_start_us * 1e-6, tz=dt.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S"
    )

    fig.suptitle(
        f"{data_path}, Time: {analyse_time} \n Ipp Matches={len(cluster.event_indicies)}, Number of events={len(cluster.events)}",
        fontsize=18,
        fontweight="bold",
        wrap=True,
    )

    plot_highlight_match(
        axs[0, 0],
        cluster.event_indicies,
        gmf_analysis.r_vec,
        "IPP [1]",
        "window range match",
    )

    plot_highlight_match(
        axs[1, 0],
        cluster.event_indicies,
        gmf_analysis.snr_vec,
        "IPP [1]",
        "window snr match",
    )
    plot_highlight_match(
        axs[1, 1],
        cluster.event_indicies,
        gmf_analysis.v_vec,
        "IPP [1]",
        "window velocity ",
    )
    # plot_highlight_match(
    #    axs[1, 2],
    #    events.meteor_indicies,
    #    echo.doppler_std,
    #    "IPP [1]",
    #    "Doppler shift moving STD",
    # )

    # Create x-axis for each ipp
    pulse_ind = np.arange(n_ipps)
    detections = np.zeros(n_ipps, dtype=bool)
    detections[cluster.event_indicies] = True
    axs[1, 2].plot(pulse_ind, detections)
    axs[1, 2].set_xlabel("IPP [1]")
    axs[1, 2].set_ylabel("SNR above limit")

    # TODO: Can this be remade?
    start_ipps = [event.start_ipp for event in cluster.events]
    end_ipps = [event.end_ipp for event in cluster.events]

    colors = plt.cm.rainbow(np.linspace(0, 1, len(cluster.events)))  # type: ignore[attr-defined]

    for rows in axs:
        for ax in rows:
            for start, stop, color in zip(start_ipps, end_ipps, colors):
                ax.axvspan(start, stop, facecolor=color, alpha=0.4)

    # Create a 2 by 1 plot and replace axis 2 and 3 with it.
    if data:
        # TODO: Seperate plot function?
        long_plot = axs[1, 0].get_gridspec()
        for ax in axs[0, 1:]:
            ax.remove()
        long_plot_ax = fig.add_subplot(long_plot[0, 1:])
        long_plot_ax, mesh = hardtarget.plotting.rti(
            long_plot_ax,
            data,
            start_time=cluster.clustering_start_us,
            end_time=cluster.clustering_end_us,
            relative_time=False,
            colorbar=False,
            log=True,
        )
        for start, stop, color in zip(start_ipps, end_ipps, colors):
            long_plot_ax.axvspan(start, stop, facecolor=color, alpha=0.4)

    if save_as_image and save_location:
        save_location = Path(save_location)
        if "." in str(save_location):
            save_location = save_location.parent
        if not save_location.is_dir():
            save_location.mkdir(parents=True)
        save_location = save_location / (data_path + ".png")
        fig.savefig(save_location)

    plt.show()


def plot_highlight_match(ax: Axes, matches: npt.NDArray, data: npt.NDArray, xlabel: str, ylabel: str) -> Axes:
    """
    Takes a set a of data and plots it on a graph, then marks all the points with matches.
    """

    data_filt = np.zeros(len(data), dtype=bool)
    data_xaxis = np.arange(len(data))
    data_filt[matches] = True

    color_filter = []

    for ind in data_filt:
        if ind:
            color_filter.append("magenta")
        else:
            color_filter.append("blue")
    ax.plot(data_xaxis, data)
    ax.scatter(data_xaxis, data, marker=".", c=color_filter)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)

    return ax
