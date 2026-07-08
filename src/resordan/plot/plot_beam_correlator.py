import matplotlib.pyplot as plt
import numpy as np

from resordan.correlator.beam_correlator import bimodal


def draw_ellipse(x_size, y_size, ax, res=100, style="-r", log=False):

    th = np.linspace(0, np.pi * 2, res)
    ex = np.cos(th) * x_size
    ey = np.sin(th) * y_size

    if log:
        ex = np.log10(np.abs(ex))
        ey = np.log10(np.abs(ey))

    ax.plot(ex, ey, style)
    return ax


def plot_analysis(
    name,
    metric,
    epoch,
    xp,
    yp,
    scale_x,
    scale_y,
    threshold,
    threshold_,
    threshold_est,
    log10_elip_dst,
    r,
    t,
    v,
    select,
    not_select,
    out_path,
    iformat,
    num,
    bins,
    params,
):

    out_path.mkdir(exist_ok=True, parents=True)
    # Plotting 1
    fig, axes = plt.subplots(1, 2, figsize=(15, 15))
    title_str = f"{name.upper().replace('_', ' ')} - {epoch.datetime.date()}"
    for ax in axes:
        ax.plot(xp, yp, ".b")
        ax.plot([0, 0], [yp.min(), yp.max()], "-r")
        ax.plot([xp.min(), xp.max()], [0, 0], "-r")
        draw_ellipse(scale_x * threshold_, scale_y * threshold_, ax)
        ax.set_xlabel("Range residuals [km]")
        ax.set_ylabel("Range-rate residuals [km/s]")
        ax.set_title(title_str)
    axes[1].set_xlim([-scale_x * threshold_, scale_x * threshold_])
    axes[1].set_ylim([-scale_y * threshold_, scale_y * threshold_])
    fig.savefig(out_path / f"{name}_residuals.{iformat}")
    plt.close(fig)

    # Plotting 2
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.hist(log10_elip_dst, num)
    if threshold is not None:
        ax.plot([np.log10(threshold), np.log10(threshold)], ax.get_ylim(), "-g", label="Input threshold")
    if threshold_est is not None:
        ax.plot(
            [np.log10(threshold_est), np.log10(threshold_est)],
            ax.get_ylim(),
            "--g",
            label="Estimated threshold",
        )
        ax.plot(
            np.linspace(bins[0], bins[-1], 1000),
            bimodal(np.linspace(bins[0], bins[-1], 1000), *params),
            "-r",
            label="Fit",
        )
    ax.set_xlabel("Distance function [log10(1)]")
    ax.set_ylabel("Frequency [1]")
    ax.set_title(title_str)
    ax.legend()
    fig.savefig(out_path / f"{name}_ellipse_distance.{iformat}")
    plt.close(fig)

    # Plotting 3
    fig, axes = plt.subplots(2, 1, figsize=(15, 15))  # r starts here
    ax = axes[0]
    ax.plot(t[select] / 3600.0, r[select], ".r", label="Correlated")
    ax.plot(t[not_select] / 3600.0, r[not_select], ".b", label="Uncorrelated")
    ax.legend()
    ax.set_ylabel("Range [km]")
    ax.set_xlabel("Time [h]")
    ax.set_title(title_str)
    ax = axes[1]
    ax.plot(t[select] / 3600.0, v[select], ".r")  # v starts here
    ax.plot(t[not_select] / 3600.0, v[not_select], ".b")
    ax.set_ylabel("Range-rate [km/s]")
    ax.set_xlabel("Time [h]")
    fig.savefig(out_path / f"{name}_rv_t_correlations.{iformat}")
    plt.close(fig)

    # Plotting 4
    fig, ax = plt.subplots(1, 1, figsize=(15, 15))
    ax.plot(r[select], v[select], ".r", label="Correlated")
    ax.plot(r[not_select], v[not_select], ".b", label="Uncorrelated")
    ax.legend()
    ax.set_xlabel("Range [km]")
    ax.set_ylabel("Range-rate [km/s]")
    ax.set_title(title_str)
    fig.savefig(out_path / f"{name}_rv_correlations.{iformat}")
    plt.close(fig)

    # Plotting 5
    if "jitter_index" in metric.dtype.names:
        ji = metric["jitter_index"]
        if not np.all(np.isnan(ji)):
            fig, ax = plt.subplots(1, 1, figsize=(15, 15))
            ax.hist([ji.flatten()[select], ji.flatten()[not_select]], stacked=True)
            ax.set_xlabel("Jitter index [1]")
            ax.set_ylabel("Frequency [1]")
            ax.set_title(title_str)
            fig.savefig(out_path / f"{name}_jitter.{iformat}")
            plt.close(fig)
