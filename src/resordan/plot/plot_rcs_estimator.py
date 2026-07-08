import matplotlib.pyplot as plt
import numpy as np
import pyant
from astropy.time import Time


def plot_estimator_results(
    data,
    norad,
    radar,
    t_jitter,
    matches,
    bmae,
    pmae,
    SNR_sim,
    snridmax,
    ecef_r,
    r,
    diam,
    pth,
    fileformat,
    results_folder,
):
    """
    save plot of parameters that resulted from RCS_ESTIMATOR
    """

    # Ensure results_folder exists
    results_folder.mkdir(parents=True, exist_ok=True)

    # Convert SNR to linear scale
    alog = 10 ** (data.snr / 10)

    # Plot gain heatmap with object path
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.plot(pth[0, :], pth[1, :], "-w")
    pyant.plotting.gain_heatmap(radar.tx[0].beam, min_elevation=85.0, ax=ax)
    fig.savefig(results_folder / f"correlated_pass_pth_gain.{fileformat}")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(16, 8))
    # Plot jitter vs match error
    axes[0, 0].plot(t_jitter, matches, ".k")
    axes[0, 0].plot(t_jitter, pmae, "k")
    if bmae == bmae:
        axes[0, 0].plot(t_jitter[bmae], pmae[bmae], "or")
    axes[0, 0].set_xlabel("Jitter [s]")
    axes[0, 0].set_ylabel("Distance [1]")
    # Plot diameter
    axes[0, 1].plot(data.t, np.log10(diam * 1e2))
    axes[0, 1].set_ylabel("Diameter [log10(cm)]")
    d_peak = diam[snridmax] * 1e2
    if not (np.isnan(d_peak) or np.isinf(d_peak)):
        interval = 0.2
        logd_peak = np.log10(d_peak)
        axes[0, 1].set_ylim(logd_peak * (1 - interval), logd_peak * (1 + interval))
    # Plot range (measured vs model)
    axes[1, 0].plot(data.t, np.linalg.norm(ecef_r, axis=0) / 1e3)
    axes[1, 0].plot(data.t, data.range / 1e3)
    axes[1, 0].plot(data.t[snridmax], r / 1e3, "or")
    axes[1, 0].set_ylabel("range [km]")
    axes[1, 0].set_xlabel("Time [s]")
    # Plot range (SNR vs model)
    axes[1, 1].plot(data.t, 10 * np.log10(SNR_sim / np.max(SNR_sim)), label="Estimated")
    axes[1, 1].plot(data.t, 10 * np.log10(alog / np.nanmax(alog)), "x", label="Measured")
    axes[1, 1].plot(data.t, 10 * np.log10(SNR_sim / np.max(SNR_sim)), "+b")
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].set_ylabel("Normalized SNR [dB]")
    axes[1, 1].legend()

    axes[0, 1].sharex(axes[1, 1])

    title_date = results_folder.stem.split("_")
    mdate = Time(data.epoch, format="unix", scale="utc").iso
    fig.suptitle(f"{title_date[0].upper()} - {mdate}: NORAD-ID = {norad}")
    fig.savefig(results_folder / f"correlated_pass_snr_match.{fileformat}")
    plt.close(fig)
