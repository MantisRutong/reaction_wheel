"""
plots.py -- static, publication-style plots of a finished run.

Used by run_batch.py. The live UI does its own drawing in live_view.py.
"""

import numpy as np

RAD_S_TO_RPM = 60.0 / (2.0 * np.pi)


def plot_run(log: dict, plant, title: str = "Single-axis reaction wheel",
             filename: str = "reaction_wheel_run.png"):
    """Four stacked panels: angle, platform rate, wheel speed, motor torque."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(4, 1, figsize=(9, 10), sharex=True)

    ax[0].plot(log["t"], np.rad2deg(log["reference"]), "k--", lw=1, label="reference")
    ax[0].plot(log["t"], np.rad2deg(log["theta"]), label="true")
    ax[0].plot(log["t"], np.rad2deg(log["theta_est"]), ":", label="estimated")
    ax[0].set_ylabel("angle [deg]")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    ax[1].plot(log["t"], np.rad2deg(log["w"]))
    ax[1].set_ylabel("platform rate [deg/s]")
    ax[1].grid(alpha=0.3)

    ax[2].plot(log["t"], log["w_wheel"] * RAD_S_TO_RPM)
    ax[2].axhline(plant.w_max_rpm, color="r", ls="--", lw=1)
    ax[2].axhline(-plant.w_max_rpm, color="r", ls="--", lw=1)
    ax[2].set_ylabel("wheel speed [rpm]")
    ax[2].grid(alpha=0.3)

    ax[3].plot(log["t"], log["tau"] * 1e3)
    ax[3].axhline(plant.tau_max * 1e3, color="r", ls="--", lw=1)
    ax[3].axhline(-plant.tau_max * 1e3, color="r", ls="--", lw=1)
    ax[3].set_ylabel("motor torque [mN m]")
    ax[3].set_xlabel("time [s]")
    ax[3].grid(alpha=0.3)

    fig.suptitle(title, y=0.995)
    fig.tight_layout()
    fig.savefig(filename, dpi=130)
    plt.close(fig)
    return filename


def summarize(log: dict, plant) -> str:
    """One-paragraph text summary of how the run went."""
    final_deg = np.rad2deg(log["theta"][-1])
    target_deg = np.rad2deg(log["reference"][-1])
    peak_rpm = np.max(np.abs(log["w_wheel"])) * RAD_S_TO_RPM
    drift = log["momentum"][-1] - log["momentum"][0]

    return (
        f"final angle      : {final_deg:.2f} deg  (reference {target_deg:.2f} deg)\n"
        f"steady error     : {target_deg - final_deg:+.2f} deg\n"
        f"peak wheel speed : {peak_rpm:.0f} rpm  (limit {plant.w_max_rpm:.0f})\n"
        f"momentum drift   : {drift:+.2e} kg m^2/s  <- nonzero only from friction"
    )
