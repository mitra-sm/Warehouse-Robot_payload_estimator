#!/usr/bin/env python3
"""
Figures of one benchmark run, drawn from the files the benchmark node writes:

    ros2 run estimation_group_6_project plot_results <output_dir>
    python3 -m estimation_group_6_project.plot_results <output_dir>

Reads trajectory.csv (estimate vs ground truth, plus the filter covariance
P00..P44 when logged), mass_rls.csv and metrics.json; writes trajectory.png,
states.png, errors.png (with the EKF's +-3 sigma) and mass_estimate.png.
The benchmark node runs this in a separate process so that drawing never
blocks its data collection.
"""
import csv
import json
import os
import sys

import numpy as np

from .core.models import BEACONS, RED_ZONE, GREEN_ZONE

ZONE_HALF = np.array([1.5, 2.0])   # unloading zones are 3 m x 4 m


def plot_dir(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(os.path.join(out, "trajectory.csv")) as f:
        rows = list(csv.reader(f))
    if len(rows) < 3:
        return
    hdr = rows[0]
    col = lambda k: np.array([float(r[hdr.index(k)]) for r in rows[1:]])  # noqa: E731
    t = col("t") - float(rows[1][0])
    est = np.column_stack([col(k) for k in ("x_est", "y_est", "yaw_est", "v_est", "w_est")])
    tru = np.column_stack([col(k) for k in ("x_true", "y_true", "yaw_true", "v_true", "w_true")])
    sd = None
    if "P44" in hdr:
        sd = np.sqrt(np.maximum(np.column_stack([col(f"P{k}{k}") for k in range(5)]), 0))

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(tru[:, 0], tru[:, 1], "k-", lw=2, label="ground truth")
    ax.plot(est[:, 0], est[:, 1], "r--", lw=1.2, label="EKF")
    ax.scatter(BEACONS[:, 0], BEACONS[:, 1], marker="s", c="r", s=40, label="beacons")
    for z, c in ((RED_ZONE, "red"), (GREEN_ZONE, "green")):
        ax.add_patch(plt.Rectangle(z - ZONE_HALF, *(2 * ZONE_HALF), alpha=.25, color=c))
    ax.set_aspect("equal"); ax.set_xlim(-10.5, 10.5); ax.set_ylim(-8, 8)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "trajectory.png"), dpi=150)

    labels = ["x [m]", "y [m]", "yaw [rad]", "v [m/s]", "omega [rad/s]"]
    fig, axs = plt.subplots(5, 1, figsize=(8, 10), sharex=True)
    for k, ax in enumerate(axs):
        ax.plot(t, tru[:, k], "k", lw=1.5, label="truth")
        ax.plot(t, est[:, k], "r--", lw=1, label="EKF")
        ax.set_ylabel(labels[k]); ax.grid(alpha=.3)
    axs[0].legend(); axs[-1].set_xlabel("t [s]")
    fig.tight_layout(); fig.savefig(os.path.join(out, "states.png"), dpi=150)

    err = est - tru
    err[:, 2] = (err[:, 2] + np.pi) % (2 * np.pi) - np.pi
    fig, axs = plt.subplots(5, 1, figsize=(8, 10), sharex=True)
    for k, ax in enumerate(axs):
        ax.plot(t, err[:, k], "b", lw=.8)
        if sd is not None:
            ax.plot(t, 3 * sd[:, k], "r:", lw=.8); ax.plot(t, -3 * sd[:, k], "r:", lw=.8)
        ax.set_ylabel("err " + labels[k]); ax.grid(alpha=.3)
    axs[-1].set_xlabel("t [s]")
    fig.suptitle("Estimation error" + (" (±3σ from EKF covariance)" if sd is not None else ""))
    fig.tight_layout(); fig.savefig(os.path.join(out, "errors.png"), dpi=150)

    plot_mass(out, plt)
    plt.close("all")

# estimators compared in mass_estimate.png (GLS only if it is the selected one)
ESTIMATORS = [("ols_imu", "OLS"), ("rls_imu", "RLS"), ("map_imu", "MAP"), ("mmse_imu", "MMSE"),
              ("gls_enc", "GLS")]


def plot_mass(out, plt):
    """Live RLS trace + the selected estimator, and all final estimates side by side."""
    try:
        info = json.load(open(os.path.join(out, "metrics.json"))).get("mass", {})
    except (OSError, ValueError):
        info = {}
    cal = info.get("calibration") or {}
    sel = cal.get("selected")
    true = info.get("true")
    true = true if true is not None and np.isfinite(true) else None
    mpath = os.path.join(out, "mass_rls.csv")
    m = None
    if os.path.exists(mpath):
        m = np.genfromtxt(mpath, delimiter=",", names=True)
        m = m if m.size > 1 else None
    entries = [(k, lab) for k, lab in ESTIMATORS
               if isinstance(cal.get(k), dict) and cal[k].get("m_hat") is not None
               and (k != "gls_enc" or k == sel)]
    if m is None and not entries:
        return
    sel_lab = dict(ESTIMATORS).get(sel, sel)
    vals = [cal[k]["m_hat"] for k, _ in entries] + [5.0] + ([true] if true is not None else [])
    lo, hi = min(vals) - 1.5, max(vals) + 1.5

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1.6, 1]})
    # (a) live RLS estimate during the calibration push
    if m is not None:
        a1.plot(m["t"], m["m_rls"], color="C0", lw=1.3, label="RLS live estimate")
    if sel in cal and isinstance(cal[sel], dict):
        a1.axhline(cal[sel]["m_hat"], color="C3", lw=2.2,
                   label=f"{sel_lab} final (selected): {cal[sel]['m_hat']:.3f} kg")
    if true is not None:
        a1.axhline(true, color="k", lw=1.2, label=f"true mass: {true:.3f} kg")
    a1.axhline(5.0, color="gray", lw=.8, ls=":", label="5 kg threshold")
    a1.set_ylim(lo, hi); a1.set_xlabel("t [s]"); a1.set_ylabel("mass [kg]")
    a1.set_title("Mass estimate over time"); a1.grid(alpha=.3); a1.legend(fontsize=8, loc="best")

    # (b) final estimates with 95 % intervals, the selected one highlighted
    bayes = cal.get("bayes") or {}
    for i, (k, lab) in enumerate(entries):
        v = cal[k]["m_hat"]
        if k in ("map_imu", "mmse_imu") and bayes.get("ci95"):
            lo_i, hi_i = bayes["ci95"]                 # credible interval (prior U(2,8))
            yerr = [[max(v - lo_i, 0.0)], [max(hi_i - v, 0.0)]]
        else:
            sd = cal[k].get("std")
            yerr = 1.96 * sd if sd is not None and np.isfinite(sd) else None
        is_sel = k == sel
        a2.errorbar(i, v, yerr=yerr, fmt="o", color="C3" if is_sel else "C0",
                    ms=9 if is_sel else 6, lw=2.2 if is_sel else 1.2, capsize=5)
        a2.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(9, -4), fontsize=8,
                    fontweight="bold" if is_sel else "normal")
    if true is not None:
        a2.axhline(true, color="k", lw=1.2, label="true mass")
    a2.axhline(5.0, color="gray", lw=.8, ls=":", label="5 kg threshold")
    a2.set_xticks(range(len(entries)))
    a2.set_xticklabels([lab + ("\n(selected)" if k == sel else "") for k, lab in entries])
    for tick, (k, _) in zip(a2.get_xticklabels(), entries):
        if k == sel:
            tick.set_fontweight("bold"); tick.set_color("C3")
    a2.set_xlim(-0.6, len(entries) - 0.4); a2.set_ylim(lo, hi)
    a2.set_ylabel("final estimate [kg]"); a2.set_title("Estimators compared (95 % interval)")
    a2.grid(alpha=.3, axis="y"); a2.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "mass_estimate.png"), dpi=150)


def main(args=None):
    argv = sys.argv[1:] if args is None else args
    argv = [a for a in argv if not a.startswith("--ros-args")]
    out = argv[0] if argv else os.path.expanduser("~/estimation_results")
    plot_dir(out)
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
