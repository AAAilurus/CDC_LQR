#!/usr/bin/env python3
"""plot_xu.py - state errors x and inputs u of one flight.  usage: python3 plot_xu.py FLIGHT.csv OUTPREFIX TITLE"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
path, out, title = sys.argv[1], sys.argv[2], sys.argv[3]
d = np.genfromtxt(path, delimiter=",", names=True); t = d["time"] - d["time"][0]
E = {n: d[c] - d[c + "_ref"] for n, c in (("ex", "x"), ("ey", "y"), ("ez", "z"), ("evx", "vx"), ("evy", "vy"), ("evz", "vz"))}
U = [("roll cmd  [deg]", np.degrees(d["phi_des"]), np.degrees(d["phi_nominal"])),
     ("pitch cmd [deg]", np.degrees(d["theta_des"]), np.degrees(d["theta_nominal"])),
     ("dT", d["delta_T"], d["delta_T_nominal"])]
sat = (d["control_thrust"] <= 20001) | (d["control_thrust"] >= 65534) if "control_thrust" in d.dtype.names else np.zeros(len(t), bool)
for tag, (t0, t1) in (("full", (0, t[-1])), ("zoom", (100, 110))):
    m = (t >= t0) & (t <= t1)
    fig, ax = plt.subplots(3, 3, figsize=(15, 9), sharex=True)
    for i, n in enumerate(["ex", "ey", "ez", "evx", "evy", "evz"]):
        a = ax[i % 3, i // 3]; a.plot(t[m], E[n][m], lw=0.7, color="tab:blue"); a.axhline(0, color="k", lw=0.5)
        a.set_ylabel(n + ("  [m]" if n in ("ex", "ey", "ez") else "  [m/s]")); a.grid(alpha=0.3)
    for i, (lab, ua, un) in enumerate(U):
        a = ax[i, 2]; a.plot(t[m], ua[m], lw=0.6, color="tab:orange", label="applied (with eta)")
        a.plot(t[m], un[m], lw=0.8, color="tab:green", label="nominal  -K z"); a.set_ylabel(lab); a.grid(alpha=0.3)
        if lab == "dT" and sat[m].any(): a.plot(t[m][sat[m]], ua[m][sat[m]], "rx", ms=4, label="motor saturated")
        a.legend(fontsize=7, loc="upper right")
    for a in ax[-1]: a.set_xlabel("time [s]")
    ax[0, 0].set_title("position errors"); ax[0, 1].set_title("velocity errors"); ax[0, 2].set_title("inputs u")
    rms = "  ".join(f"{n} {np.sqrt(np.mean(E[n]**2)):.4f}" for n in E)
    fig.suptitle(f"{title}   ({tag}: {t0:.0f}-{t1:.0f} s)\nRMS  {rms}", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{out}_{tag}.png", dpi=110); plt.close(fig)
    print("wrote", f"{out}_{tag}.png")
