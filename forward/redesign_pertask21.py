#!/usr/bin/env python3
"""redesign_pertask21.py - 21-state expert per task, optimal on that task's own one-step model, built exactly the way
matlab_inverse.py --state lag21 builds Phi_hat (same state, same samples, unstructured least squares on [z; u]).
K = DARE(A_k, B_k, Q0 + l2 Q2, R0 + l1 R1), same Q0 / R0 / lambda as the source truth file.
usage: python3 redesign_pertask21.py SRC_GAINS_DIR SRC_OUT DATA_PREFIX NEW_GAINS_DIR NEW_OUT"""
import sys, os, json
import numpy as np
from scipy.linalg import solve_discrete_are
np.set_printoptions(precision=4, suppress=True, linewidth=220)
sg, so, dp, ng, no = sys.argv[1:6]
tr = json.load(open(f"{sg}/truth_{so}.json")); os.makedirs(ng, exist_ok=True)
NAMES = tr["state"]; n = 21
def load(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    E = np.vstack([d[c] - d[c + "_ref"] for c in ("x", "y", "z", "vx", "vy", "vz")]); T = E.shape[1]
    ph, th, dT = d["phi_des"], d["theta_des"], d["delta_T"]
    Z = np.zeros((n, T)); Z[:6] = E
    Z[6] = d["theta_actual"]; Z[7] = d["q_actual"]; Z[8, 1:] = th[:-1]; Z[9, 2:] = th[:-2]; Z[10, 3:] = th[:-3]
    Z[11] = d["phi_actual"]; Z[12] = d["p_actual"]; Z[13, 1:] = ph[:-1]; Z[14, 2:] = ph[:-2]; Z[15, 3:] = ph[:-3]
    Z[16, 1:] = E[5, :-1]; Z[17, 1:] = dT[:-1]; Z[18, 2:] = dT[:-2]; Z[19, 1:] = d["q_actual"][:-1]; Z[20, 1:] = d["p_actual"][:-1]
    U = np.vstack([ph, th, dT]); same = np.ones(T - 1, bool)
    for c in ("x_ref", "y_ref", "vx_ref", "vy_ref", "vz_ref"): same &= np.abs(np.diff(d[c])) < 1e-9
    if not np.any(np.abs(d["vz_ref"]) > 1e-12): same &= np.abs(np.diff(d["z_ref"])) < 1e-9
    j = np.arange(4, T - 1); ok = np.ones(len(j), bool)
    for m in range(4): ok &= same[j - m]
    j = j[ok]; return Z[:, j], U[:, j], Z[:, j + 1]
Q0 = np.zeros((n, n)); Q0[:6, :6] = np.diag([float(v) for v in tr["q0"]]); R0 = np.diag([float(v) for v in tr["r0"]])
tr["A21"], tr["B21"], tr["design"] = [], [], f"per-task 21-state model from {dp}* (redesign_pertask21.py)"
for k in range(1, len(tr["K21"]) + 1):
    X0, U0, X1 = load(f"{dp}{k}.csv"); Z0 = np.vstack([X0, U0])
    W = (X1 @ Z0.T) @ np.linalg.inv(Z0 @ Z0.T); A, B = W[:, :n], W[:, n:]
    l1, l2 = tr["lambda1"][k - 1], tr["lambda2"][k - 1]
    Q = Q0.copy(); Q[5, 5] += l2; R = R0.copy(); R[2, 2] += l1
    P = solve_discrete_are(A, B, Q + 1e-9 * np.eye(n), R); K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    Kb = -(U0 @ X0.T) @ np.linalg.inv(X0 @ X0.T); rho = max(abs(np.linalg.eigvals(A - B @ K)))
    ch = [100 * np.linalg.norm(K[r] - Kb[r]) / np.linalg.norm(Kb[r]) for r in range(3)]
    print(f"task {k}: lambda ({l1:g}, {l2:g})  samples {X0.shape[1]}  |eig| {rho:.4f}" + ("  UNSTABLE" if rho >= 1 else "")
          + f"   change vs flown K_bar: roll {ch[0]:.1f}%  pitch {ch[1]:.1f}%  thrust {ch[2]:.1f}%  whole {100*np.linalg.norm(K-Kb)/np.linalg.norm(Kb):.1f}%")
    with open(f"{ng}/K21_{no}_task{k}.csv", "w") as f:
        f.write(",".join(NAMES) + "\n")
        for row in K: f.write(",".join(f"{v:.12f}" for v in row) + "\n")
    tr["K21"][k - 1] = K.tolist(); tr["A21"].append(A.tolist()); tr["B21"].append(B.tolist())
json.dump(tr, open(f"{ng}/truth_{no}.json", "w"), indent=1)
print(f"\nwrote {ng}/K21_{no}_task1..4.csv and truth_{no}.json")
