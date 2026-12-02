#!/usr/bin/env python3
"""redesign_pertask.py - vertical expert per task, optimal on that task's own one-step model (the same Phi_hat the inverse builds).
model x = [ez, evz, evz(k-1), dT(k-1), dT(k-2)], u = dT; rows ez, evz by unstructured LS from the task's flight (saturated
motor steps and hop-crossing pairs excluded), delay rows are shifts.  K = DARE(A_k, B_k, diag(12, 10 + l2, 0, 0, 0), 30 + l1).
Only the thrust row (ez, evz, evz1, dT1, dT2) of the K_aug file changes; lateral gains are kept.
usage: python3 redesign_pertask.py SRC_GAINS_DIR SRC_OUT DATA_PREFIX NEW_GAINS_DIR NEW_OUT"""
import sys, os, json
import numpy as np
from scipy.linalg import solve_discrete_are
np.set_printoptions(precision=4, suppress=True, linewidth=200)
sg, so, dp, ng, no = sys.argv[1:6]
tr = json.load(open(f"{sg}/truth_{so}.json")); os.makedirs(ng, exist_ok=True)
def vload(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    ez, evz, dT = d["z"] - d["z_ref"], d["vz"] - d["vz_ref"], d["delta_T"]; T = len(ez)
    sh = lambda x, i: np.r_[np.zeros(i), x[:-i]]
    Z = np.vstack([ez, evz, sh(evz, 1), sh(dT, 1), sh(dT, 2)]); same = np.ones(T - 1, bool)
    for c in ("x_ref", "y_ref", "vx_ref", "vy_ref", "vz_ref"): same &= np.abs(np.diff(d[c])) < 1e-9
    s = (d["control_thrust"] <= 20001) | (d["control_thrust"] >= 65534)
    j = np.arange(4, T - 1); ok = ~s[j] & ~s[j - 1] & ~s[j - 2]
    for m in range(4): ok &= same[j - m]
    j = j[ok]; return Z[:, j], dT[None, j], Z[:, j + 1]
tr["A5"], tr["B5"], tr["design"] = [], [], "per-task vertical model (redesign_pertask.py)"
for k in range(1, len(tr["K9"]) + 1):
    X0, U0, X1 = vload(f"{dp}{k}.csv"); Z0 = np.vstack([X0, U0])
    W = X1 @ Z0.T @ np.linalg.inv(Z0 @ Z0.T)
    A = np.zeros((5, 5)); B = np.zeros((5, 1)); A[:2] = W[:2, :5]; B[:2] = W[:2, 5:]; A[2, 1] = 1; B[3, 0] = 1; A[4, 3] = 1
    l1, l2 = tr["lambda1"][k - 1], tr["lambda2"][k - 1]
    Q = np.diag([12.0, 10.0 + l2, 0, 0, 0]) + 1e-9 * np.eye(5); R = np.array([[30.0 + l1]])
    P = solve_discrete_are(A, B, Q, R); K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    Kb = -(U0 @ X0.T) @ np.linalg.inv(X0 @ X0.T); rho = max(abs(np.linalg.eigvals(A - B @ K)))
    print(f"task {k}: lambda ({l1:g}, {l2:g})  thrust sum {B[1,0] + A[1,3] + A[1,4]:+.4f}  |eig| {rho:.4f}" + ("  UNSTABLE" if rho >= 1 else ""))
    print(f"   flown K_bar   {Kb[0]}\n   new expert K  {K[0]}   change {100*np.linalg.norm(K[0]-Kb[0])/np.linalg.norm(Kb[0]):.1f}%")
    f = f"{sg}/Kaug_{so}_task{k}.csv"; hdr = open(f).readline(); Ka = np.loadtxt(f, delimiter=",", skiprows=1)
    Ka[2, 2], Ka[2, 5], Ka[2, 14], Ka[2, 12], Ka[2, 13] = K[0]
    with open(f"{ng}/Kaug_{no}_task{k}.csv", "w") as g:
        g.write(hdr)
        for row in Ka: g.write(",".join(f"{v:.12f}" for v in row) + "\n")
    K9 = np.array(tr["K9"][k - 1]); K9[2, [2, 5, 6, 7, 8]] = K[0]; tr["K9"][k - 1] = K9.tolist()
    tr["A5"].append(A.tolist()); tr["B5"].append(B.tolist())
json.dump(tr, open(f"{ng}/truth_{no}.json", "w"), indent=1)
print(f"\nwrote {ng}/Kaug_{no}_task1..4.csv and truth_{no}.json")
