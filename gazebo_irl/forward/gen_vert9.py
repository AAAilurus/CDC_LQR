#!/usr/bin/env python3
"""gen_vert9.py - VERTICAL (thrust) lag model only, MATLAB-style tasks.
z = [ex, ey, ez, evx, evy, evz, evz(k-1), dT(k-1), dT(k-2)], u = [roll_c, pitch_c, dT]  ([z;u] is 12 x 12)
Q0 = diag(8,8,12,1.2,1.2,10, 0,0,0) (delay block 0), R0 = diag(10,10,r0t); C1 = dT^2, C2 = evz^2, fixed c, Sigma0 via velocity hops.
Vertical rows: unstructured least squares on [z;u] (the same way the inverse estimates Phi_hat). x/y rows: hover physics.
Writes Kaug_<out>_task{k}.csv (3x15 K_aug layout: dT1 col 12, dT2 col 13, evz1 col 14) and truth_<out>.json (K9)."""
import argparse, json, os
import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov as dlyap
from scipy.optimize import minimize

ap = argparse.ArgumentParser()
ap.add_argument("--id", required=True); ap.add_argument("--gains-dir", required=True); ap.add_argument("--out", default="6sV9")
ap.add_argument("--r0t", type=float, default=30.0); ap.add_argument("--targets", default="0:0,2:12,12:2,4:9,9:4,7:7")
ap.add_argument("--anchor-lam", type=float, default=7.0); ap.add_argument("--anchor-s", type=float, default=0.035)
ap.add_argument("--zero-s", default="0.020,0.020"); ap.add_argument("--dwell", type=float, default=1.5); ap.add_argument("--rw-xy", type=float, default=0.029)
a = ap.parse_args()
n, mi, dt, g = 9, 3, 0.01, 9.81
NAMES = ["ex", "ey", "ez", "evx", "evy", "evz", "evz1", "dT1", "dT2"]
np.set_printoptions(precision=4, suppress=True, linewidth=200)


def build(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    E = np.vstack([d[c] - d[c + "_ref"] for c in ("x", "y", "z", "vx", "vy", "vz")]); T = E.shape[1]; dT = d["delta_T"]
    Z = np.zeros((n, T)); Z[:6] = E; Z[6, 1:] = E[5, :-1]; Z[7, 1:] = dT[:-1]; Z[8, 2:] = dT[:-2]
    U = np.vstack([d["phi_des"], d["theta_des"], dT]); same = np.ones(T - 1, bool)
    for c in ("x_ref", "y_ref", "vx_ref", "vy_ref", "vz_ref"): same &= np.abs(np.diff(d[c])) < 1e-9
    if not np.any(np.abs(d["vz_ref"]) > 1e-12): same &= np.abs(np.diff(d["z_ref"])) < 1e-9
    j = np.arange(3, T - 1); j = j[same[j] & same[j - 1] & same[j - 2]]
    if 'control_thrust' in d.dtype.names:
        _ct = d['control_thrust']; _s = (_ct <= 20001) | (_ct >= 65534)
        j = j[~_s[j] & ~_s[j - 1] & ~_s[j - 2]]
    return np.vstack([Z[:, j], U[:, j]]), Z[:, j + 1]


Xs, Ys = zip(*[build(p) for p in a.id.split(",")]); X, Y = np.hstack(Xs), np.hstack(Ys)
Wv = Y[[2, 5]] @ X.T @ np.linalg.inv(X @ X.T)
res = Y[[2, 5]] - Wv @ X
print(f"identification from {len(Xs)} flights, {X.shape[1]} samples; vertical one-step RMS {np.sqrt(np.mean(res**2, axis=1))}")
A = np.zeros((n, n)); B = np.zeros((n, mi))
A[[2, 5]] = Wv[:, :n]; B[[2, 5]] = Wv[:, n:]
A[0, 0] = A[1, 1] = A[3, 3] = A[4, 4] = 1; A[0, 3] = A[1, 4] = dt
B[0, 1] = 0.5 * dt * dt * g; B[3, 1] = dt * g
B[1, 0] = -0.5 * dt * dt * g; B[4, 0] = -dt * g
A[6, 5] = 1; B[7, 2] = 1; A[8, 7] = 1
print("vertical rows [ez, evz] on [ex ey ez evx evy evz evz1 dT1 dT2 | roll pitch dT]:\n", Wv)
print(f"thrust effect on evz: dT {B[5,2]:+.5f}  dT(k-1) {A[5,7]:+.5f}  dT(k-2) {A[5,8]:+.5f}  sum {B[5,2]+A[5,7]+A[5,8]:+.5f}")
print(f"open-loop spectral radius {max(abs(np.linalg.eigvals(A))):.4f}")
Q0 = np.zeros((n, n)); Q0[:6, :6] = np.diag([8, 8, 12, 1.2, 1.2, 10.]); R0 = np.diag([10, 10, a.r0t])
Q1, R1 = np.zeros((n, n)), np.diag([0, 0, 1.]); Q2 = np.zeros((n, n)); Q2[5, 5] = 1; R2 = np.zeros((mi, mi))


def Kof(l):
    Q = Q0 + l[0] * Q1 + l[1] * Q2; R = R0 + l[0] * R1 + l[1] * R2
    P = solve_discrete_are(A, B, Q + 1e-9 * np.eye(n), R); return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
def J(K, Q, R, S): return float(np.trace(dlyap((A - B @ K).T, Q + K.T @ R @ K) @ S))
def solve(S, c1, c2):
    def nd(l):
        K = Kof(l); gg = np.array([J(K, Q1, R1, S) - c1, J(K, Q2, R2, S) - c2]); return -(J(K, Q0, R0, S) + l @ gg), -gg
    r = minimize(nd, [0.1, 0.0], jac=True, method="L-BFGS-B", bounds=[(0, 1e4)] * 2, options=dict(ftol=1e-15, gtol=1e-12, maxiter=5000))
    l = np.where(r.x < 1e-6, 0.0, r.x); return l, Kof(l)


TRUNC = 0.9113; SXY = a.rw_xy * np.sqrt(TRUNC)
def S_unit(K, which):
    W = a.dwell; Ph = np.linalg.matrix_power(A - B @ K, int(round(W / dt))); nw = 4
    G0 = np.zeros((n, nw)); G1 = np.zeros((n, nw))
    G0[2, 0] = -1; G0[2, 1] = W / 2; G1[2, 0] = 1; G1[2, 1] = W / 2
    G0[5, 1] = -1; G1[5, 1] = 1
    G0[0, 2] = -1; G1[0, 2] = 1; G0[1, 3] = -1; G1[1, 3] = 1
    F = np.zeros((n + nw, n + nw)); F[:n, :n] = Ph; F[:n, n:] = G1; Gw = np.vstack([G0, np.eye(nw)])
    Wc = np.diag({"z": [1, 0, 0, 0], "v": [0, 1, 0, 0], "xy": [0, 0, SXY ** 2, SXY ** 2]}[which])
    S = dlyap(F, Gw @ Wc @ Gw.T)[:n, :n]; return 0.5 * (S + S.T)
def Sof3(K, z2, v2): return z2 * S_unit(K, "z") + v2 * S_unit(K, "v") + S_unit(K, "xy")


LAM = [tuple(float(x) for x in p_.split(":")) for p_ in a.targets.split(",")]
Ka = Kof([a.anchor_lam, a.anchor_lam]); Sa = Sof3(Ka, a.anchor_s ** 2, a.anchor_s ** 2)
c1, c2 = J(Ka, Q1, R1, Sa), J(Ka, Q2, R2, Sa)
print(f"\nR0 = diag(10, 10, {a.r0t})   fixed constraint levels (same for every task): c1 = {c1:.6g}  c2 = {c2:.6g}   dwell {a.dwell} s")
os.makedirs(a.gains_dir, exist_ok=True)
truth = dict(model="9-state vertical (thrust) lag only, MATLAB-style tasks", state=NAMES, dt=dt, q0=[8, 8, 12, 1.2, 1.2, 10], r0=[10, 10, a.r0t],
             c1=c1, c2=c2, A=A.tolist(), B=B.tolist(), dwell=a.dwell, rw_xy=a.rw_xy, id=a.id,
             lambda1=[], lambda2=[], K9=[], Sigma0=[], sigma_z=[], sigma_vz=[])
zs = [float(x) for x in a.zero_s.split(",")]
for k, tg in enumerate(LAM, 1):
    if tg[0] == 0 and tg[1] == 0: x = np.array([zs[0] ** 2, zs[1] ** 2])
    else:
        K = Kof(tg); Sz, Sv, Sx = S_unit(K, "z"), S_unit(K, "v"), S_unit(K, "xy")
        M = np.array([[J(K, Q1, R1, Sz), J(K, Q1, R1, Sv)], [J(K, Q2, R2, Sz), J(K, Q2, R2, Sv)]])
        x = np.linalg.solve(M, np.array([c1, c2]) - np.array([J(K, Q1, R1, Sx), J(K, Q2, R2, Sx)]))
        if min(x) <= 0: raise SystemExit(f"target {tg} not reachable (var dz {x[0]:.3g}, var v {x[1]:.3g})")
    Kc = Kof(tg) if (tg[0] or tg[1]) else Kof([0, 0]); S = Sof3(Kc, *x); l, K = solve(S, c1, c2)
    rho = max(abs(np.linalg.eigvals(A - B @ K))); rz, rv = float(np.sqrt(x[0] / TRUNC)), float(np.sqrt(x[1] / TRUNC))
    print(f"task {k}: target {tg} -> forward lambda ({l[0]:.3f}, {l[1]:.3f})  J/c = ({J(K,Q1,R1,S)/c1:.3f}, {J(K,Q2,R2,S)/c2:.3f})  |eig| {rho:.4f}"
          + ("  UNSTABLE" if rho >= 1 else "") + ("  MISMATCH" if np.max(np.abs(l - np.array(tg))) > 0.05 else "") + f"   flight --rw-z {rz:.4f} --rw-vz {rv:.4f}")
    print(f"   K roll row [ey, evy] {np.round(K[0,[1,4]],4)}  pitch row [ex, evx] {np.round(K[1,[0,3]],4)}  thrust row [ez, evz, evz1, dT1, dT2] {np.round(K[2,[2,5,6,7,8]],4)}")
    Kaug = np.zeros((3, 15)); Kaug[:, :6] = K[:, :6]; Kaug[:, 12] = K[:, 7]; Kaug[:, 13] = K[:, 8]; Kaug[:, 14] = K[:, 6]
    with open(os.path.join(a.gains_dir, f"Kaug_{a.out}_task{k}.csv"), "w") as f:
        f.write("ex,ey,ez,evx,evy,evz,phi,theta,phid1,thetad1,phid2,thetad2,dT1,dT2,evz1\n")
        for row in Kaug: f.write(",".join(f"{v:.12f}" for v in row) + "\n")
    truth["lambda1"].append(float(l[0])); truth["lambda2"].append(float(l[1])); truth["K9"].append(K.tolist()); truth["Sigma0"].append(S.tolist())
    truth["sigma_z"].append(round(rz, 4)); truth["sigma_vz"].append(round(rv, 4))
json.dump(truth, open(os.path.join(a.gains_dir, f"truth_{a.out}.json"), "w"), indent=1)
print(f"\nwrote {a.gains_dir}/Kaug_{a.out}_task1..{len(LAM)}.csv (3x15 K_aug) and truth_{a.out}.json")
