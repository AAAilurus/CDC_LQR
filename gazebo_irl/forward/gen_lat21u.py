#!/usr/bin/env python3
"""gen_lat21.py (21-state = 19 + q(k-1), p(k-1); MATLAB-style tasks) - forward cost-constrained LQR, LATERAL + VERTICAL lag version (standard experiment).

State (n = 19)
  idx  0..5  : ex, ey, ez, evx, evy, evz                       (physical, the only states with cost)
  idx  6.. 9 : theta, q, theta_c(k-1), theta_c(k-2)            x-channel memory (pitch, pitch rate, past pitch commands)
  idx 10     : theta_c(k-3)
  idx 11..14 : phi, p, phi_c(k-1), phi_c(k-2)                  y-channel memory
  idx 15     : phi_c(k-3)
  idx 16..18 : evz(k-1), dT(k-1), dT(k-2)                      z-channel memory (as in the 9-state version)
Input u = [roll_c, pitch_c, dT]  (APPLIED commands, as the controller must remember them)
Design model (the expert's model; the inverse never sees it), raw least squares on --id-prefix flights, no offset:
  x block rows ex, evx, theta, q  <- [ex, evx, theta, q, theta_c(k-1..k-3), theta_c(k)]
  y block rows ey, evy, phi, p    <- [ey, evy, phi, p, phi_c(k-1..k-3), phi_c(k)]
  z block rows ez, evz            <- [ez, evz, evz(k-1), dT(k-1), dT(k-2), dT(k)]
  memory rows: shift definitions.
Cost Q0 = diag(8,8,12,1.2,1.2,10) on idx 0..5, 0 elsewhere; R0 = diag(10,10,30); C1 = dT^2, C2 = evz^2 (same as before).
Sigma0_k = measured start second moment of the --id-prefix flights (19x19, averaged) with the ez entry = 2 a_k^2 / 3.
Writes <gains>/K19_<out>_task{k}.csv (3x19, state order above), <gains>/truth_<out>.json"""
import argparse, json, os
import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov as dlyap
from scipy.optimize import minimize
ap = argparse.ArgumentParser()
ap.add_argument("--id-prefix", required=True); ap.add_argument("--gains-dir", required=True); ap.add_argument("--out", default="6sLat")
ap.add_argument("--a-max", type=float, default=0.09); ap.add_argument("--lam1-max", type=float, default=8.0); ap.add_argument("--lam2-max", type=float, default=14.0)
ap.add_argument("--targets", default="0:0,2:12,12:2,4:9,9:4,7:7", help="lambda1:lambda2 per task")
ap.add_argument("--anchor-lam", type=float, default=7.0); ap.add_argument("--anchor-s", type=float, default=0.035)
ap.add_argument("--zero-s", default="0.020,0.020", help="(rw_z, rw_vz) actual std of the lambda = (0,0) task")
ap.add_argument("--dwell", type=float, default=1.5); ap.add_argument("--rw-xy", type=float, default=0.029)
ap.add_argument("--r0t", type=float, default=30.0, help="R0 weight on dT (expert true cost)")
a = ap.parse_args()
n, mi = 21, 3
NAMES = ["ex", "ey", "ez", "evx", "evy", "evz", "theta", "q", "thc1", "thc2", "thc3", "phi", "p", "phc1", "phc2", "phc3", "evz1", "dT1", "dT2", "q1", "p1"]
np.set_printoptions(precision=4, suppress=True, linewidth=200)
def build(d):
    E = np.vstack([d[c] - d[c + "_ref"] for c in ("x", "y", "z", "vx", "vy", "vz")]); T = E.shape[1]
    ph, th, dT = d["phi_des"], d["theta_des"], d["delta_T"]
    Z = np.zeros((n, T)); Z[:6] = E
    Z[6] = d["theta_actual"]; Z[7] = d["q_actual"]; Z[8, 1:] = th[:-1]; Z[9, 2:] = th[:-2]; Z[10, 3:] = th[:-3]
    Z[11] = d["phi_actual"]; Z[12] = d["p_actual"]; Z[13, 1:] = ph[:-1]; Z[14, 2:] = ph[:-2]; Z[15, 3:] = ph[:-3]
    Z[16, 1:] = E[5, :-1]; Z[17, 1:] = dT[:-1]; Z[18, 2:] = dT[:-2]; Z[19, 1:] = d["q_actual"][:-1]; Z[20, 1:] = d["p_actual"][:-1]
    U = np.vstack([ph, th, dT]); same = np.ones(T - 1, bool)
    for c in ("x", "y", "vx", "vy", "vz"): same &= np.abs(np.diff(d[c + "_ref"])) < 1e-9   # velocity hops: z_ref ramps
    j = np.arange(4, T - 1); j = j[same[j] & same[j - 1] & same[j - 2] & same[j - 3]]
    if 'control_thrust' in d.dtype.names:
        _s = (d['control_thrust'] <= 20001) | (d['control_thrust'] >= 65534)   # drop saturated motor steps
        j = j[~_s[j] & ~_s[j - 1] & ~_s[j - 2]]
    st = np.where(~same)[0] + 1; st = st[st >= 3]
    return Z, U, j, st
BL = {"x": ([0, 3, 6, 7], [0, 3, 6, 7, 8, 9, 10, 19], 1), "y": ([1, 4, 11, 12], [1, 4, 11, 12, 13, 14, 15, 20], 0), "z": ([2, 5], [2, 5, 16, 17, 18], 2)}
Xs, Us, Ys, S0s = {b: [] for b in BL}, {b: [] for b in BL}, {b: [] for b in BL}, []
used = 0
XF, YF = [], []
for t in range(1, 7):
    pth = f"{a.id_prefix}{t}.csv"
    if not os.path.exists(pth): continue
    d = np.genfromtxt(pth, delimiter=",", names=True); Z, U, j, st = build(d); used += 1
    for b, (rows, regs, ui) in BL.items():
        Xs[b].append(np.vstack([Z[regs][:, j], U[ui][j]])); Ys[b].append(Z[rows][:, j + 1])
    XF.append(np.vstack([Z[:, j], U[:, j]])); YF.append(Z[:, j + 1])
    S0s.append(Z[:, st] @ Z[:, st].T / len(st))
if not used: raise SystemExit(f"no flights at {a.id_prefix}1..6.csv")
A = np.zeros((n, n)); B = np.zeros((n, mi))
print(f"identification from {used} flights")
for b, (rows, regs, ui) in BL.items():
    X, Y = np.hstack(Xs[b]), np.hstack(Ys[b]); V = np.linalg.lstsq(X.T, Y.T, rcond=None)[0].T
    rms = np.sqrt(np.mean((Y - V @ X) ** 2, axis=1))
    for r, ir in enumerate(rows): A[ir, regs] = V[r, :-1]; B[ir, ui] = V[r, -1]
    print(f"  {b}-block rows {[NAMES[i] for i in rows]}  one-step RMS {rms}")
MEAS = [2, 5]   # vertical rows unstructured on [z(21); u(3)] (as the inverse sees them); lateral/attitude rows keep block structure
XFa, YFa = np.hstack(XF), np.hstack(YF); WF = YFa[MEAS] @ XFa.T @ np.linalg.inv(XFa @ XFa.T)
A[MEAS] = WF[:, :n]; B[MEAS] = WF[:, n:]
print(f'UNSTRUCTURED rows {[NAMES[i] for i in MEAS]} from {XFa.shape[1]} samples')
print(f'thrust sum on evz {B[5,2] + A[5,17] + A[5,18]:+.5f}   evx <- theta {A[3,6]:+.5f}')
for (dst, src) in ((8, None), (9, 8), (10, 9), (13, None), (14, 13), (15, 14), (17, None), (18, 17)):
    if src is not None: A[dst, src] = 1
B[8, 1] = 1; B[13, 0] = 1; B[17, 2] = 1; A[16, 5] = 1; A[19, 7] = 1; A[20, 12] = 1
ol = max(abs(np.linalg.eigvals(A)))
print(f"open-loop spectral radius {ol:.4f}")
Q0 = np.zeros((n, n)); Q0[:6, :6] = np.diag([8, 8, 12, 1.2, 1.2, 10.]); R0 = np.diag([10, 10, a.r0t])
Q1, R1 = np.zeros((n, n)), np.diag([0, 0, 1.]); Q2 = np.zeros((n, n)); Q2[5, 5] = 1; R2 = np.zeros((mi, mi))
Sb = np.mean(S0s, axis=0); Sb[2, :] = 0; Sb[:, 2] = 0
def Sof(ak): S = Sb.copy(); S[2, 2] = 2 * ak * ak / 3; return S
def Kof(l):
    Q = Q0 + l[0] * Q1 + l[1] * Q2; R = R0 + l[0] * R1 + l[1] * R2
    P = solve_discrete_are(A, B, Q + 1e-9 * np.eye(n), R); return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
def J(K, Q, R, S): Acl = A - B @ K; return float(np.trace(dlyap(Acl.T, Q + K.T @ R @ K) @ S))
def solve(S, c1, c2):
    def nd(l):
        K = Kof(l); gg = np.array([J(K, Q1, R1, S) - c1, J(K, Q2, R2, S) - c2]); return -(J(K, Q0, R0, S) + l @ gg), -gg
    r = minimize(nd, [0.1, 0.0], jac=True, method="L-BFGS-B", bounds=[(0, 1e4)] * 2, options=dict(ftol=1e-15, gtol=1e-12, maxiter=5000))
    l = np.where(r.x < 1e-6, 0.0, r.x); return l, Kof(l)

TRUNC = 0.9113   # variance of a normal redrawn beyond 2.5 sigma, relative to sigma^2 (flight script _trunc_normal)
from scipy.linalg import solve_discrete_lyapunov as _dl
SXY = a.rw_xy * np.sqrt(TRUNC)
def S_unit(K, which):
    # stationary start covariance of the hop process (absolute x/y hops, vertical midpoint velocity hops)
    W = a.dwell; Ph = np.linalg.matrix_power(A - B @ K, int(round(W / 0.01))); nw = 4   # w = (dz, v, dx, dy)
    G0 = np.zeros((n, nw)); G1 = np.zeros((n, nw))
    G0[2, 0] = -1; G0[2, 1] = W / 2; G1[2, 0] = 1; G1[2, 1] = W / 2
    G0[5, 1] = -1; G1[5, 1] = 1
    G0[0, 2] = -1; G1[0, 2] = 1; G0[1, 3] = -1; G1[1, 3] = 1
    F = np.zeros((n + nw, n + nw)); F[:n, :n] = Ph; F[:n, n:] = G1; Gw = np.vstack([G0, np.eye(nw)])
    Wc = np.diag({"z": [1, 0, 0, 0], "v": [0, 1, 0, 0], "xy": [0, 0, SXY ** 2, SXY ** 2]}[which])
    S = _dl(F, Gw @ Wc @ Gw.T)[:n, :n]; return 0.5 * (S + S.T)
def Sof3(K, vz2, vv2): return vz2 * S_unit(K, "z") + vv2 * S_unit(K, "v") + S_unit(K, "xy")
LAM = [tuple(float(x) for x in p_.split(":")) for p_ in a.targets.split(",")]
Ka = Kof([a.anchor_lam, a.anchor_lam]); Sa = Sof3(Ka, a.anchor_s ** 2, a.anchor_s ** 2)
c1, c2 = J(Ka, Q1, R1, Sa), J(Ka, Q2, R2, Sa)
print(f"\nfixed constraint levels (same for every task, MATLAB style): c1 = {c1:.6g}  c2 = {c2:.6g}   dwell {a.dwell} s")
os.makedirs(a.gains_dir, exist_ok=True)
truth = dict(model="19-state lateral+vertical lag, MATLAB-style tasks (fixed c, Sigma0 shape varies via vertical velocity hops)", state=NAMES, mass=0.0282, dt=0.01,
             q0=[8, 8, 12, 1.2, 1.2, 10], r0=[10, 10, a.r0t], c1=c1, c2=c2, id_prefix=a.id_prefix, A=A.tolist(), B=B.tolist(), dwell=a.dwell, rw_xy=a.rw_xy,
             lambda1=[], lambda2=[], K21=[], Sigma0=[], sigma_z=[], sigma_vz=[])
zs = [float(x) for x in a.zero_s.split(",")]
for k, tg in enumerate(LAM, 1):
    if tg[0] == 0 and tg[1] == 0:
        x = np.array([zs[0] ** 2, zs[1] ** 2])
    else:
        K = Kof(tg); Sz, Svv, Sx = S_unit(K, "z"), S_unit(K, "v"), S_unit(K, "xy")
        M = np.array([[J(K, Q1, R1, Sz), J(K, Q1, R1, Svv)], [J(K, Q2, R2, Sz), J(K, Q2, R2, Svv)]])
        x = np.linalg.solve(M, np.array([c1, c2]) - np.array([J(K, Q1, R1, Sx), J(K, Q2, R2, Sx)]))
        if min(x) <= 0: raise SystemExit(f"target {tg} not reachable with dwell {a.dwell} s (var dz {x[0]:.3g}, var v {x[1]:.3g}); try a shorter --dwell")
    for _ in range(3):   # Sigma0 depends on the closed loop; re-solve at the resulting K (fixed point)
        Kc = Kof(tg) if (tg[0] or tg[1]) else Kof([0, 0]); S = Sof3(Kc, *x); l, K = solve(S, c1, c2)
    rho = max(abs(np.linalg.eigvals(A - B @ K)))
    rz, rv = float(np.sqrt(x[0] / TRUNC)), float(np.sqrt(x[1] / TRUNC))
    print(f"task {k}: target lambda {tg}  -> flight --rw-z {rz:.4f} --rw-vz {rv:.4f} --rw-dwell {a.dwell}   start std ez {np.sqrt(S[2,2]):.4f} evz {np.sqrt(S[5,5]):.4f} corr {S[2,5]/np.sqrt(S[2,2]*S[5,5]):+.2f}")
    print(f"   forward solve lambda = ({l[0]:.3f}, {l[1]:.3f})  J/c = ({J(K,Q1,R1,S)/c1:.3f}, {J(K,Q2,R2,S)/c2:.3f})  |eig|max {rho:.4f}"
          + ("  UNSTABLE" if rho >= 1 else "") + ("  MISMATCH" if np.max(np.abs(l - np.array(tg))) > 0.05 else ""))
    print("   thrust row [ez, evz, evz1, dT1, dT2]:", np.round(K[2, [2, 5, 16, 17, 18]], 4))
    with open(os.path.join(a.gains_dir, f"K21_{a.out}_task{k}.csv"), "w") as f:
        f.write(",".join(NAMES) + "\n")
        for row in K: f.write(",".join(f"{v:.12f}" for v in row) + "\n")
    truth["lambda1"].append(float(l[0])); truth["lambda2"].append(float(l[1])); truth["K21"].append(K.tolist()); truth["Sigma0"].append(S.tolist())
    truth["sigma_z"].append(round(rz, 4)); truth["sigma_vz"].append(round(rv, 4))
json.dump(truth, open(os.path.join(a.gains_dir, f"truth_{a.out}.json"), "w"), indent=1)
print(f"\nwrote {a.gains_dir}/K21_{a.out}_task1..{len(LAM)}.csv and truth_{a.out}.json")
