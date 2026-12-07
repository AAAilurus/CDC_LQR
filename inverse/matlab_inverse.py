#!/usr/bin/env python3
"""matlab_inverse.py -- Part B of Hlambda1steparmijo.m (Zou), ported line by line, for the Crazyflie flights.
X0t,U0t,X1t: every (x_t, u_t, x_t+1) pair inside one reference hop (a hop = one MATLAB trajectory), u = APPLIED command.
Lambda_t = Z0t Z0t'/T, X1bar_t = X1t Z0t'/T, K_bar = -(U0t/X0t), Phi_hat = [I;-K_bar](X1bar_t/Lambda_t).
Alternating PGD + Armijo exactly as MATLAB (maxAlt 6000, tol 1e-8, lam_max 5e3, q_floor 1e-9, rho 1e-6,
beta 0.5, c1 1e-4, eta_min 1e-14, Q0 = 0.1 I, lambda = 0). No model, no structure, no KKT step.
Constraints: C1 = dT^2 (R1 = diag(0,0,1)), C2 = evz^2 (Q2 = e_evz e_evz').
usage: python3 matlab_inverse.py --tasks t1.csv,t2.csv,... (same task flights joined with '+') --r0 10,10,30 [--state e6|lag19|lag21] [--truth truth.json]"""
import argparse, json
import numpy as np
from scipy.linalg import solve_discrete_lyapunov as dlyap

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", required=True)
ap.add_argument("--r0", default="10,10,30")
ap.add_argument("--state", default="e6", choices=["e6", "e9", "lag19", "lag21", "lag31"])
ap.add_argument("--truth", default="")
ap.add_argument("--q0-diag", action="store_true", help="learn only diag of the physical 6x6 Q0 (off-diagonals and augmented block fixed to 0)")
ap.add_argument("--lat-model", action="store_true", help="12x12 only: lateral rows (ex, ey, evx, evy) of [A B] from the design model in --truth (hover physics); vertical rows from data")
ap.add_argument("--max-iter", type=int, default=6000)
ap.add_argument("--tol", type=float, default=1e-8)
ap.add_argument("--kkt", action="store_true", help="KKT certificate (Zou): lambda_i = 0 on tasks where J_i(K_bar, Phi_hat) < (1 - kkt_tol) c_i; needs --truth for Sigma0, c")
ap.add_argument("--kkt-tol", type=float, default=0.5)
ap.add_argument("--q0-phys", action="store_true", help="Q0 = [Q_phys(6x6, full PSD) 0; 0 0]: augmented (delay) block and cross terms forced to 0")
a = ap.parse_args()


def state_matrix(d):
    E = np.vstack([d[c] - d[c + "_ref"] for c in ("x", "y", "z", "vx", "vy", "vz")]); T = E.shape[1]
    if a.state == "e6": return E
    if a.state == "e9":   # vertical (thrust) lag only: [e(6), evz(k-1), dT(k-1), dT(k-2)]
        Z = np.zeros((9, T)); Z[:6] = E; Z[6, 1:] = E[5, :-1]; dTc = d["delta_T"]; Z[7, 1:] = dTc[:-1]; Z[8, 2:] = dTc[:-2]; return Z
    ph, th, dT = d["phi_des"], d["theta_des"], d["delta_T"]
    if a.state == "lag31":   # 8-step roll/pitch command history: [e(6), theta, q, thc1..8, phi, p, phc1..8, evz1, dT1, dT2, q1, p1]
        Z = np.zeros((31, T)); Z[:6] = E; Z[6] = d["theta_actual"]; Z[7] = d["q_actual"]; Z[16] = d["phi_actual"]; Z[17] = d["p_actual"]
        for i in range(1, 9): Z[7 + i, i:] = th[:-i]; Z[17 + i, i:] = ph[:-i]
        Z[26, 1:] = E[5, :-1]; Z[27, 1:] = dT[:-1]; Z[28, 2:] = dT[:-2]; Z[29, 1:] = d["q_actual"][:-1]; Z[30, 1:] = d["p_actual"][:-1]
        return Z
    n = 19 if a.state == "lag19" else 21
    Z = np.zeros((n, T)); Z[:6] = E
    Z[6] = d["theta_actual"]; Z[7] = d["q_actual"]; Z[8, 1:] = th[:-1]; Z[9, 2:] = th[:-2]; Z[10, 3:] = th[:-3]
    Z[11] = d["phi_actual"]; Z[12] = d["p_actual"]; Z[13, 1:] = ph[:-1]; Z[14, 2:] = ph[:-2]; Z[15, 3:] = ph[:-3]
    Z[16, 1:] = E[5, :-1]; Z[17, 1:] = dT[:-1]; Z[18, 2:] = dT[:-2]
    if n == 21: Z[19, 1:] = d["q_actual"][:-1]; Z[20, 1:] = d["p_actual"][:-1]
    return Z


def load_pairs(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    X = state_matrix(d); U = np.vstack([d["phi_des"], d["theta_des"], d["delta_T"]]); T = X.shape[1]
    same = np.ones(T - 1, bool)
    for c in ("x_ref", "y_ref", "vx_ref", "vy_ref", "vz_ref"): same &= np.abs(np.diff(d[c])) < 1e-9
    if not np.any(np.abs(d["vz_ref"]) > 1e-12): same &= np.abs(np.diff(d["z_ref"])) < 1e-9
    lag = 0 if a.state == "e6" else (8 if a.state == "lag31" else 3)
    j = np.arange(lag + 1, T - 1); ok = np.ones(len(j), bool)
    for m_ in range(lag + 1): ok &= same[j - m_]
    if 'control_thrust' in d.dtype.names:
        _ct = d['control_thrust']; _s = (_ct <= 20001) | (_ct >= 65534)
        ok &= ~_s[j] & ~_s[np.maximum(j - 1, 0)] & ~_s[np.maximum(j - 2, 0)]
    j = j[ok]
    return X[:, j], U[:, j], X[:, j + 1]


tasks = a.tasks.split(","); paper_data = []
for k, t in enumerate(tasks):
    parts = [load_pairs(p) for p in t.split("+")]
    X0t = np.hstack([p[0] for p in parts]); U0t = np.hstack([p[1] for p in parts]); X1t = np.hstack([p[2] for p in parts])
    t_total = X0t.shape[1]; Z0t = np.vstack([X0t, U0t])
    Lambda_t = (Z0t @ Z0t.T) / t_total; X1bar_t = (X1t @ Z0t.T) / t_total
    K_bar = -(U0t @ X0t.T) @ np.linalg.inv(X0t @ X0t.T)
    n = X0t.shape[0]
    Phi_hat = np.vstack([np.eye(n), -K_bar]) @ (X1bar_t @ np.linalg.inv(Lambda_t))
    if a.lat_model:   # lateral rows of [A_hat B_hat] from the design model; Phi = [I; -K_bar] W
        _tr = json.load(open(a.truth)); _AB = np.hstack([np.array(_tr['A']), np.array(_tr['B'])])
        _n = Phi_hat.shape[0] - 3; _W = Phi_hat[:_n].copy()
        for _r in (0, 1, 3, 4): _W[_r] = _AB[_r]
        Phi_hat = np.vstack([_W, -K_bar @ _W])
    rho = max(abs(np.linalg.eigvals(Phi_hat)))
    print(f"Task {k+1}: samples {t_total}, rank(Lambda)={np.linalg.matrix_rank(Lambda_t)}, rho(Phi_hat)={rho:.4f}" + ("  UNSTABLE" if rho >= 1 else ""))
    paper_data.append(dict(Phi_hat=Phi_hat, K_bar=K_bar))

K_tasks = len(paper_data); m = 3; N = 2
R0_true = np.diag([float(v) for v in a.r0.split(",")])
Qi = np.zeros((N, n, n)); Ri = np.zeros((N, m, m)); Ri[0] = np.diag([0, 0, 1.0]); Qi[1][5, 5] = 1.0


def blkdiag(A_, B_):
    M = np.zeros((A_.shape[0] + B_.shape[0], A_.shape[1] + B_.shape[1])); M[:A_.shape[0], :A_.shape[1]] = A_; M[A_.shape[0]:, A_.shape[1]:] = B_; return M
def solveH(Q_tot, R_tot, Phi_hat):
    H = dlyap(Phi_hat.T, blkdiag(Q_tot, R_tot)); return 0.5 * (H + H.T)
def totals(Q0, lam):
    Q_tot, R_tot = Q0.copy(), R0_true.copy()
    for i in range(N): Q_tot = Q_tot + lam[i] * Qi[i]; R_tot = R_tot + lam[i] * Ri[i]
    return Q_tot, R_tot
def evalLossGrad(Q0, lam, Phi_hat, K_bar, need_grad=True):
    Q_tot, R_tot = totals(Q0, lam); H = solveH(Q_tot, R_tot, Phi_hat)
    H_ux = H[n:, :n]; H_uu = 0.5 * (H[n:, n:] + H[n:, n:].T) + 1e-9 * np.eye(m)
    residual = H_ux - H_uu @ K_bar; loss = 0.5 * np.linalg.norm(residual, "fro") ** 2
    if not need_grad: return loss, None, None
    Sproj = blkdiag(np.zeros((n, n)), np.eye(m)); A_sel = np.vstack([np.eye(n), -K_bar])
    PsiH = Sproj @ H @ (A_sel @ A_sel.T); PsiH = 0.5 * (PsiH + PsiH.T)
    Z = dlyap(Phi_hat, PsiH); Z = 0.5 * (Z + Z.T)
    gQ0 = 0.5 * (Z[:n, :n] + Z[:n, :n].T)
    gLam = np.array([np.trace(Z @ blkdiag(Qi[i], Ri[i])) for i in range(N)])
    return loss, gQ0, gLam
def evalK_paper(Q0, lam, Phi_hat):
    Q_tot, R_tot = totals(Q0, lam); H = solveH(Q_tot, R_tot, Phi_hat)
    H_uu = 0.5 * (H[n:, n:] + H[n:, n:].T) + 1e-9 * np.eye(m); return np.linalg.solve(H_uu, H[n:, :n])
def projPSD(Q, floor_val):
    Q = 0.5 * (Q + Q.T); w, V = np.linalg.eigh(Q); Qp = V @ np.diag(np.maximum(w, floor_val)) @ V.T; return 0.5 * (Qp + Qp.T)
def projQ0(Q, floor_val):
    if a.q0_diag:
        Qp = np.zeros_like(Q); Qp[:6, :6] = np.diag(np.maximum(np.diag(Q)[:6], floor_val)); return Qp
    if not a.q0_phys: return projPSD(Q, floor_val)
    Qp = np.zeros_like(Q); Qp[:6, :6] = projPSD(Q[:6, :6], floor_val); return Qp


maxAlt, tol_alt, lam_max, lam_floor, q_floor = a.max_iter, a.tol, 5e3, 0.0, 1e-9
fixed = np.zeros((N, K_tasks), bool)
if a.kkt:
    trk = json.load(open(a.truth)); cv = [float(trk["c1"]), float(trk["c2"])]
    print(f"KKT certificate (slack if J < {1 - a.kkt_tol:.2f} c -> lambda = 0)")
    for k in range(K_tasks):
        P, Kb = paper_data[k]["Phi_hat"], paper_data[k]["K_bar"]; S0 = np.array(trk["Sigma0"][k])
        Acl = P[:n, :] @ np.vstack([np.eye(n), -Kb]) if False else (np.hstack([np.eye(n), np.zeros((n, m))]) @ P @ np.vstack([np.eye(n), -Kb]))
        row = []
        for i in range(N):
            J = float(np.trace(dlyap(Acl.T, Qi[i] + Kb.T @ Ri[i] @ Kb) @ S0)); fixed[i, k] = J < (1 - a.kkt_tol) * cv[i]
            row.append(f"J{i+1}/c{i+1} = {J/cv[i]:6.3f} {'slack -> 0' if fixed[i, k] else 'active'}")
        print(f"  Task {k+1}: " + "   ".join(row))
rho_q, rho_lam = 1e-6, 1e-6
beta, c1, eta_min = 0.5, 1e-4, 1e-14
Q0_hat = projQ0(0.1 * np.eye(n), 1e-9); lambda_hat = np.zeros((N, K_tasks)); hist_obj = []
for it in range(maxAlt):
    for k in range(K_tasks):
        P, Kb = paper_data[k]["Phi_hat"], paper_data[k]["K_bar"]
        lam_k = lambda_hat[:, k].copy()
        loss_k, _, gLam_k = evalLossGrad(Q0_hat, lam_k, P, Kb)
        gLam_k = gLam_k + 2 * rho_lam * lam_k
        alpha = 1.0
        while alpha > eta_min:
            lam_cand = np.minimum(np.maximum(lam_k - alpha * gLam_k, lam_floor), lam_max)
            lam_cand[fixed[:, k]] = 0.0
            step_norm2 = float((lam_cand - lam_k) @ (lam_cand - lam_k))
            lc = evalLossGrad(Q0_hat, lam_cand, P, Kb, False)[0] + rho_lam * float(lam_cand @ lam_cand)
            ref = loss_k + rho_lam * float(lam_k @ lam_k)
            if lc <= ref - (c1 / alpha) * step_norm2: break
            alpha = beta * alpha
        lambda_hat[:, k] = np.minimum(np.maximum(lam_k - alpha * gLam_k, lam_floor), lam_max)
        lambda_hat[fixed[:, k], k] = 0.0
    total_loss = 0.0; gQ0_total = np.zeros((n, n))
    for k in range(K_tasks):
        l_, g_, _ = evalLossGrad(Q0_hat, lambda_hat[:, k], paper_data[k]["Phi_hat"], paper_data[k]["K_bar"])
        total_loss += l_; gQ0_total += g_
    total_loss += rho_q * np.trace(Q0_hat.T @ Q0_hat); gQ0_total += 2 * rho_q * Q0_hat
    alpha = 1.0
    while alpha > eta_min:
        Q0_cand = projQ0(Q0_hat - alpha * gQ0_total, q_floor)
        step_norm2 = np.linalg.norm(Q0_cand - Q0_hat, "fro") ** 2
        loss_cand = sum(evalLossGrad(Q0_cand, lambda_hat[:, k], paper_data[k]["Phi_hat"], paper_data[k]["K_bar"], False)[0] for k in range(K_tasks)) + rho_q * np.trace(Q0_cand.T @ Q0_cand)
        if loss_cand <= total_loss - (c1 / alpha) * step_norm2: break
        alpha = beta * alpha
    Q0_hat = projQ0(Q0_hat - alpha * gQ0_total, q_floor)
    obj = sum(evalLossGrad(Q0_hat, lambda_hat[:, k], paper_data[k]["Phi_hat"], paper_data[k]["K_bar"], False)[0] + rho_lam * float(lambda_hat[:, k] @ lambda_hat[:, k]) for k in range(K_tasks)) + rho_q * np.trace(Q0_hat.T @ Q0_hat)
    hist_obj.append(obj)
    if it % 500 == 0: print(f"iter {it:4d}  obj {obj:.6e}", flush=True)
    if it > 0 and abs(hist_obj[-1] - hist_obj[-2]) < tol_alt: print(f"converged at iter {it}"); break

np.set_printoptions(precision=3, suppress=True, linewidth=180)
print(f"\nfinal objective {hist_obj[-1]:.6e}")
print("Recovered Q0_hat (full PSD), physical block:\n", Q0_hat[:6, :6])
print(f"augmented block ||Q0[6:,6:]|| = {np.linalg.norm(Q0_hat[6:, 6:]):.2e}   cross ||Q0[:6,6:]|| = {np.linalg.norm(Q0_hat[:6, 6:]):.2e}")
print("diag(Q0_hat)[ex ey ez evx evy evz] =", np.diag(Q0_hat)[:6], "  (design 8 8 12 1.2 1.2 10)")
tr = json.load(open(a.truth)) if a.truth else None
Kkey = next((key for key in ("K31", "K21", "K19", "K9", "K6", "K") if tr and key in tr and np.array(tr[key][0]).shape == (3, n)), None)
print("\nTask-wise lambdas:")
for k in range(K_tasks):
    t = f"true=[{tr['lambda1'][k]:7.3f},{tr['lambda2'][k]:7.3f}],  " if tr else ""
    print(f"Task {k+1}: {t}hat=[{lambda_hat[0,k]:7.3f},{lambda_hat[1,k]:7.3f}]")
Kh = [evalK_paper(Q0_hat, lambda_hat[:, k], paper_data[k]["Phi_hat"]) for k in range(K_tasks)]
print(f"\nmean ||K_hat - K_bar||_F = {np.mean([np.linalg.norm(Kh[k] - paper_data[k]['K_bar']) for k in range(K_tasks)]):.4e}   (MATLAB K_err)")
if Kkey:
    Ks = [np.array(tr[Kkey][k]) for k in range(K_tasks)]
    print(f"mean ||K_hat - K_star||_F = {np.mean([np.linalg.norm(Kh[k] - Ks[k]) for k in range(K_tasks)]):.4e}   (MATLAB K_err_star)")

if Kkey:
    print("\nper-task K (physical columns ex ey ez evx evy evz | delay columns) : recovered K_hat vs expert K*")
    for k in range(K_tasks):
        print(f"--- Task {k+1} ---")
        print("K_hat =\n", Kh[k]); print("K*    =\n", Ks[k])
        err = [100 * np.linalg.norm(Kh[k][r] - Ks[k][r]) / np.linalg.norm(Ks[k][r]) for r in range(3)]
        print(f"row error: roll {err[0]:.1f}%  pitch {err[1]:.1f}%  thrust {err[2]:.1f}%   whole K {100*np.linalg.norm(Kh[k]-Ks[k])/np.linalg.norm(Ks[k]):.1f}%")
    print("\nQ0 physical block, design vs recovered:")
    print("design =\n", np.diag([8, 8, 12, 1.2, 1.2, 10.])); print("recovered =\n", Q0_hat[:6, :6])
