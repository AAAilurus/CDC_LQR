"""Flight QC for the 21c data and selection of the flights that pass.
Rule (fixed): a flight fails if any one-step prediction RMS of its own Phi_hat (vx, vz, theta, q) is more than 2.5x the
median of the REFERENCE set: the 17 flights that existed when the rule was set (tasks 1-3 rounds 1-4, task 4 rounds 1-5).
The thresholds therefore do not move as flights are added. Prints the QC table, then on the last line the --tasks argument built from passing flights only."""
import numpy as np, glob, re, sys
D = sys.argv[1] if len(sys.argv) > 1 else 'cdc_final/data/data21c'
rows = {'vx': 3, 'vz': 5, 'theta': 6, 'q': 7}; out = {}
for f in glob.glob(f'{D}/v921c_task*.csv'):
    d = np.genfromtxt(f, delimiter=',', names=True)
    E = np.vstack([d[c]-d[c+'_ref'] for c in ('x','y','z','vx','vy','vz')]); T = E.shape[1]; ph, th, dT = d['phi_des'], d['theta_des'], d['delta_T']
    Z = np.zeros((21, T)); Z[:6] = E; Z[6] = d['theta_actual']; Z[7] = d['q_actual']; Z[8,1:] = th[:-1]; Z[9,2:] = th[:-2]; Z[10,3:] = th[:-3]
    Z[11] = d['phi_actual']; Z[12] = d['p_actual']; Z[13,1:] = ph[:-1]; Z[14,2:] = ph[:-2]; Z[15,3:] = ph[:-3]
    Z[16,1:] = E[5,:-1]; Z[17,1:] = dT[:-1]; Z[18,2:] = dT[:-2]; Z[19,1:] = d['q_actual'][:-1]; Z[20,1:] = d['p_actual'][:-1]
    same = np.ones(T-1, bool)
    for c in ('x_ref','y_ref','vx_ref','vy_ref','vz_ref'): same &= np.abs(np.diff(d[c])) < 1e-9
    j = np.arange(4, T-1); ok = np.ones(len(j), bool)
    for m in range(4): ok &= same[j-m]
    j = j[ok]; Z0 = np.vstack([Z[:, j], np.vstack([ph, th, dT])[:, j]]); Z1 = Z[:, j+1]
    r = Z1 - (Z1 @ Z0.T @ np.linalg.inv(Z0 @ Z0.T)) @ Z0
    out[f] = {k: np.sqrt((r[i]**2).mean()) for k, i in rows.items()}
def key(f):
    m = re.search(r'task(\d)(?:_r(\d+))?\.csv$', f); return int(m.group(1)), int(m.group(2) or 1)
def is_ref(f):
    t, r = key(f); return r <= (5 if t == 4 else 4)
ref = [v for f, v in out.items() if is_ref(f)]
med = {k: np.median([v[k] for v in ref]) for k in rows}
good = {1: [], 2: [], 3: [], 4: []}
print(f'QC: reject if any one-step RMS > 2.5 x the reference median (fixed: {len(ref)} reference flights).  ratio: vx vz theta q')
for f in sorted(out, key=key):
    ratio = [out[f][k] / med[k] for k in rows]; ok = max(ratio) <= 2.5
    print(f'  {re.sub(r".*v921c_", "", f)[:-4]:11s} ' + ' '.join(f'{x:4.1f}' for x in ratio) + ('   pass' if ok else '   FAIL'))
    if ok: good[key(f)[0]].append(f)
print('good flights per task:', {k: len(v) for k, v in good.items()})
print(','.join('+'.join(v) for k, v in sorted(good.items())))
