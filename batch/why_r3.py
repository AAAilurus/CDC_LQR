import numpy as np
import sys
for f in sys.argv[1:]:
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
    ct = d['control_thrust']; sat = (ct <= 20001) | (ct >= 65534)
    print(f'\n{f}\n  motor saturation steps: {int(sat.sum())}   max |roll|, |pitch| deg: {np.degrees(abs(d["phi_actual"]).max()):.2f} {np.degrees(abs(d["theta_actual"]).max()):.2f}   max |ez| mm: {1e3*abs(E[2]).max():.0f}')
    print('  one-step error of theta, per 20 s window (x1e-5):')
    t = d['time'][j] - d['time'][0]
    for w in range(12):
        m = (t >= 20*w) & (t < 20*(w+1))
        print(f'    {20*w:3d}-{20*(w+1):3d} s: {1e5*np.sqrt((r[6, m]**2).mean()):6.1f}   vz {1e4*np.sqrt((r[5, m]**2).mean()):5.1f}e-4   samples {int(m.sum())}')
