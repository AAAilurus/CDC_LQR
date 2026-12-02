# CDC final - model-free inverse cost-constrained LQR, Crazyflie in Gazebo (12x12, 4 tasks)

## Setting
- State z (9): [ex, ey, ez, evx, evy, evz, evz(k-1), dT(k-1), dT(k-2)]   input u = [roll_c, pitch_c, dT]   -> [z; u] is 12x12
- Q0 = diag(8, 8, 12, 1.2, 1.2, 10 | 0, 0, 0)  (augmented/delay block fixed 0),  R0 = diag(10, 10, 30)
- C1 = dT^2 (R1 = e3 e3'),  C2 = evz^2 (Q2 = e_evz e_evz');  Q_lam = Q0 + l2 Q2,  R_lam = R0 + l1 R1
- 4 tasks, lambda (l1, l2) = (0,0), (3,15), (30,3), (15,10);  240 s per task;  eta roll/pitch 0.3 deg, dT 0.01 (flags 0.45 / 0.015)
- velocity hops: dwell 1.5 s, rw_xy 0.029, rw_z / rw_vz per task from truth json

## Pipeline (folders)
1. forward/gen_vert9.py        : identify vertical rows (unstructured LS, saturated motor steps excluded), lateral = hover physics,
                                 design 4 experts (DARE + dual for lambda, fixed c1 c2, Sigma0 per task)  -> gains/gains4n
2. forward/redesign_pertask.py : each task's expert re-solved on that task's own one-step vertical model (from its last flight)
                                 gains4n + data4c -> gains4p ;  gains4p + data4p -> gains4q (FINAL experts) ; gains4q + data4q -> gains4r (convergence check)
3. flight/gazebo_irl_hover21_gauss.py + lqr_position_controller.py : flies K_aug (3x15) and logs CSV (data/...)
4. inverse/matlab_inverse.py   : MATLAB Part B (Hlambda1steparmijo) port. K_bar = -(U0/X0), Phi_hat from data, alternating PGD + Armijo.
                                 --q0-phys (augmented block 0), --kkt (slack tasks lambda=0), --lat-model (lateral rows ex,ey,evx,evy of
                                 [A B] from the expert's hover model; vertical rows from data), --q0-diag (diagonal only), --max-iter/--tol
   inverse/inverse_vert.py     : same algorithm on the vertical channel only (5 states, u = dT)
5. plot/plot_xu.py             : x (errors) and u (applied + nominal) per task -> plots/
6. numerical/sim_vert9.py      : no-Gazebo check on the design model

## Commands (FINAL = data4q)
Design:      python3 forward/gen_vert9.py --id <data4c csvs> --gains-dir gains4n --out 4sV9n --r0t 30 --targets 0:0,3:15,30:3,15:10
             python3 forward/redesign_pertask.py gains4n 4sV9n data4c/v94c_task gains4p 4sV9p
             python3 forward/redesign_pertask.py gains4p 4sV9p data4p/v94p_task gains4q 4sV9q
Flight (K=1..4, S=10+K): see flight block in results; --k-aug-file gains4q/Kaug_4sV9q_task$K.csv --train-seconds 240
             --eta-roll-deg 0.45 --eta-pitch-deg 0.45 --eta-delta-T-scale-n 0.015 --rw-dwell 1.5 --rw-xy 0.029
Inverse (FINAL, full 6x6):
  python3 inverse/matlab_inverse.py --tasks data/data4q/v94q_task1.csv,data/data4q/v94q_task2.csv,data/data4q/v94q_task3.csv,data/data4q/v94q_task4.csv \
          --state e9 --r0 10,10,30 --q0-phys --kkt --lat-model --truth gains/gains4q/truth_4sV9q.json
Plots:       python3 plot/plot_xu.py data/data4q/v94q_task1.csv plots/task1 "Task 1"

## Final result (Gazebo, data4q, full 6x6, --q0-phys --kkt --lat-model)
diag Q0 [ex ey ez evx evy evz] = 8.00 7.98 10.38 1.20 1.21 8.00   (design 8 8 12 1.2 1.2 10)
lambda: T1 (0,0)/(0,0)  T2 (0,14.9)/(3,15)  T3 (20.1,2.2)/(30,3)  T4 (16.5,10.1)/(15,10)
K_hat vs K*: 1.7 - 4.4 % per task (roll, pitch, thrust rows)
Notes: lateral rows of Phi_hat from the hover model (12x12 data cannot show the attitude lag); lateral-vertical off-diagonals of Q0 are not
identifiable (drift with iterations, K unchanged); task 2 lambda1 = 3 is below resolution (comes out at the bound 0, not fixed by KKT).
