# Crazyflie cost-constrained LQR inverse RL in Gazebo (data-only, full delay model)

Model-free inverse reinforcement learning for cost-constrained LQR (Zou & Xie, CDC; MATLAB Part B `Hlambda1steparmijo.m`, ported line by line in `inverse/matlab_inverse.py`) on a Crazyflie 2.1 simulated in Gazebo. An expert flies a constrained LQR gain; the inverse recovers the base cost Q0 and the multipliers lambda for each task **from flight data only** (every row of Phi_hat from data, no physics model).

## Setting
- Crazyflie `cf_leader`, m = 0.0282 kg, outer loop 100 Hz, ROS 2 Humble + Gazebo (gz sim). Environment: Docker image (see below).
- State z (21): `[ex, ey, ez, evx, evy, evz, theta, q, thc1..3, phi, p, phc1..3, evz1, dT1, dT2, q1, p1]`, input u = `[roll_c, pitch_c, dT]` (applied). theta = -pitch (rad, model coordinates), commands are the applied ones.
- Cost: Q0 = diag(8, 8, 12, 1.2, 1.2, 10) on the 6 physical states (0 on the memory states), R0 = diag(10, 10, 30).
- Constraints: C1 = dT^2 (R1 = e3 e3'), C2 = evz^2 (Q2 = e_evz e_evz'); same levels c1, c2 for all tasks.
- 4 tasks, lambda (l1, l2) = (0,0), (3,15), (30,3), (15,10). Reference hops every 1.5 s (x/y 0.029 m, z / vz per task), white exploration noise on all three inputs.

## Pipeline
| Step | Script | Output |
|---|---|---|
| 1. Identify the 21-state model from the data4q flights (forward side only) and design 4 experts | `forward/gen_lat21u.py` | `gains/gains21a` |
| 2. Re-solve each task's expert on that task's own one-step model (built like the inverse's Phi_hat) | `forward/redesign_pertask21.py` | `gains/gains21b`, `gains/gains21c` |
| 3. Fly each expert 240 s in Gazebo | `flight/gazebo_irl_hover21_gauss.py --k19-file` | `data/data21x/*.csv` |
| 4. Data-only inverse | `inverse/matlab_inverse.py --state lag21 --q0-phys --kkt` | `results/*.log` |

Earlier, 9-state (thrust-lag only) design: `forward/gen_vert9.py`, `forward/redesign_pertask.py`, gains `gains/gains4q`, data `data/data4q` (see `docs/README_cdc_final_12x12.md`).

## Commands (inside the container, from this folder)
~~~
# design
python3 forward/gen_lat21u.py --id-prefix data/data4q/v94q_task --gains-dir gains/gains21a --out 21a --targets 0:0,3:15,30:3,15:10 --r0t 30 --dwell 1.5 --rw-xy 0.029
python3 forward/redesign_pertask21.py gains/gains21a 21a data/data21a/v921a_task gains/gains21b 21b
python3 forward/redesign_pertask21.py gains/gains21b 21b data/data21b/v921b_task gains/gains21c 21c
# flight, task K (K = 1..4), seed S = 10+K (repeat flight: S = 20+K, file v921c_taskK_r2.csv)
#   rw-z / rw-vz: task1 0.0210/0.0210, task2 0.0499/0.0324, task3 0.0060/0.0436, task4 0.0382/0.0372
PYTHONPATH=flight python3 flight/gazebo_irl_hover21_gauss.py --namespace cf_leader --x 0.0 --y 0.0 --k19-file gains/gains21c/K21_21c_task1.csv --random-ref --no-steps --rw-mode gauss --rw-xy 0.029 --rw-z 0.0210 --rw-vz 0.0210 --rw-dwell 1.5 --rw-seed 11 --eta-white-only --eta-white 1.0 --eta-roll-deg 0.45 --eta-pitch-deg 0.45 --eta-delta-T-scale-n 0.015 --eta-seed 11 --train-seconds 240 --training-csv data/data21c/v921c_task1.csv
# inverse (final: two 240 s flights per task, joined with +)
D=data/data21c; python3 inverse/matlab_inverse.py --tasks $D/v921c_task1.csv+$D/v921c_task1_r2.csv,$D/v921c_task2.csv+$D/v921c_task2_r2.csv,$D/v921c_task3.csv+$D/v921c_task3_r2.csv,$D/v921c_task4.csv+$D/v921c_task4_r2.csv --r0 10,10,30 --state lag21 --q0-phys --kkt --truth gains/gains21c/truth_21c.json
~~~
The controller (`flight/lqr_position_controller.py`, `flight/controller_lqr_position.py`) lives in the container at `usc_code/sala4_crazyflie/cflib_python/controller/`; the Gazebo model in `gazebo/cf_leader`.

## Final result (data-only, 21c, two 240 s flights per task)
| | ex | ey | ez | evx | evy | evz |
|---|---|---|---|---|---|---|
| True Q0 | 8 | 8 | 12 | 1.2 | 1.2 | 10 |
| Recovered | 7.33 | 7.39 | 10.75 | 0.91 | 0.93 | 9.57 |

| Task | lambda true | lambda recovered | K error (roll / pitch / thrust / whole) |
|---|---|---|---|
| 1 | (0, 0) | (0, 0) | 2.7 / 6.3 / 4.5 / 4.7 % |
| 2 | (3, 15) | (1.89, 12.13) | 12.6 / 4.8 / 1.8 / 5.9 % |
| 3 | (30, 3) | (24.52, 0) | 4.8 / 8.7 / 3.8 / 5.5 % |
| 4 | (15, 10) | (5.27, 5.56) | 11.3 / 9.0 / 2.1 / 6.8 % |

Full 6x6 Q0 and all per-task gains: `results/inverse_21c_x2.log`.

## Docker image
`docker pull ghcr.io/aaailurus/cdc_lqr-gazebo:2026-12-02` (the full simulation container, committed 2 Dec 2026). Run it the same way as the original `bitcraze_ros2_gazebo` container; this repo's files are inside it under `/root/crazyflie-irl-gazebo`.

## Batch flights (December 2026): more flights per task
This replaces the two-flight result above. Recovered lambda was low. A numerical simulation with a known plant showed this is a finite-data bias of the inverse that shrinks with more data (about 10 flights per task gets lambda within ~10%). So each task is flown again with new seeds. The inverse is unchanged: data only, `--state lag21 --q0-phys --kkt --max-iter 60000`.

| Script | What it does |
|---|---|
| `batch/fly21.sh TASK ROUND` | One 240 s flight, seed = 10*ROUND + TASK (for both the reference random walk and eta). Same settings as the command above. Refuses to overwrite a file. Then runs `why_r3.py` and the QC line for that flight. |
| `batch/why_r3.py` | Per-flight check: motor saturation, max roll/pitch, max abs(ez), one-step theta / vz error in 20 s windows. |
| `batch/qc_select.py` | QC rule, fixed before looking at lambda. Each flight's own one-step model is fit from its data. The flight is rejected if any of the vx, vz, theta, q residual RMS is more than 2.5x the median of the 17 reference flights (tasks 1-3 rounds 1-4, task 4 rounds 1-5). The last line printed is the `--tasks` string of the passing flights. |
| `batch/inv21.sh` | Runs QC, then the inverse on all passing flights. Log: `results/inverse_21c_qc_nN.log`. |

- Every flight is kept in `data/data21c`. Rejected ones are marked FAIL in `results/qc_21c.txt`: task4_r3, task4_r5, task3_r6. Each had a temporary simulation slowdown, where the theta one-step error jumps 5-8x for 20-60 s while the timestamps stay normal.
- The scripts use the container paths (IRL root `/root/usc_lqr_gazebo_test/IRL`). The files here are the same files.
- `inverse/matlab_inverse.py` and `flight/lqr_position_controller.py` also contain an optional `--state lag31` path. It is not used in any result here, and the lag21 path is unchanged.

Result after round 5 (good flights per task 5 / 5 / 5 / 4, log `results/inverse_21c_qc_n21.log`):

| | ex | ey | ez | evx | evy | evz |
|---|---|---|---|---|---|---|
| True Q0 | 8 | 8 | 12 | 1.2 | 1.2 | 10 |
| Recovered | 7.437 | 7.379 | 10.589 | 0.955 | 0.933 | 9.704 |

| Task | lambda true | lambda recovered | K error (roll / pitch / thrust / whole) |
|---|---|---|---|
| 1 | (0, 0) | (0, 0) | 8.5 / 7.1 / 3.1 / 5.6 % |
| 2 | (3, 15) | (2.760, 13.114) | 6.4 / 7.7 / 2.4 / 4.6 % |
| 3 | (30, 3) | (17.694, 0) | 15.2 / 5.5 / 3.4 / 9.3 % |
| 4 | (15, 10) | (8.670, 7.290) | 12.3 / 5.0 / 1.1 / 6.2 % |

More rounds are in progress (target: about 10 good flights per task).
