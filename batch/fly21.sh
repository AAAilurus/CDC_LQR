#!/bin/bash
# fly21.sh TASK ROUND : one 240 s flight of the 21c expert for TASK (1-4), seed = 10*ROUND + TASK, file v921c_taskTASK_rROUND.csv
# then prints the 20 s window check and this flight's QC line.
K=$1; R=$2; S=$((10*R + K))
case $K in 1) RZ=0.0210; RV=0.0210;; 2) RZ=0.0499; RV=0.0324;; 3) RZ=0.0060; RV=0.0436;; 4) RZ=0.0382; RV=0.0372;; *) echo "task must be 1-4"; exit 1;; esac
cd /root/usc_lqr_gazebo_test/IRL
OUT=cdc_final/data/data21c/v921c_task${K}_r${R}.csv
[ -e "$OUT" ] && { echo "STOP: $OUT already exists, nothing flown"; exit 1; }
echo "== task $K  round $R  seed $S  -> $OUT  (keep the PC idle)"
PYTHONPATH=/root/usc_lqr_gazebo_test/IRL:$PYTHONPATH timeout -s INT 330 python3 cdc_final/flight/gazebo_irl_hover21_gauss.py --namespace cf_leader --x 0.0 --y 0.0 --k19-file cdc_final/gains/gains21c/K21_21c_task${K}.csv --random-ref --no-steps --rw-mode gauss --rw-xy 0.029 --rw-z $RZ --rw-vz $RV --rw-dwell 1.5 --rw-seed $S --eta-white-only --eta-white 1.0 --eta-roll-deg 0.45 --eta-pitch-deg 0.45 --eta-delta-T-scale-n 0.015 --eta-seed $S --train-seconds 240 --training-csv $OUT 2>&1 | grep -v "^\[" | tail -3
[ -e "$OUT" ] || { echo "FLIGHT WROTE NO FILE"; exit 1; }
python3 /root/why_r3.py $OUT
python3 /root/qc_select.py | grep -E "task${K}_r${R} "
