#!/bin/bash
# inv21.sh : QC every 21c flight, then Jianan's inverse (unchanged) on the flights that pass, all tasks.
cd /root/usc_lqr_gazebo_test/IRL
python3 /root/qc_select.py > /tmp/qc21.txt; head -n -1 /tmp/qc21.txt; T=$(tail -1 /tmp/qc21.txt)
N=$(ls cdc_final/data/data21c/v921c_task*.csv | wc -l); LOG=cdc_final/data/data21c/inverse_21c_qc_n$N.log
python3 matlab_inverse.py --tasks $T --r0 10,10,30 --state lag21 --q0-phys --kkt --max-iter 60000 --truth cdc_final/gains/gains21c/truth_21c.json 2>&1 | tee $LOG | grep -E "converged|diag\(Q0|Task [0-9]: true|whole K"
echo "log: $LOG"
