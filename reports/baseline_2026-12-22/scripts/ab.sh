export PATH="/e/stonefish_win/build:/c/msys64/ucrt64/bin:$PATH"
# name scene nopost navmode
mkdir -p $SCRATCH/$1; cd $SCRATCH/$1; [ $3 = 1 ] && export MOLA_NO_POST=1
timeout 260 $SCRATCH/probe_build/mola_pipeline_win.exe $PROJECT/auv_underwater_pipeline_inspection/simulation/mbari_vehicles_sim/stonefish_ws/src/MOLA_AUV/mola_auv_sim $PROJECT/auv_underwater_pipeline_inspection/simulation/mbari_vehicles_sim/stonefish_ws/src/MOLA_AUV/mola_auv_sim/scenarios/$2 high --waypoints $PROJECT/auv_underwater_pipeline_inspection/config/pipeline_waypoints.csv --report-dir $SCRATCH/$1/rep --save-log $SCRATCH/$1/log.csv --window 640x360 --auto --nav $4 --jerlov 0.34 --snap-dir $SCRATCH/$1/snap --snap-prefix s --snap-at 17,50 --exit-after 130 > run.log 2>&1; echo $1 exit $?; grep REPORT run.log
