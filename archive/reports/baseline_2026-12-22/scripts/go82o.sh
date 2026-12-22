export PATH="/e/stonefish_win/build:/c/msys64/ucrt64/bin:$PATH"
cd $SCRATCH/$1; timeout 900 $PROJECT/windows_native/mola_pipeline_win/build/mola_pipeline_win.exe $PROJECT/auv_underwater_pipeline_inspection/simulation/mbari_vehicles_sim/stonefish_ws/src/MOLA_AUV/mola_auv_sim $2 high --waypoints $PROJECT/auv_underwater_pipeline_inspection/config/pipeline_waypoints.csv --report-dir $SCRATCH/$1/rep --save-log $SCRATCH/$1/log.csv --window 640x360 --auto --nav gt --jerlov 0.34 --exit-after 700 > run.log 2>&1
echo exit $?; tail -4 run.log
