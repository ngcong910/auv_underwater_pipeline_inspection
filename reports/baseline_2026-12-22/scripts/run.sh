S=$SCRATCH; K=$PROJECT/auv_underwater_pipeline_inspection/simulation/mbari_vehicles_sim/stonefish_ws/src/MOLA_AUV/mola_auv_sim
n=$1; rpy=$2; cmd=$3; stab=$4; T=$5; bash $S/mkscene.sh $S $K $n "$rpy"
mkdir -p $S/probe/$n; cd $S/probe/$n; MOLA_PROBE_CMD=$cmd MOLA_PROBE_STAB=$stab MOLA_PROBE_OUT=$S/probe/$n.csv timeout 90 $S/probe_build/mola_pipeline_win.exe $K $S/probe/scene_$n.scn minimal --no-fish --no-pip --window 640x360 --rt-factor 3 --report-dir $S/probe/$n/rep --exit-after $T > $S/probe/$n.log 2>&1; echo "$n exit=$? rows=$(wc -l < $S/probe/$n.csv)"
