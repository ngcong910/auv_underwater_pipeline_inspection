# Run jobs one at a time; wait for free VRAM first; retry a job stopped by the guard (max 4 tries, 3 h overall)
START=$(date +%s); used(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r'; }
while IFS='|' read -r n rest <&3; do
  for try in 1 2 3 4; do
    ok=0; while [ $ok -lt 6 ]; do
      [ $(($(date +%s)-START)) -gt 10800 ] && { echo "TIMEOUT waiting for GPU before $n"; exit 0; }
      if [ "$(used)" -lt 8000 ]; then ok=$((ok+1)); else ok=0; fi; sleep 5; done
    rm -rf "$SCRATCH/$n"
    echo "0|bash $SCRATCH/final.sh $n $rest" | bash $SCRATCH/guarded2.sh q_$n > $SCRATCH/q_$n.out 2>&1
    [ -f "$SCRATCH/$n/rep/inspection_report.json" ] && { echo "$n done (try $try)"; break; }; echo "$n interrupted (try $try)"
  done
done 3< $SCRATCH/jobs.txt
