# usage: guarded.sh tag ; reads job lines from stdin: delay|args for final.sh
F=$SCRATCH/$1.done; rm -f $F; powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(cygpath -w $SCRATCH/guard.ps1)" -Flag "$F" -Log "$SCRATCH/$1.vram" & G=$!
P=""; while IFS='|' read -r d a; do ( sleep $d; bash $SCRATCH/final.sh $a ) & P="$P $!"; done
wait $P; touch $F; wait $G; cat $SCRATCH/$1.vram
