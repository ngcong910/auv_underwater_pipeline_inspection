# Stop only simulator runs started from this scratch folder when total GPU memory stays above the limit
# for 3 samples (about 6 s), or at once above the hard limit. Other programs are never touched.
param([string]$Flag, [int]$LimitMiB = 10000, [int]$HardMiB = 11500, [string]$Log)
$peak = 0; $over = 0
while (-not (Test-Path $Flag)) {
  $m = [int](& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  if ($m -gt $peak) { $peak = $m; Add-Content $Log "peak $peak MiB" }
  if ($m -gt $LimitMiB) { $over++ } else { $over = 0 }
  if ($over -ge 3 -or $m -gt $HardMiB) {
    Add-Content $Log "LIMIT hit at $m MiB"
    Get-CimInstance Win32_Process -Filter "Name='mola_pipeline_win.exe'" | Where-Object { $_.CommandLine -like '*SCRATCH_ID*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
  }
  Start-Sleep 2
}
