#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

MAX_ACTIVE_JOBS=${MAX_ACTIVE_JOBS:-4}
SLEEP_SECONDS=${SLEEP_SECONDS:-60}

angles=(-14 -12 -10 -8 -6 -4 -2 0 4 6 8 10 12 14)

active_jobs() {
  qstat -u "$USER" 2>/dev/null | awk 'NR>2 && $5 ~ /R|Q/ {n++} END {print n+0}'
}

echo "Generating ISA AoA configs..."
./generate_isa_configs.sh

for aoa in "${angles[@]}"; do
  if [ "$aoa" -lt 0 ]; then
    label="m${aoa#-}"
    run_label="AoA${aoa}"
  elif [ "$aoa" -gt 0 ]; then
    label="p${aoa}"
    run_label="AoA+${aoa}"
  else
    label="0"
    run_label="AoA0"
  fi

  config="cases/naca0012/config_isa_aoa_${label}.json"

  while true; do
    n_active=$(active_jobs)
    if [ "$n_active" -lt "$MAX_ACTIVE_JOBS" ]; then
      break
    fi
    echo "[$(date '+%F %T')] Active jobs=$n_active >= $MAX_ACTIVE_JOBS, waiting ${SLEEP_SECONDS}s..."
    sleep "$SLEEP_SECONDS"
  done

  job_id=$(qsub -v CONFIG="$config",RUN_LABEL="$run_label" job_run_isa_aoa_sweep.pbs | awk '{print $1}')
  echo "Submitted AoA=$aoa (label=$label) as JOB_ID=$job_id"
done

echo "Campaign submission complete."