#!/bin/bash
{
cd /work/u10834099/Ice_acceleration_model_on_airplane_wing

JOB_ID=$(qsub job_run_cgrid_smokefix.pbs | awk '{print $1}')
echo "JOB_ID=$JOB_ID"
qstat -u "$USER" | grep lifex_smkfx

while true; do
  STATUS=$(qstat "$JOB_ID" 2>/dev/null | tail -1 | awk '{print $5}')
  if [ -z "$STATUS" ] || [ "$STATUS" = "C" ] || [ "$STATUS" = "F" ] || [ "$STATUS" = "E" ]; then
    echo "Job finished (status=$STATUS)"
    break
  fi
  date '+%F %T'
  echo "  Status: $STATUS"
  
  RUN_DIR=$(ls -1dt output/naca0012_cgrid_smokefix_* 2>/dev/null | head -1)
  if [ -n "$RUN_DIR" ] && [ -f "$RUN_DIR/force.csv" ]; then
    LAST_T=$(tail -1 "$RUN_DIR/force.csv" | cut -d, -f1)
    LAST_CD=$(tail -1 "$RUN_DIR/force.csv" | cut -d, -f6)
    LAST_FX=$(tail -1 "$RUN_DIR/force.csv" | cut -d, -f2)
    echo "  t=$LAST_T  Fx=$LAST_FX  Cd=$LAST_CD"
  fi
  
  if [ -n "$RUN_DIR" ] && [ -f "$RUN_DIR/solver.log" ]; then
    NSTEP=$(grep -c "Fluid dynamics timestep number" "$RUN_DIR/solver.log" 2>/dev/null)
    echo "  Steps: $NSTEP / 500"
    
    ERR_COUNT=$(grep -ciE "error|aborting|failed|exception" "$RUN_DIR/solver.log" 2>/dev/null)
    [ "$ERR_COUNT" -gt 0 ] && echo "  WARN: $ERR_COUNT error-like lines"
  fi
  
  sleep 30
done

echo
echo "=== Final tracejob ==="
tracejob "${JOB_ID%.*}" 2>&1 | tail -20

echo
echo "=== Post-run diagnostics ==="
RUN_DIR=$(ls -1dt output/naca0012_cgrid_smokefix_* | head -1)
echo "RUN_DIR=$RUN_DIR"

CSV="$RUN_DIR/force.csv"
SOLVER_LOG="$RUN_DIR/solver.log"

echo
echo '=== Step count ==='
grep -c "Fluid dynamics timestep number" "$SOLVER_LOG" || true
echo
echo '=== Errors ==='
grep -iE "error|aborting|failed|exception" "$SOLVER_LOG" | head -10 || true

echo
echo '=== force.csv state ==='
echo "Final time: $(tail -1 "$CSV" | cut -d, -f1)"
echo "N rows: $(wc -l < "$CSV")"

echo
echo '=== Cd/Fx at key times (CRITICAL: t=0.020-0.030 era zona crash precedente) ==='
for t in 0.005 0.010 0.020 0.030 0.050 0.100 0.200 0.300 0.400 0.500; do
  awk -F',' -v target=$t 'NR>1 && $1 > target-0.0006 && $1 < target+0.0006 {
    printf "t=%.4f  Fx=%+.5e  Cd=%+.5e  Cl=%+.5e\n", $1, $2, $6, $5
  }' "$CSV"
done

echo
echo '=== Velocita massima nel field (snapshot t=0.5) ==='
LAST_H5=$(ls -1 $RUN_DIR/fluid_dynamics_*.h5 | tail -1)
echo "Snapshot: $LAST_H5"
/tmp/h5diag_venv/bin/python -c "
import h5py, numpy as np
with h5py.File('$LAST_H5', 'r') as f:
    vel = f['velocity'][...]
speed = np.linalg.norm(vel[:, :2], axis=1)
print(f'|u|: min={speed.min():.4e}, max={speed.max():.4e}, mean={speed.mean():.4e}')
print(f'Atteso a t=0.5 (50% ramp): u_inlet={0.5*112:.1f} m/s, |u|_max ~75 m/s')
" || echo "Failed to read h5"

echo
echo '=== Convergenza Newton/GMRES ==='
echo 'Newton iterations per timestep (last 10):'
grep -A1 "Fluid dynamics timestep number" "$SOLVER_LOG" | tail -30 | head -20 || true

} > task5_out.txt 2>&1
