#!/usr/bin/env bash
set -euo pipefail

# Submitter per sweep dataset con limite massimo di job attivi per account.
# Esempio:
# MAX_ACTIVE_JOBS=4 RE_VALUES_CSV="1000,2000,5000,10000,20000" \
# ALPHA_VALUES_CSV="-2,0,2,4,6" ./submit_dataset_campaign.sh

PBS_SCRIPT="${PBS_SCRIPT:-job_run.pbs}"
MAX_ACTIVE_JOBS="${MAX_ACTIVE_JOBS:-4}"
WAIT_SECONDS="${WAIT_SECONDS:-20}"

# Griglia default (5 Reynolds, alpha range medio)
RE_VALUES_CSV="${RE_VALUES_CSV:-1000,2000,5000,10000,20000}"
ALPHA_VALUES_CSV="${ALPHA_VALUES_CSV:--2,0,2,4,6}"

# Parametri numerici default (override via env)
TIME_DT="${TIME_DT:-5e-4}"
TIME_END="${TIME_END:-0.2}"
TIME_RAMP="${TIME_RAMP:-0.02}"
OUTPUT_FREQ="${OUTPUT_FREQ:-10}"
FORCE_CSV="${FORCE_CSV:-aero_coefficients.csv}"
NEWTON_MAX_ITER="${NEWTON_MAX_ITER:-30}"
NEWTON_TOL="${NEWTON_TOL:-1e-4}"
NEWTON_ABS_TOL="${NEWTON_ABS_TOL:-5.0}"
FD_EPS="${FD_EPS:-1e-5}"
FD_SCHEME="${FD_SCHEME:-forward}"
NEWTON_MAX_BACKTRACK="${NEWTON_MAX_BACKTRACK:-14}"
WALL_BOUNDARY_ID="${WALL_BOUNDARY_ID:-1}"
FARFIELD_BOUNDARY_ID="${FARFIELD_BOUNDARY_ID:-2}"
DEBUG_PROBES="${DEBUG_PROBES:-0}"
ANALYTIC_VISCOUS_FALLBACK_FD="${ANALYTIC_VISCOUS_FALLBACK_FD:-1}"
REMAINDER_FD_SCHEME="${REMAINDER_FD_SCHEME:-forward}"
SEGREGATED_SOLVER="${SEGREGATED_SOLVER:-0}"

# Output root per tutti i casi
OUTPUT_ROOT="${OUTPUT_ROOT:-dataset}"

if [[ ! -f "${PBS_SCRIPT}" ]]; then
  echo "[submit] ERRORE: PBS script non trovato: ${PBS_SCRIPT}" >&2
  exit 1
fi

csv_to_array() {
  local csv="$1"
  local -n out_ref="$2"
  IFS=',' read -r -a out_ref <<< "${csv}"
}

count_user_jobs() {
  if command -v qselect >/dev/null 2>&1; then
    qselect -u "${USER}" 2>/dev/null | awk 'NF>0{c++} END{print c+0}'
    return
  fi

  if command -v qstat >/dev/null 2>&1; then
    qstat -u "${USER}" 2>/dev/null | awk 'NR>5 && NF>0{c++} END{print c+0}'
    return
  fi

  echo "[submit] ERRORE: né qselect né qstat disponibili nel PATH." >&2
  exit 1
}

wait_for_slot() {
  while true; do
    local active
    active="$(count_user_jobs)"
    if [[ "${active}" -lt "${MAX_ACTIVE_JOBS}" ]]; then
      break
    fi
    echo "[submit] Job attivi=${active} (limite=${MAX_ACTIVE_JOBS}). Attendo ${WAIT_SECONDS}s..."
    sleep "${WAIT_SECONDS}"
  done
}

make_alpha_tag() {
  local a="$1"
  a="${a//-/_m_}"
  a="${a//./p}"
  echo "${a}"
}

if ! command -v qsub >/dev/null 2>&1; then
  echo "[submit] ERRORE: qsub non trovato. Esegui questo script sul login node del cluster." >&2
  exit 1
fi

csv_to_array "${RE_VALUES_CSV}" RE_VALUES
csv_to_array "${ALPHA_VALUES_CSV}" ALPHA_VALUES

echo "[submit] Configurazione campagna:"
echo "         PBS_SCRIPT=${PBS_SCRIPT}"
echo "         MAX_ACTIVE_JOBS=${MAX_ACTIVE_JOBS}"
echo "         RE_VALUES=${RE_VALUES_CSV}"
echo "         ALPHA_VALUES=${ALPHA_VALUES_CSV}"
echo "         OUTPUT_ROOT=${OUTPUT_ROOT}"

total=0
submitted=0
for re in "${RE_VALUES[@]}"; do
  for alpha in "${ALPHA_VALUES[@]}"; do
    total=$((total + 1))
    wait_for_slot

    alpha_tag="$(make_alpha_tag "${alpha}")"
    re_tag="${re//./p}"
    case_tag="re_${re_tag}_a_${alpha_tag}"
    output_subdir="${OUTPUT_ROOT}/${case_tag}"

    vars="CASE_TAG=${case_tag},ALPHA=${alpha},REYNOLDS_TARGET=${re},TIME_DT=${TIME_DT},TIME_END=${TIME_END},TIME_RAMP=${TIME_RAMP},OUTPUT_SUBDIR=${output_subdir},OUTPUT_FREQ=${OUTPUT_FREQ},FORCE_CSV=${FORCE_CSV},NEWTON_MAX_ITER=${NEWTON_MAX_ITER},NEWTON_TOL=${NEWTON_TOL},NEWTON_ABS_TOL=${NEWTON_ABS_TOL},FD_EPS=${FD_EPS},FD_SCHEME=${FD_SCHEME},NEWTON_MAX_BACKTRACK=${NEWTON_MAX_BACKTRACK},WALL_BOUNDARY_ID=${WALL_BOUNDARY_ID},FARFIELD_BOUNDARY_ID=${FARFIELD_BOUNDARY_ID},DEBUG_PROBES=${DEBUG_PROBES},ANALYTIC_VISCOUS_FALLBACK_FD=${ANALYTIC_VISCOUS_FALLBACK_FD},REMAINDER_FD_SCHEME=${REMAINDER_FD_SCHEME},SEGREGATED_SOLVER=${SEGREGATED_SOLVER}"

    job_id="$(qsub -v "${vars}" "${PBS_SCRIPT}")"
    submitted=$((submitted + 1))
    echo "[submit] ${submitted}/${total} inviato: job_id=${job_id} case=${case_tag}"
  done
done

echo "[submit] Submit completato. Casi inviati: ${submitted}"