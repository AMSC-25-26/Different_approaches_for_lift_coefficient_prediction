#!/bin/bash
#SBATCH -A EUHPC_D35_025
#SBATCH -p dcgp_usr_prod
#SBATCH --time=24:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=112
#SBATCH --job-name=sa_nasa_slowramp
#SBATCH -o output/run_sa_re6e6_%j/solver.log
#SBATCH -e output/run_sa_re6e6_%j/solver.log

set -euo pipefail

WORK_DIR="$HOME/Ice_acceleration_model_on_airplane_wing"
SIF="${WORK_DIR}/containers/mk-dealiimaster_latest.sif"
EXEC="/work/external/lifex-public/build_2d/examples/fluid_dynamics_airfoil/lifex_example_fluid_dynamics_airfoil"
CONFIG="/work/cases/naca0012/config_sa_re6e6_aoa4_nasa_slowramp.json"
RUN_DIR="${WORK_DIR}/output/run_sa_re6e6_${SLURM_JOB_ID}"

mkdir -p "${RUN_DIR}"
cp "${WORK_DIR}/cases/naca0012/config_sa_re6e6_aoa4_nasa_slowramp.json" "${RUN_DIR}/config_used.json"

singularity exec --cleanenv \
  --bind "${WORK_DIR}:/work" \
  --bind "${WORK_DIR}:/workspace" \
  "${SIF}" bash -c "
    source /u/sw/etc/profile
    module load gcc-glibc adol-c arborx arpack boost gsl hdf5 metis openblas p4est petsc scalapack tbb trilinos vtk
    export LD_LIBRARY_PATH=/work/external/lifex-public/build_2d/lib:\$LD_LIBRARY_PATH

    cd /work/output/run_sa_re6e6_${SLURM_JOB_ID}
    mpirun -n 112 ${EXEC} ${CONFIG}
  "
