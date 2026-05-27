#!/bin/bash
#SBATCH -A EUHPC_D35_025
#SBATCH -p dcgp_usr_prod
#SBATCH --time=00:24:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=112
#SBATCH --job-name=lifex_build
#SBATCH -o build_%j.log
#SBATCH -e build_%j.log

set -euo pipefail

WORK_DIR="$HOME/Ice_acceleration_model_on_airplane_wing"
SIF="${WORK_DIR}/containers/mk-dealiimaster_latest.sif"
SRC_SUBDIR="external/lifex-public"
BUILD_SUBDIR="external/lifex-public/build_2d"

rm -rf "${WORK_DIR}/${BUILD_SUBDIR}"

singularity exec --cleanenv \
  --bind "${WORK_DIR}:/work" \
  --bind /dev/shm:/dev/shm \
  "${SIF}" bash -c "
    source /u/sw/etc/profile
    # Loading dealii auto-loads all its dependencies (trilinos, p4est, boost, …).
    # vtk is an optional dealii dep not pulled transitively, so load explicitly.
    # After load, \$mkDealiiPrefix holds the deal.II installation prefix.
    module load gcc-glibc dealii vtk

    mkdir -p /work/${BUILD_SUBDIR}
    cmake -B /work/${BUILD_SUBDIR} -S /work/${SRC_SUBDIR} \
      -DCMAKE_BUILD_TYPE=Release \
      -DLIFEX_DIM=2 \
      -DDEAL_II_DIR=\${mkDealiiPrefix} \
      -DLin_ALG=Trilinos

    cmake --build /work/${BUILD_SUBDIR} \
      --target example_fluid_dynamics_airfoil \
                example_fluid_dynamics_external_flow \
      -j 112
  "
