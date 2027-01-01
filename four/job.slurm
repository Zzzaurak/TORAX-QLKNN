#!/usr/bin/env bash
#SBATCH --cpus-per-task=2
#SBATCH --mem=28G
#SBATCH --time=07:45:00
#SBATCH --nice=10000
#SBATCH --job-name=q4manual
#SBATCH --output=../logs/torax4-%j.log
# From the repo root, pass cpu, gpu or mpi followed by a command and its arguments.
set -euo pipefail
umask 077
. ../activate.sh
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
case "$1" in
  gpu) export JAX_PLATFORMS=cuda,cpu ;;
  cpu) export JAX_PLATFORMS=cpu ;;
  mpi) . "${TQ_MPI_PREFIX:-$TQ_ROOT/runs/four/env}/mpi.sh" ;;
  *) echo "Expected cpu, gpu or mpi" >&2; exit 2 ;;
esac
shift
echo "SOURCE $(git rev-parse HEAD) $(date -u)"
"$@"
echo "EXIT OK $(date -u)"
