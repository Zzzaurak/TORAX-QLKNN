#!/bin/bash
#SBATCH --job-name=tq711-data
#SBATCH --cpus-per-task=5
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --output=../logs/prepare711-%j.log
set -euo pipefail
umask 077
. ../activate.sh
export JAX_PLATFORMS=cpu
git rev-parse HEAD
if [[ "${1:-}" == "--origins" ]]; then
  shift
  python -u -m qlk711.controls "$@"
elif [[ "${1:-}" == "--features10" ]]; then
  shift
  python -u -m qlk711.features10 "$@"
elif [[ "${1:-}" == "--control10" ]]; then
  shift
  python -u -m qlk711.control10 "$@" --backend cpu
elif [[ "${1:-}" == "--coarse" ]]; then
  shift
  python -u -m qlk711.coarse "$@"
else
  python -u -m qlk711.dataset "$@"
fi
