#!/bin/bash
#SBATCH --job-name=tq711-sampling
#SBATCH --cpus-per-task=5
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --output=../logs/qlk711-%j.log
set -euo pipefail
umask 077
. ../activate.sh
export JAX_PLATFORMS=cpu
git rev-parse HEAD
root=${1:?pass experiment folder}
python -u -m qlk711.resolution "$root" "$root/resolution" --backend cpu
python -u -m qlk711.grid "$root" --backend cpu
