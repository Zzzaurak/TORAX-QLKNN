#!/bin/bash
#SBATCH --job-name=torax-multi
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=../logs/multistep-%j.log
set -euo pipefail
umask 077
# Submit from the checkout, with a dedicated environment in the parent directory.
. ../activate.sh
out=${1:?Pass a fresh experiment directory outside this checkout}
shift
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
python -u -m multistep train "$out" --backend gpu "$@"
python -u -m multistep test "$out" --backend gpu "$@"
python -u -m multistep audit "$out" "$@"
