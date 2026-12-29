#!/bin/bash
#SBATCH --job-name=torax-structure
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=../logs/structure-%j.log
set -euo pipefail
umask 077
. ../activate.sh
parent=${1:?Pass the locked 12-model experiment}
out=${2:?Pass a new sibling output directory}
shift 2
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
python -u -m multistep.architecture train "$parent" "$out" --backend gpu "$@"
python -u -m multistep.architecture test "$parent" "$out" --backend gpu
python -u -m multistep.architecture summary "$parent" "$out"
