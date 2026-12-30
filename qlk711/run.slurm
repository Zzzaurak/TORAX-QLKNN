#!/bin/bash
#SBATCH --job-name=tq711
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=../logs/qlk711-%j.log
set -euo pipefail
umask 077
. ../activate.sh
stage=${1:?choose warm, fit, study, startup, evaluate, resolution, grid, longfit, resolved, control10, followup, anneal, refine or horizon}
shift
case "$stage" in
  warm|fit|evaluate|resolution|grid|study|startup|longfit|resolved|control10|followup|anneal|refine|horizon) ;;
  *) echo "unknown stage"; exit 2 ;;
esac
git rev-parse HEAD
nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv
python -u -m "qlk711.$stage" "$@"
