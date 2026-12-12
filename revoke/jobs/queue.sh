#!/bin/bash
# Usage: queue.sh <gpu_id> <jobs_file>
# Each non-comment line of jobs_file is a list of run.py arguments; it must contain --out <path>.
# A job whose --out file already holds the expected number of items is skipped (run.py also resumes).
set -uo pipefail
# ENV_SCRIPT must define $ENV (a Python environment with the packages in requirements.txt).
source "${ENV_SCRIPT:-/scratch/qvz5191/latentmas_repro/repro/scripts/env_cbsjm01.sh}"
GPU="$1"
JOBS="$(realpath "$2")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$(realpath "$0")")/.."
mkdir -p logs results
while read -r line; do
  [ -z "${line// }" ] && continue
  case "$line" in \#*) continue ;; esac
  out=$(echo "$line" | sed -E 's/.*--out ([^ ]+).*/\1/')
  log="logs/$(basename "$out" | sed -E 's/\.(jsonl|pt)$//').log"
  echo "[$(date '+%F %T')] gpu=$GPU start $out"
  for try in 1 2; do
    CUDA_VISIBLE_DEVICES="$GPU" "$ENV/bin/python" -u run.py $line >> "$log" 2>&1 && break
    echo "[$(date '+%F %T')] gpu=$GPU retry $try $out"; tail -5 "$log"; sleep 10
  done
  echo "[$(date '+%F %T')] gpu=$GPU end $out"
done < "$JOBS"
echo "[$(date '+%F %T')] gpu=$GPU queue finished"
