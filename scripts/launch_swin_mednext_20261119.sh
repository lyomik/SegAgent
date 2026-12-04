#!/usr/bin/env bash
# Train the current Swin-UNETR recipe, then MedNeXt.
set -u
cd /home/user/SegAgent
QUEUE="experiments/stage1/training_queue/20261119-swin-mednext-v1"
mkdir -p "$QUEUE/logs"
exec >>"$QUEUE/logs/orchestrator.log" 2>&1

echo "===== queue start $(date --iso-8601=seconds) pid $$ ====="
exec 9>"$QUEUE/queue.lock"
if ! flock -n 9; then
  echo "queue already running"
  exit 0
fi

export HOME=/home/user
export USER=user
export PATH="/usr/lib/wsl/lib:/home/user/SegAgent/.venv/bin:${PATH}"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PYTHON="/home/user/SegAgent/.venv/bin/python"

run_one() {
  local model="$1"
  local run_id="$2"
  local log_name="$3"
  local resume_args=()
  local run_json="experiments/stage1/${model}/${run_id}/run.json"
  local checkpoint="checkpoints/stage1/${model}/${run_id}/last.pt"
  local history="experiments/stage1/${model}/${run_id}/metrics/history.jsonl"
  if [[ -f "$run_json" && -f "$checkpoint" && -f "$history" ]]; then
    local run_status
    run_status=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("status", ""))' "$run_json")
    if [[ "$run_status" == "completed" ]]; then
      echo "$(date --iso-8601=seconds) SKIP completed ${model} ${run_id}"
      return 0
    fi
    resume_args=(--resume)
    echo "$(date --iso-8601=seconds) RESUME ${model} ${run_id}"
  else
    echo "$(date --iso-8601=seconds) RUN ${model} ${run_id}"
  fi
  "$PYTHON" scripts/train.py "$model" \
    --run-id "$run_id" \
    --device cuda \
    "${resume_args[@]}" \
    >>"$QUEUE/logs/${log_name}" 2>&1
  local status=$?
  echo "$(date --iso-8601=seconds) EXIT ${status} ${log_name}"
  return "$status"
}

run_one swin_unetr 20261119-swin_unetr-recipe-seed42 swin_unetr.log
swin_status=$?
run_one mednext 20261119-mednext-recipe-seed42 mednext.log
mednext_status=$?

echo "$(date --iso-8601=seconds) queue finished swin=${swin_status} mednext=${mednext_status}"
if [ "$swin_status" -ne 0 ] || [ "$mednext_status" -ne 0 ]; then
  exit 1
fi
exit 0
