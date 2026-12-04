#!/usr/bin/env bash
# One-shot SegResNet formal recipe. Starts at 2026-11-23 05:52 CST.
set -u
cd /home/user/SegAgent
QUEUE="experiments/stage1/training_queue/20261123-segresnet-recipe-v1"
mkdir -p "$QUEUE/logs"
exec >>"$QUEUE/logs/orchestrator.log" 2>&1

echo "===== launcher invoked $(date --iso-8601=seconds) pid $$ ====="
exec 9>"$QUEUE/queue.lock"
if ! flock -n 9; then
  echo "$(date --iso-8601=seconds) already scheduled or running"
  exit 0
fi

TARGET="2026-11-23T05:52:00+08:00"
now=$(date +%s)
target=$(date -d "$TARGET" +%s)
wait_s=$((target - now))
if (( wait_s > 0 )); then
  echo "$(date --iso-8601=seconds) waiting ${wait_s}s until ${TARGET}"
  sleep "$wait_s"
fi

if crontab -l >"/tmp/segagent-cron.$$" 2>/dev/null; then
  grep -v 'launch_segresnet_20261123.sh' "/tmp/segagent-cron.$$" | crontab - || true
  rm -f "/tmp/segagent-cron.$$"
  echo "$(date --iso-8601=seconds) removed one-shot crontab entry"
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
echo "$(date --iso-8601=seconds) RUN segresnet 20261123-segresnet-recipe-seed42"
"$PYTHON" scripts/train.py segresnet \
  --run-id 20261123-segresnet-recipe-seed42 \
  --device cuda \
  >>"$QUEUE/logs/segresnet.log" 2>&1
status=$?
echo "$(date --iso-8601=seconds) EXIT ${status} segresnet.log"
exit "$status"
