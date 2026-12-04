#!/usr/bin/env bash
# One-shot launcher for the nnU-Net resume. Cron starts this at 2026-11-18 04:00 CST.
set -u
cd /home/user/SegAgent
QUEUE="experiments/stage1/training_queue/20261116-nnunet-pvtformer-v1"
mkdir -p "$QUEUE/logs"
exec >>"$QUEUE/logs/scheduled-20261118.log" 2>&1

echo "===== scheduled start $(date --iso-8601=seconds) ====="
exec 9>"$QUEUE/scheduled.lock"
if ! flock -n 9; then
  echo "nnU-Net launcher already running; leaving it alone"
  exit 0
fi

# The crontab entry is day-of-month 18 in November, so drop it after it fires.
if crontab -l >"/tmp/segagent-cron.$$" 2>/dev/null; then
  grep -v 'launch_nnunet_20261118.sh' "/tmp/segagent-cron.$$" | crontab - || true
  rm -f "/tmp/segagent-cron.$$"
  echo "removed one-shot crontab entry"
fi

export HOME=/home/user
export USER=user
export PATH="/home/user/SegAgent/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

echo "nvidia-smi before training:"
nvidia-smi || echo "nvidia-smi failed"

/home/user/SegAgent/.venv/bin/python scripts/run_nnunet_pvtformer.py
status=$?
echo "===== scheduled exit ${status} $(date --iso-8601=seconds) ====="
exit "$status"
