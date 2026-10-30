#!/usr/bin/env bash
# Redraws logs/progress.png every 30 s while any lab run or queue is alive; an open image viewer reloads it.
cd "$(dirname "$0")/.."
while pgrep -f 'run_(robustness|paderborn)_study.py|lab/run_queue.sh' >/dev/null; do
  .venv/bin/python3 lab/progress_fig.py logs/.progress_tmp.png >/dev/null 2>&1 && mv logs/.progress_tmp.png logs/progress.png
  sleep 30
done
