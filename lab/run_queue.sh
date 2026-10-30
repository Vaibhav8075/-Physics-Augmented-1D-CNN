#!/usr/bin/env bash
# Runs lab Paderborn studies one after another: bash lab/run_queue.sh [--after PID] SETTING...
# With --after it first waits for that process (e.g. the CWRU run) to end. Start it detached so it survives logout:
#   setsid nohup systemd-inhibit --what=sleep:idle --mode=block --who=pac-queue --why="PAC-1DCNN lab runs" \
#     bash lab/run_queue.sh --after <pid> N15_M01_F10 N15_M07_F04 > logs/lab_queue_a.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
if [ "$1" = --after ]; then
  while kill -0 "$2" 2>/dev/null; do sleep 60; done
  echo "$(date '+%F %T') process $2 ended"
  shift 2
fi
for s in "$@"; do
  echo "$(date '+%F %T') start pu_$s"
  PAC_RESULTS_DIR=results/lab/pu_$s .venv/bin/python3 run_paderborn_study.py --settings $s > logs/lab_pu_$s.log 2>&1
  echo "$(date '+%F %T') end pu_$s (exit $?)"  # a failed run is logged and the queue goes on
done
echo "$(date '+%F %T') queue done"
