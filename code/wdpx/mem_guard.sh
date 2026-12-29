#!/usr/bin/env bash
# Memory guard for run_rls.py (needs no root and no systemd scope).
# Every 5 s it sums the resident memory (RSS) of this user's run_rls.py / rls_baseline.py / RLS_
# processes; if the total exceeds LIMIT_GB (default 700) it kills all of them and exits.
# It exits by itself when run_rls.py is no longer running.  Start it right after run_rls.py:
#   nohup bash mem_guard.sh 700 > mem_guard_$(hostname).log 2>&1 &
LIMIT_GB=${1:-700}
LIMIT_KB=$((LIMIT_GB * 1024 * 1024))
sleep 10                                   # give run_rls.py time to start
peak=0
n=0
total_kb() {
  # $2 = executable; excludes awk/grep/bash whose command line merely contains the pattern
  ps -u "$USER" -o rss=,args= |
    awk '$2 ~ /python|RLS_/ && /run_rls\.py|rls_baseline\.py|RLS_/ {s += $1} END {print s + 0}'
}
echo "$(date '+%F %T') guard started, limit ${LIMIT_GB} GB"
while pgrep -u "$USER" -f 'run_rls\.py' >/dev/null; do
  kb=$(total_kb)
  [ "$kb" -gt "$peak" ] && peak=$kb
  if [ "$kb" -gt "$LIMIT_KB" ]; then
    echo "$(date '+%F %T') total $((kb / 1048576)) GB > ${LIMIT_GB} GB -> killing run_rls.py, rls_baseline.py, RLS_"
    pkill -9 -u "$USER" -f 'run_rls\.py'
    pkill -9 -u "$USER" -f 'rls_baseline\.py'
    pkill -9 -u "$USER" -f 'RLS_'
    exit 1
  fi
  n=$((n + 1))
  if [ $((n % 12)) -eq 0 ]; then           # one status line per minute
    echo "$(date '+%F %T') now $((kb / 1048576)) GB, peak $((peak / 1048576)) GB"
  fi
  sleep 5
done
echo "$(date '+%F %T') run_rls.py finished; peak $((peak / 1048576)) GB"
