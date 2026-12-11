#!/bin/sh
# ideas_wait.sh: return when another queued idea reaches 200 results (or the queue is idle).
cd "$(dirname "$0")"
done_n() { for I in $(cat results/ideas/queue.txt); do [ $(ls results/ideas/$I/*.json 2>/dev/null | wc -l) -ge 200 ] && echo $I; done; }
start=$(done_n | wc -l)
while :; do
  sleep 120
  now=$(done_n | wc -l)
  [ "$now" -gt "$start" ] && { done_n | tr '\n' ' '; echo; exit 0; }
  ps -eo args | grep -q "[i]deas_queue" || { echo idle; exit 0; }
done
