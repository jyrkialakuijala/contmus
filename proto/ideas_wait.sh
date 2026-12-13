#!/bin/sh
# ideas_wait.sh: return when another queued idea is finished (or the queue is idle):
# 200 results, or MiniLM done and BGE skipped by the screen (research/screening.md).
cd "$(dirname "$0")"
done_n() { for I in $(cat results/ideas/queue.txt); do
  if [ $(ls results/ideas/$I/bge__*.json results/ideas/$I/minilm__*.json 2>/dev/null | wc -l) -ge 200 ]; then echo $I
  elif [ "$(cut -c1 results/ideas/$I/screen.txt 2>/dev/null)" = 1 ]; then echo $I; fi; done; }
start=$(done_n | wc -l)
while :; do
  sleep 120
  now=$(done_n | wc -l)
  [ "$now" -gt "$start" ] && { done_n | tr '\n' ' '; echo; exit 0; }
  ps -eo args | grep -q "[i]deas_queue" || { echo idle; exit 0; }
done
