#!/bin/sh
# ideas_queue.sh <threads> [device]: work through results/ideas/queue.txt (idea ids,
# one per line, in order; re-read on every pass) with ideas_worker.sh, which skips
# tasks done or locked by another runner. A pass that did nothing ends the runner,
# except a CPU runner while a cuda runner is alive: its BGE work may be waiting on the
# MiniLM screen (research/screening.md), so it sleeps 10 min and tries again.
cd "$(dirname "$0")"
while :; do
  before=$(find results/ideas -maxdepth 2 -name '*.json' 2>/dev/null | wc -l)
  for I in $(cat results/ideas/queue.txt); do
    ./ideas_worker.sh $I "$1" "${2:-cpu}"
  done
  after=$(find results/ideas -maxdepth 2 -name '*.json' 2>/dev/null | wc -l)
  if [ "$after" -eq "$before" ]; then
    [ "${2:-cpu}" = cpu ] && ps -eo args | grep -q "[i]deas_queue.sh .* cuda" || break
    sleep 600
  fi
done
