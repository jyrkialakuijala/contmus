#!/bin/sh
# ideas_queue.sh <threads> [device]: work through results/ideas/queue.txt (idea ids,
# one per line, in order; re-read on every pass) with ideas_worker.sh, which skips
# tasks done or locked by another runner. Stops after a pass that did nothing.
cd "$(dirname "$0")"
while :; do
  before=$(ls results/ideas/*/*.json 2>/dev/null | wc -l)
  for I in $(cat results/ideas/queue.txt); do
    ./ideas_worker.sh $I "$1" "${2:-cpu}"
  done
  after=$(ls results/ideas/*/*.json 2>/dev/null | wc -l)
  [ "$after" -eq "$before" ] && break
done
