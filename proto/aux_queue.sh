#!/bin/sh
# aux_queue.sh <threads>: work through results/ideas/aux.txt, lines "IDEA ENCS SPLIT [TASKS]"
# (re-read every pass), with ideas_worker.sh on the CPU. Sleeps 10 minutes after a pass that did nothing.
cd "$(dirname "$0")"
while :; do
  before=$(ls results/ideas/*/*.json 2>/dev/null | wc -l)
  while read I E S P; do
    [ -z "$I" ] && continue
    case "$I" in \#*) continue ;; esac
    ENCS=$E SPLIT=$S TASKS=$P ./ideas_worker.sh $I "$1" cpu < /dev/null
  done < results/ideas/aux.txt
  after=$(ls results/ideas/*/*.json 2>/dev/null | wc -l)
  [ "$after" -eq "$before" ] && sleep 600     # caches still being made: wait, then look again
done
