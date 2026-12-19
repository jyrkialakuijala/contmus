#!/bin/sh
# ideas_worker.sh <idea> <threads> [device]: runs the idea on every development task
# (BGE split 0 and MiniLM split 0) not yet done, with mkdir locks so several
# workers can share the list.  Output: results/ideas/<idea>/<enc>__<task>_s0.json
cd "$(dirname "$0")"
I=$1; TH=${2:-4}; DEV=${3:-cpu}
export OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH
O=results/ideas/$I; mkdir -p $O
S=${SPLIT:-0}                                           # SPLIT=… for the resplit analyses (302, 303)
TASKS=${TASKS:-}                                        # TASKS=pattern: only tasks whose name contains it
# uutils mkdir (0.10.0, the default on this Ubuntu) is not atomic: two workers can both get the lock.
MKDIR=$(command -v gnumkdir || echo mkdir)
cur_lock=""
trap '[ -n "$cur_lock" ] && rmdir "$cur_lock" 2>/dev/null; exit 130' INT TERM HUP
# One device per encoder, the same for every idea: a validation near-tie can flip between
# CPU and GPU arithmetic, so an idea and its reference must run on the same device.
if [ -z "$ENCS" ]; then ENCS=bge; [ "$DEV" = cuda ] && ENCS=minilm; fi   # ENCS=… overrides
for enc in $ENCS; do
  # MiniLM screens BGE (research/screening.md): BGE runs only once MiniLM is in and not
  # significantly worse than its reference. SCREEN=0 turns the gate off.
  if [ "$enc" = bge ] && [ "${SCREEN:-1}" = 1 ]; then
    ../.venv/bin/python screen.py $I || continue
  fi
  if [ -e cache/mteb/$enc/tasks.txt ]; then L=$(cat cache/mteb/$enc/tasks.txt)   # a domain's own tasks
  else L=$(ls results/sslr/mteb_lowc/bge/ | sed -n 's/_s0.json$//p'); fi           # the 100 MTEB tasks
  for t in $L; do
    [ -n "$TASKS" ] && case "$t" in *$TASKS*) ;; *) continue ;; esac
    out=$O/${enc}__${t}_s$S.json; lock=$O/${enc}__${t}_s$S.lock
    [ -e "$out" ] && continue
    "$MKDIR" "$lock" 2>/dev/null || continue
    cur_lock=$lock
    name=$t; [ "$enc" != bge ] && name=$enc/$t
    [ "$enc" != bge ] && [ ! -e cache/mteb/$enc/$t.npz ] && { rmdir "$lock"; cur_lock=""; continue; }
    ../.venv/bin/python ideas.py $I $name --split $S --threads $TH --device $DEV --dump "$out" \
      >> "$O/log.txt" 2>&1 || echo "$enc $t" >> "$O/failed.txt"
    rmdir "$lock"
    cur_lock=""
  done
done
