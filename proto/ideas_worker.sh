#!/bin/sh
# ideas_worker.sh <idea> <threads> [device]: runs the idea on every development task
# (BGE split 0 and MiniLM split 0) not yet done, with mkdir locks so several
# workers can share the list.  Output: results/ideas/<idea>/<enc>__<task>_s0.json
cd "$(dirname "$0")"
I=$1; TH=${2:-4}; DEV=${3:-cpu}
export OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH
O=results/ideas/$I; mkdir -p $O
# One device per encoder, the same for every idea: a validation near-tie can flip between
# CPU and GPU arithmetic, so an idea and its reference must run on the same device.
if [ -z "$ENCS" ]; then ENCS=bge; [ "$DEV" = cuda ] && ENCS=minilm; fi   # ENCS=… overrides
for enc in $ENCS; do
  for f in results/sslr/mteb_lowc/bge/*_s0.json; do     # the 100 tasks (same for every encoder)
    t=$(basename $f _s0.json)
    out=$O/${enc}__${t}_s0.json; lock=$O/${enc}__${t}.lock
    [ -e $out ] && continue
    mkdir $lock 2>/dev/null || continue
    name=$t; [ $enc != bge ] && name=$enc/$t
    [ $enc != bge ] && [ ! -e cache/mteb/$enc/$t.npz ] && { rmdir $lock; continue; }
    ../.venv/bin/python ideas.py $I $name --split 0 --threads $TH --device $DEV --dump $out \
      >> $O/log.txt 2>&1 || echo "$enc $t" >> $O/failed.txt
    rmdir $lock
  done
done
