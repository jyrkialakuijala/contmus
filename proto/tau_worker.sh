#!/bin/sh
# worker DEVICE THREADS: jobs from mteb_tau/jobs.txt in order, mkdir locks
cd /home/jyrki/contmus/proto || exit 1
L=results/sslr/mteb_tau
while read t s out low; do
  [ -s "$out.json" ] && continue
  "$(command -v gnumkdir || echo mkdir)" "$out.lock" 2>/dev/null || continue
  ../.venv/bin/python sslr_tau.py "$t" --split "$s" --lowc-dump "$low" --device "$1" --threads "$2" \
      --dump "$out.json" > "$out.log" 2>&1 || echo "failed $t $s $1" >> $L/failed.txt
done < $L/jobs.txt
echo done
