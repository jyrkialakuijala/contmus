#!/bin/sh
# gpu_all.sh: every remaining GPU job of the X/B ideas, strictly one at a time (the GPU has
# ~2 GB beside llama-server and the MiniLM queue runner). Each step skips finished tasks, so
# the script can be rerun to fill gaps left by out-of-memory failures.
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1
L=results/embed/gpu_all.log
for k in e5 gte mpnet legalbert bge_instr mrl bge_chunk; do
  ../.venv/bin/python embed_more.py $k --device cuda --threads 2 >> $L 2>&1 || echo "FAILED $k" >> $L
done
for k in tokens chunks augs diff nli splade; do
  ../.venv/bin/python embed_tokens.py $k --device cuda >> $L 2>&1 || echo "FAILED $k" >> $L
done
for w in setfit full; do ../.venv/bin/python xp_finetune.py $w --device cuda >> $L 2>&1 || echo "FAILED $w" >> $L; done
[ -d cache/mteb/minilm_simcse ] || ../.venv/bin/python xp_finetune.py simcse --device cuda >> $L 2>&1 || echo "FAILED simcse" >> $L
HF_DATASETS_OFFLINE=1 ../.venv/bin/python prep_extra.py --device cuda >> $L 2>&1 || echo "FAILED extra" >> $L
../.venv/bin/python prep_newpool.py --device cuda >> $L 2>&1 || echo "FAILED newpool" >> $L
echo "gpu_all done" >> $L
