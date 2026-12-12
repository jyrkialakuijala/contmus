#!/bin/sh
# gpu_chain.sh: the later GPU jobs, one at a time, after the embedding chains are done
cd "$(dirname "$0")"
sleep 120
while ps -eo args | grep -q "[e]mbed_tokens\|[e]mbed_more\|[f]or k in tokens\|[f]or k in mpnet\|[f]or k in minilm_cls"; do sleep 60; done
for w in setfit full simcse; do ../.venv/bin/python xp_finetune.py $w --device cuda >> results/embed/ft.log 2>&1 || echo "FAILED $w" >> results/embed/ft.log; done
HF_DATASETS_OFFLINE=1 ../.venv/bin/python prep_extra.py --device cuda >> results/embed/extra.log 2>&1
HF_HUB_DISABLE_PROGRESS_BARS=1 ../.venv/bin/python prep_newpool.py --device cuda >> results/embed/newpool.log 2>&1
