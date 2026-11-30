#!/bin/bash
# GRPO роутера в новых условиях: без слотов, бюджет 8, смесь задач поиска; затем оценка при генерации.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
$PY convert_hf.py grpo --model models/lin --data data/lin_train.bin --adapter runs/lin_engram_grpo3 --route_every 16 \
    --mem_bias zero --temp 2 --reread_k 8 --no_slots --pk_frac 0.5 \
    --pk_tasks passkey niah_single niah_multikey niah_multivalue niah_multiquery vt \
    --steps 300 --seq 2048 --group 8 --lr 5e-4 --out runs/lin_engram_grpo4 > $O/conv_grpo4.log 2>&1
$PY ruler_decode.py --model models/lin --adapter runs/lin_engram_grpo4 --data data/lin_val.bin --ctx 4096 --n 15 \
    --variants full lag token lag_joint token_joint --mem_bias zero --reread_k 8 \
    --out $O/ruler_decode.jsonl > $O/ruler_decode_g4.log 2>&1
echo G4_DONE >> $O/ruler_decode_g4.log
