#!/bin/bash
# Совместное перечитывание в режиме генерации (те же попытки, что gpu_decode.sh).
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
$PY ruler_decode.py --model models/lin --adapter runs/lin_engram_grpo3 --data data/lin_val.bin --ctx 4096 --n 15 \
    --variants full lag_joint token_joint oracle_joint --mem_bias zero --reread_k 8 \
    --out $O/ruler_decode.jsonl > $O/ruler_decode_joint.log 2>&1
echo DJ_DONE >> $O/ruler_decode_joint.log
