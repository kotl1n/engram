#!/bin/bash
# Совместное перечитывание (выбранные чанки пересчитываются одной последовательностью и видят друг друга).
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
for rk in 4 8; do
  $PY ruler_eval.py --model models/lin --adapter runs/lin_engram_grpo3 --data data/lin_val.bin --ctx 4096 --n 20 --seed 11 \
      --mem_bias zero --reread_k $rk --variants full engram engram_joint oracle_noslots oracle_noslots_joint oracle_joint \
      --out $O/ruler_joint.jsonl > $O/ruler_joint_$rk.log 2>&1
done
echo JOINT_DONE >> $O/ruler_joint_8.log
