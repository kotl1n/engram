#!/bin/bash
# Перечитывание с SSD: скорость/качество против пересчёта; затем бюджет перечитывания 2/4/8 на RULER.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
A=runs/lin_engram_grpo3
$PY kv_ssd_bench.py --model models/lin --adapter $A --data data/lin_val.bin --ctx 16384 32768 --decode 64 \
    --mem_bias zero --kv_dir $HOME/engram_kv --passkey_n 10 --passkey_ctx 8192 --out $O/kvssd.jsonl > $O/kvssd.log 2>&1
rm -rf $HOME/engram_kv
for rk in 2 4 8; do
  $PY ruler_eval.py --model models/lin --adapter $A --data data/lin_val.bin --ctx 4096 --n 20 --seed 11 --mem_bias zero \
      --reread_k $rk --tasks niah_single niah_multikey niah_multivalue niah_multiquery \
      --variants engram oracle oracle_noslots --out $O/ruler_budget.jsonl > $O/ruler_budget_$rk.log 2>&1
done
echo KVSSD_ALL_DONE >> $O/ruler_budget_8.log
