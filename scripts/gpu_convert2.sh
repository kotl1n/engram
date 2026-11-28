#!/bin/bash
# Роутинг мельче чанка: passkey и NLL для route_every 8/16 (адаптер без и после дистилляции),
# затем дистилляция с route_every=16 и её оценка.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
while pgrep -f gpu_convert.sh > /dev/null; do sleep 30; done
for re in 16 8; do
  $PY convert_hf.py eval --model models/lin --data data/lin_val.bin --ctx 4096 16384 --n 2 --skip_full \
      --passkey --passkey_ctx 4096 16384 --route_every $re --out $O/conv_eval_re.jsonl > $O/conv_eval_re${re}_zs.log 2>&1
  $PY convert_hf.py eval --model models/lin --adapter runs/lin_engram --data data/lin_val.bin --ctx 4096 16384 --n 2 --skip_full \
      --passkey --passkey_ctx 4096 16384 --route_every $re --out $O/conv_eval_re.jsonl > $O/conv_eval_re${re}_d.log 2>&1
done
$PY convert_hf.py distill --model models/lin --data data/lin_train.bin --steps 600 --seq 4096 --route_every 16 --out runs/lin_engram_re16 > $O/conv_distill_re16.log 2>&1
$PY convert_hf.py eval --model models/lin --adapter runs/lin_engram_re16 --data data/lin_val.bin --ctx 4096 16384 32768 --n 2 --skip_full \
    --passkey --passkey_ctx 4096 16384 --out $O/conv_eval_re.jsonl > $O/conv_eval_re16_d2.log 2>&1
echo RE_DONE >> $O/conv_eval_re16_d2.log
