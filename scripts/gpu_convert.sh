#!/bin/bash
# Конвертация LindotAI/Lin-1.1-Epsilon (Qwen2-0.5B) в Engram: данные, zero-shot оценка, дистилляция, оценка.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
export PYTHONPATH=$HOME/engpkgs_conv:$PYTHONPATH
{
mkdir -p models/lin
for f in config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors; do
  [ -s models/lin/$f ] || curl -sSL -o models/lin/$f https://huggingface.co/LindotAI/Lin-1.1-Epsilon/resolve/main/$f
done
ls -la models/lin; df -h / | tail -1
pip install -q --target $HOME/engpkgs_conv tokenizers safetensors 2>&1 | tail -1
PYTHONPATH=$HOME/engpkgs_conv:$HOME/engpkgs $PY convert_hf.py prepare --model models/lin --max_tokens 20000000 --val_tokens 2000000 --out data/lin
} > $O/conv_setup.log 2>&1
$PY convert_hf.py eval --model models/lin --data data/lin_val.bin --ctx 4096 16384 32768 --n 2 --passkey --passkey_ctx 4096 16384 --out $O/conv_eval.jsonl > $O/conv_eval0.log 2>&1
$PY convert_hf.py distill --model models/lin --data data/lin_train.bin --steps 600 --seq 4096 --out runs/lin_engram > $O/conv_distill.log 2>&1
$PY convert_hf.py eval --model models/lin --adapter runs/lin_engram --data data/lin_val.bin --ctx 4096 16384 32768 --n 2 --passkey --passkey_ctx 4096 16384 --skip_full --out $O/conv_eval.jsonl > $O/conv_eval1.log 2>&1
echo CONV_DONE >> $O/conv_eval1.log
