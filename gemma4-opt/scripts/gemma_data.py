"""Rewrite the Qwen-format test data of qwen35-opt into the Gemma 4 chat format.

usage: gemma_data.py OUTDIR IN.jsonl [IN.jsonl...]

The same documents and questions in the same order, so the two projects stay comparable.
Format checked against the model's own chat template (non-thinking mode):
    <bos><|turn>user\nQ<turn|>\n<|turn>model\n<|channel>thought\n<channel|>
past assistant turns carry no thought block.  qeval tokenizes without adding special tokens,
so <bos> is written into its texts; llama-server adds it by itself, so prompts for the server
(field "prompt" with a HumanEval id) do not get it.
"""
import json
import os
import sys

OPEN = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
GOPEN = "<|turn>model\n<|channel>thought\n<channel|>"
TAGS = [(OPEN, "<|turn>model\n"), ("<|im_start|>user\n", "<|turn>user\n"), ("<|im_end|>", "<turn|>")]


def convert(text):
    """Chat turns and the trailing generation prompt; other text is returned unchanged."""
    tail = ""
    if text.endswith(OPEN):
        text, tail = text[: -len(OPEN)], GOPEN
    for old, new in TAGS:
        text = text.replace(old, new)
    # documents are cut at a fixed length: drop a Qwen tag that was cut in half at the end
    cut = text.rfind("<|im_")
    if cut >= 0:
        text = text[:cut]
    return text + tail


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for path in sys.argv[2:]:
        rows = [json.loads(x) for x in open(path, encoding="utf-8")]
        for r in rows:
            if "text" in r:
                r["text"] = "<bos>" + convert(r["text"])
            if "ctx" in r:
                r["ctx"] = "<bos>" + convert(r["ctx"])
            if "prompt" in r:
                r["prompt"] = convert(r["prompt"])
        name = os.path.join(out, os.path.basename(path))
        with open(name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(rows))


if __name__ == "__main__":
    main()
