"""Download and check the two frozen ONNX models for --semantic-dir."""

import argparse
from pathlib import Path
import hashlib
import shutil
import urllib.request
import tempfile

MODELS = {
    "mini": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    ),
    "rank": (
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9",
    ),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def get(directory):
    directory.mkdir(exist_ok=True, parents=True)
    for prefix, (repo, tok_sha, model_sha) in MODELS.items():
        for ext, rel, expected in [
            ("json", "tokenizer.json", tok_sha),
            ("onnx", "onnx/model_quint8_avx2.onnx", model_sha),
        ]:
            dest = directory / (prefix + "." + ext)
            if dest.exists():
                if digest(dest) != expected:
                    raise ValueError(f"Unexpected local file: {dest}")
                continue
            url = f"https://huggingface.co/{repo}/resolve/main/{rel}"
            print("Downloading", url)
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                path = Path(tmp) / dest.name
                with (
                    urllib.request.urlopen(url, timeout=180) as response,
                    path.open("wb") as out,
                ):
                    shutil.copyfileobj(response, out)
                if digest(path) != expected:
                    raise ValueError(f"Unexpected content from {url}")
                path.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    get(p.parse_args().directory)
