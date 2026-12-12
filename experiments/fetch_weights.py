"""Download fixed public weights only. No account or remote Python code."""
import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

REPOS = {
    "gamespace": ("GulkoA/gamespace.2", "a13138659fe72ac47585acd66847b337ace1f8d7",
                  ["config.json", "tokenizer.json", "model.safetensors",
                   "2_Dense/config.json", "2_Dense/model.safetensors"]),
    "bge": ("brunoramos09/game-similarity-bge-small", "fd0972f93284f9608f66967ee0eb262b281d7d9a",
            ["config.json", "tokenizer.json", "model.safetensors"]),
    "e5": ("Xenova/multilingual-e5-small", "761b726dd34fb83930e26aab4e9ac3899aa1fa78",
           ["tokenizer.json", "onnx/model_quantized.onnx"]),
}


def download(directory):
    manifest = {}
    for key, (repo, rev, files) in REPOS.items():
        for name in files:
            dest = directory / key / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                tmp = dest.with_suffix(".part")
                url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
                print("Downloading", key, name, flush=True)
                with urllib.request.urlopen(url, timeout=100) as response, tmp.open("wb") as out:
                    shutil.copyfileobj(response, out)
                if name.endswith(".json"):
                    json.loads(tmp.read_text())
                elif tmp.stat().st_size < 10000:
                    raise ValueError(f"Incomplete weights: {name}")
                tmp.replace(dest)
            manifest[key + "/" + name] = hashlib.sha256(dest.read_bytes()).hexdigest()
    (directory / "sha256.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=Path)
    download(cli.parse_args().directory)
