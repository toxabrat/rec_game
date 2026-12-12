"""One-off CPU encoding. Run from the project root with python -m backend.bandit.build."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import game_bandit
from .inputs import CACHE, HERE, REVISION, fingerprint, model_games


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, help="Local snapshot of GulkoA/gamespace.2")
    directory = parser.parse_args().model_dir
    if not directory:
        from huggingface_hub import snapshot_download
        directory = Path(snapshot_download(game_bandit.MODEL, revision=REVISION,
                                           allow_patterns=["*.json", "*.safetensors"]))
    manifest = HERE.parents[1] / "experiments" / "weights.sha256.json"
    for name, expected in json.loads(manifest.read_text()).items():
        if name.startswith("gamespace/"):
            path = directory / name.split("/", 1)[1]
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Incorrect model file: {path}")
    games = model_games()
    game_bandit.MODEL = str(directory.resolve())
    S, K, X, G, genres = game_bandit.build_matrices(games, "cpu", "linear", 0.5, 0.3)
    with NamedTemporaryFile(dir=HERE, suffix=".npz", delete=False) as out:
        np.savez_compressed(out, S=S, K=K, X=X, G=G, genres=genres,
                            fingerprint=fingerprint(games), ids=[g["id"] for g in games])
    Path(out.name).replace(CACHE)
    print(f"{CACHE.name}: {len(games)} games, {len(genres)} genres, X={X.shape}")


if __name__ == "__main__":
    main()
