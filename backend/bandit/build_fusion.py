"""Precompute the participant's BGE and SigLIP 2 vectors. No network during serving."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from . import game_bandit_late_fusion as lf
from .inputs import HERE
from ..steam import games as steam_games

TEXT_REV = "fd0972f93284f9608f66967ee0eb262b281d7d9a"
IMAGE_REV = "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"
WEB = HERE.parents[1] / "web"


def stamp(games):
    values = [TEXT_REV, IMAGE_REV, [[g["id"], lf.game_text(g)] for g in games]]
    return sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()


def snapshot(path, model, revision):
    if path:
        return str(path.resolve())
    from huggingface_hub import snapshot_download
    return snapshot_download(model, revision=revision, allow_patterns=["*.safetensors", "*.json", "*.model"])


def sources(catalog, games, directory, archive):
    groups = []
    if catalog == "yandex":
        with ZipFile(archive) as z:
            for g in games:
                name = str(g["id"]) + ".jpg"
                entry = z.getinfo("images/" + name)
                if entry.file_size > 10_000_000:
                    raise ValueError(f"Oversized image: {name}")
                path = directory / name
                path.write_bytes(z.read(entry))
                groups.append([path])
    else:
        manifest = json.loads((WEB / "steam-shots.json").read_text())
        for game in games:
            key = str(game["id"])
            files = [WEB / "assets" / "shots" / f"{key}-{j+1}.jpg"
                     for j in range(len(manifest[key]))]
            if not files:
                raise ValueError(f"Missing screenshots for {key}")
            groups.append(files)
    return groups


def build(catalog, games, args, model):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        groups = sources(catalog, games, folder, args.yandex_zip)
        frames, hashes = [], []
        for game, paths in zip(games, groups):
            for j, path in enumerate(paths):
                name = f"{game['id']}-{j}"
                (folder / f"{name}.jpg").symlink_to(path)
                frames.append({"id": name})
                hashes.append(sha256(path.read_bytes()).hexdigest())
        print(f"{catalog}: {len(games)} games / {len(frames)} images", flush=True)
        images = lf.encode_images(frames, folder, args.device, args.batch_size)
    if images.shape != (len(frames), 768) or not np.allclose(np.linalg.norm(images, axis=1), 1):
        raise ValueError("Incomplete SigLIP 2 features")
    chunks = np.split(images, np.cumsum([len(x) for x in groups])[:-1])
    visual = np.array([chunk.mean(axis=0) for chunk in chunks])
    visual /= np.linalg.norm(visual, axis=1, keepdims=True)
    text = model.encode([lf.game_text(g) for g in games], normalize_embeddings=True)
    target = HERE / f"fusion_{catalog}.npz"
    with NamedTemporaryFile(dir=HERE, suffix=".npz", delete=False) as out:
        np.savez_compressed(out, ids=[g["id"] for g in games], stamp=stamp(games),
                            hashes=hashes, counts=[len(c) for c in chunks],
                            text=text, visual=visual.astype("float32"),
                            first=np.array([c[0] for c in chunks], dtype="float32"))
    Path(out.name).replace(target)
    print(f"{target.name}: {text.shape} + {visual.shape}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yandex-zip", type=Path)
    parser.add_argument("--catalog", choices=("yandex","steam","both"), default="both")
    parser.add_argument("--text-dir", type=Path)
    parser.add_argument("--image-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if args.catalog != "steam" and not args.yandex_zip:
        parser.error("--yandex-zip is required for Yandex")
    if args.batch_size < 1:
        parser.error("Use a positive batch size")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(snapshot(args.text_dir, lf.MODEL, TEXT_REV), device=args.device)
    lf.VISUAL_MODEL = snapshot(args.image_dir, lf.VISUAL_MODEL, IMAGE_REV)
    if args.catalog != "steam":
        build("yandex", json.loads((HERE / "games.json").read_text()), args, model)
    if args.catalog != "yandex":
        build("steam", steam_games(), args, model)


if __name__ == "__main__":
    main()
