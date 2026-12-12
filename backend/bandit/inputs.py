"""The supplied JSON is the only source of model inputs."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVISION = "a13138659fe72ac47585acd66847b337ace1f8d7"
CACHE = HERE / "features.npz"


def model_games():
    return json.loads((HERE / "games.json").read_text("utf-8"))


def fingerprint(games):
    digest = hashlib.sha256((HERE / "game_bandit.py").read_bytes())
    digest.update(REVISION.encode())
    digest.update(json.dumps(games, sort_keys=True).encode())
    return digest.hexdigest()
