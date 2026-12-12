"""One source of game identities, order, descriptions and genres."""
import json
from pathlib import Path

from .bandit.inputs import model_games

DATA = Path(__file__).resolve().parents[1] / "data"
LABELS = json.loads((DATA / "genres.json").read_text("utf-8"))
SOURCES = {ru: en for en, ru in LABELS.items()}
GENRES = list(LABELS.values())
PRIMARY_GENRES = GENRES[:7]
EXTRA_TAGS = {label: label for label in GENRES[7:]}


def card(source, order):
    key = f"yandex-{source['id']}"
    url = source["source_url"]
    if not url.startswith("https://yandex.ru/games/app/") or not source["image_url"].startswith("https://avatars.mds.yandex.net/"):
        raise ValueError(f"Unexpected game link for {key}")
    genres = [LABELS[name.lower()] for name in source["genres"]]
    return {"id": key, "source_id": source["id"], "order": order, "title": source["title"],
            "genre": genres[0], "genres": genres, "tags": source["tags"],
            "description": source["description"], "store": "yandex", "platform": "Яндекс Игры",
            "external_id": str(source["id"]), "url": url, "launch_url": url,
            "art": f"/assets/{key}.jpg"}


GAMES = [card(g, n) for n, g in enumerate(model_games())]
BY_ID = {g["id"]: g for g in GAMES}
if len(BY_ID) != len(GAMES):
    raise ValueError("Duplicate game id in backend/bandit/games.json")

# Synthetic counts for the demo lane, indexed by source ID and unrelated to rankings.
FIXTURE = {g["id"]: {"week": [100, 103 + (g["source_id"]*17) % 46],
                     "day": [40, 41 + (g["source_id"]*7) % 17]} for g in GAMES}
