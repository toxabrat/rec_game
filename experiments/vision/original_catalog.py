"""Fixed 35-game catalog for the historical cover-transfer experiment only."""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
EXTRA_TAGS = {
    "Рогалики": "Рогалик", "Метроидвании": "Метроидвания", "Карточные": "Карточная",
    "Исследование": "Исследование", "Аркады": "Аркада", "Шутеры": "Шутер", "Логика": "Логика",
}
GAMES = sorted(
    [game for source in ("steam.json", "yandex.json")
     for game in json.loads((DATA / source).read_text(encoding="utf-8"))],
    key=lambda game: game["order"],
)
BY_ID = {game["id"]: game for game in GAMES}
