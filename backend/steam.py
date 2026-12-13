"""Steam storefront snapshot. All text supplied to either ranker is English."""
from pathlib import Path
import json
import os
import re

SNAPSHOT = Path(__file__).resolve().parents[1] / "data" / "steam200.json"
# Steam's publisher genres are coarse. Surface a few exact community tags too.
PICKS = ("RPG", "Racing", "Shooter", "Adventure", "Strategy", "Puzzle", "Survival",
         "Platformer", "Simulation", "Roguelike", "Action", "Horror", "Fighting", "Open World")


# A store error can have HTTP status 200. Keep availability separate from ML inputs.
def community_apps(region):
    snapshot = json.loads(SNAPSHOT.with_name("steam-availability-ru.json").read_text("utf-8"))
    return frozenset(snapshot["store_unavailable"]) if region.upper() == snapshot["region"] else frozenset()


COMMUNITY_APPS = community_apps(os.environ.get("PLAYDECK_STEAM_REGION", "RU"))


def games():
    rows = json.loads(SNAPSHOT.read_text("utf-8"))
    if len(rows) != 200 or len({row["id"] for row in rows}) != 200:
        raise ValueError("Expected 200 distinct Steam apps")
    for row in rows:
        appid = row["id"]
        if not isinstance(appid, int) or row["source_url"] != f"https://store.steampowered.com/app/{appid}/?l=english":
            raise ValueError(f"Invalid Steam link for {appid}")
        official, tags = row["genres"], row["tags"]
        if (row["language"] != "english" or not row["description"] or not official or
                re.search("[а-яё]", " ".join([row["title"], row["description"], *official, *tags]), re.I)):
            raise ValueError(f"Expected Steam metadata in English for {appid}")
        # Keep the publisher's list intact for display. Only top user tags can
        # add a picker category. A stray low-ranked tag mustn't define a game.
        # A broad store listing may include unrelated categories. Preserve
        # all of them for display, but require tag evidence for long lists.
        supported = [t for t in official if len(official) <= 5 or t in tags]
        features = [t for t in tags if t in PICKS and
                    (t in tags[:6] or any(t in top for top in tags[:5]))]
        specific = [t for t in features if t not in ("Action", "Adventure", "Open World")]
        if "Puzzle" in specific:
            primary = "Puzzle"
        elif "Simulation" in features and any(t.endswith(" Sim") for t in tags[:4]):
            primary = "Simulation"
        elif "Roguelike" in features and any("Rogue" in t for t in tags[:4]):
            primary = "Roguelike"
        else:
            publisher = [t for t in supported if t in PICKS]
            primary = (specific or features or publisher or official)[0]
        row["store_genres"] = official
        row["genres"] = list(dict.fromkeys([primary, *supported, *features]))
    return rows


def card(source, order):
    appid = source["id"]
    url = source["source_url"]
    community = appid in COMMUNITY_APPS
    launch_url = f"https://steamcommunity.com/app/{appid}" if community else url
    return {"id": f"steam-{appid}", "source_id": appid, "order": order,
            "title": source["title"], "description": source["description"],
            "genre": source["genres"][0], "genres": source["genres"],
            "store_genres": source["store_genres"], "tags": source["tags"],
            "developers": source["developers"], "year": source["year"],
            "review_count": source["review_count"], "positive": source["positive"],
            "store": "steam", "platform": "Steam", "external_id": str(appid),
            "url": url, "launch_url": launch_url, "steam_community": community,
            "art": f"/assets/steam200/{appid}.jpg"}
