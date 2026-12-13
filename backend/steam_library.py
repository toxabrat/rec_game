"""Optional public Steam library import. No Steam credentials in the client."""
from http.client import HTTPSConnection, HTTPException
import json
import os
import re
from urllib.parse import urlencode


class LibraryError(ValueError):
    pass


def enabled():
    return bool(os.environ.get("STEAM_WEB_API_KEY", "").strip())


def owned_apps(profile):
    match = re.fullmatch(r"(?:https://steamcommunity\.com/profiles/)?(7656[0-9]{13})/?",
                         profile.strip() if isinstance(profile, str) else "")
    if not match:
        raise LibraryError("Укажи свой SteamID64 или ссылку steamcommunity.com/profiles/свой_ID.")
    if not enabled():
        raise LibraryError("Импорт по SteamID не настроен. Вставь список игр из Steam.")
    query = urlencode({"steamid": match[1], "include_appinfo": "false", "include_played_free_games": "true"})
    conn = HTTPSConnection("api.steampowered.com", timeout=5)
    try:
        conn.request("GET", "/IPlayerService/GetOwnedGames/v1/?" + query,
                     headers={"x-webapi-key": os.environ["STEAM_WEB_API_KEY"].strip()})
        reply = conn.getresponse()
        if reply.status != 200:
            raise LibraryError("Steam не ответил. Попробуй позже или импортируй список игр.")
        data = json.loads(reply.read(8 * 1024 * 1024))["response"]
        if not isinstance(data, dict) or "game_count" not in data:
            raise LibraryError("Библиотека скрыта или недоступна. Вставь список своих игр из Steam.")
        if data["game_count"] == 0:
            return []
        return list(dict.fromkeys(str(game["appid"]) for game in data["games"]
                                  if type(game["appid"]) is int))
    except LibraryError:
        raise
    except (HTTPException, OSError, ValueError, TypeError, KeyError):
        raise LibraryError("Не удалось получить библиотеку Steam. Попробуй ещё раз.") from None
    finally:
        conn.close()
