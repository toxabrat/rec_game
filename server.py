#!/usr/bin/env python3
"""Playdeck local application. Run with .venv/bin/python server.py --beta 0 --open."""
import argparse
import hmac
import json
import mimetypes
import os
import re
import sqlite3
import sys
import threading
import webbrowser
from contextlib import closing
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

# Keep the original python3 server.py launcher usable after adding NumPy.
if __name__ == "__main__" and sys.prefix == sys.base_prefix:
    local_python = Path(__file__).resolve().parent / ".venv" / "bin" / "python"
    if local_python.is_file() and Path(sys.executable) != local_python:
        os.execv(str(local_python), [str(local_python), *sys.argv])

# The catalog and its feature cache are loaded once, at import time.
if __name__ == "__main__" and "--steam" in sys.argv[1:]:
    os.environ["PLAYDECK_CATALOG"] = "steam"

from backend import storage
from backend.bandit.inputs import STEAM
from backend.bandit.runtime import BETA
from backend.catalog import BY_ID, ENGINE, GENRES, trends

WEB = Path(__file__).resolve().parent / "web"
SESSION_COOKIE = os.environ.get("PLAYDECK_COOKIE", "pd_duo_session")


class ApiError(Exception):
    def __init__(self, message, status=400):
        self.message, self.status = message, status


def game_id(body):
    key = body.get("game")
    if not isinstance(key, str) or key not in BY_ID:
        raise ApiError("Игра не найдена.", 404)
    return key


def credentials(body):
    name, password = body.get("name"), body.get("password")
    if not isinstance(name, str) or not re.fullmatch(r"[\w.-]{3,32}", name.strip()):
        raise ApiError("Ник должен содержать от 3 до 32 букв, цифр, точек, дефисов или подчёркиваний.")
    if not isinstance(password, str) or not 8 <= len(password) <= 128:
        raise ApiError("Длина пароля — от 8 до 128 символов.")
    return name.strip(), password


class Handler(BaseHTTPRequestHandler):
    server_version = "Playdeck/1"
    adaptive = None
    cookie_name = SESSION_COOKIE

    def send_data(self, status, body, mime, token=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=86400" if self.path.startswith("/assets/") else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if token:
            self.send_header("Set-Cookie", f"{self.cookie_name}={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age=15552000")
        self.end_headers()
        self.wfile.write(body)

    def json(self, data, status=200, token=None):
        self.send_data(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", token)

    def do_GET(self):
        path = urlsplit(self.path)
        if path.path == "/api/model":
            return self.json((self.adaptive or ENGINE).info())
        if path.path == "/api/trends":
            period = parse_qs(path.query).get("period", ["week"])[0]
            if period not in ("day", "week"):
                return self.json({"error": "Неизвестный период."}, 400)
            return self.json({"period": period, "demo": not STEAM, "items": trends(period)})
        if path.path in ("/api/state", "/api/history"):
            return self.api(path.path[5:], {})
        if path.path.startswith("/play/"):
            return self.api("launch", {"game": path.path[6:]})
        if path.path.startswith("/api/"):
            return self.json({"error": "Маршрут не найден."}, 404)
        file = (WEB / (unquote(path.path).lstrip("/") or "index.html")).resolve()
        if WEB not in file.parents or not file.is_file():
            return self.send_error(404)
        self.send_data(200, file.read_bytes(), mimetypes.guess_type(str(file))[0] or "application/octet-stream")

    def do_POST(self):
        path = urlsplit(self.path).path
        if not path.startswith("/api/"):
            return self.send_error(404)
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            return self.json({"error": "Запрос с другого сайта."}, 403)
        if self.headers.get_content_type() != "application/json":
            return self.json({"error": "Ожидается JSON."}, 415)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 <= size <= 65000:
                return self.json({"error": "Слишком большой запрос."}, 413)
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError()
        except (ValueError, UnicodeError):
            return self.json({"error": "Некорректный JSON."}, 400)
        self.api(path[5:], body)

    def api(self, route, body):
        try:
            with closing(storage.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                cookies = SimpleCookie()
                cookies.load(self.headers.get("Cookie", ""))
                cookie = cookies.get(self.cookie_name)
                token = cookie.value if cookie else ""
                row = db.execute("""SELECT s.profile,p.name FROM sessions s JOIN profiles p ON p.id=s.profile
                                   WHERE s.token=?""", (token,)).fetchone()
                fresh = None
                if row:
                    profile = row["profile"]
                    if "activeUser" in body and body["activeUser"] != row["name"]:
                        raise ApiError("Аккаунт сменился в другой вкладке. Обнови страницу.", 409)
                elif route == "state" and self.command == "GET":
                    profile, fresh = storage.guest(db)
                else:
                    raise ApiError("Сессия истекла. Обнови страницу.", 401)
                result = {}
                destination = None
                if route in ("register", "login", "switch", "logout", "reset"):
                    profile, fresh = self.auth(db, route, profile, token, body, row["name"])
                elif route == "launch":
                    game = BY_ID[game_id(body)]
                    if self.command != "GET":
                        raise ApiError("Открой ссылку на игру.", 405)
                    destination = game["launch_url"]
                    storage.event(db, profile, "store_open" if game["store"] == "steam" else "launch_click", game["id"])
                elif route not in ("state", "card", "history"):
                    result = self.mutate(db, route, profile, body)
                if route == "card":
                    data = storage.draw_card(db, profile, self.adaptive)
                elif route == "history":
                    rows = db.execute("""SELECT kind,game,at FROM events WHERE profile=?
                                         ORDER BY id DESC LIMIT 100""", (profile,))
                    data = {"events": [dict(row) for row in rows]}
                elif route in ("event", "prompt", "launch"):
                    data = {"ok": True}
                else:
                    data = storage.state(db, profile, self.adaptive)
                if "user" in data:
                    data["accounts"] = ([data["user"]] if data["user"] else []) + [
                        account["name"] for account in storage.other_accounts(db, fresh or token)]
                data.update(result)
            if destination:
                self.send_response(302)
                self.send_header("Location", destination)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()
                return
            self.json(data, token=fresh)
        except ApiError as exc:
            self.json({"error": exc.message}, exc.status)
        except sqlite3.Error:
            self.log_error("Database operation failed on %s", route)
            self.json({"error": "Хранилище недоступно. Попробуй ещё раз."}, 503)

    def auth(self, db, route, profile, token, body, name):
        accounts = storage.other_accounts(db, token)
        others = [account["id"] for account in accounts]
        if route in ("logout", "reset"):
            if route == "reset":
                if body.get("confirm") is not True:
                    raise ApiError("Подтверди полный сброс профиля.")
                db.execute("DELETE FROM profiles WHERE id=?", (profile,))
            return storage.replace_session(db, token, others[0] if others else None, others)

        if name:
            others.insert(0, profile)
        if route == "switch":
            target = next((a["id"] for a in accounts if a["name"] == body.get("name")), None)
            if target is None:
                raise ApiError("Этот аккаунт не подключён в этом браузере.", 403)
        else:
            nickname, password = credentials(body)
            existing = db.execute("SELECT * FROM profiles WHERE name=? COLLATE NOCASE", (nickname,)).fetchone()
            if route == "register":
                if existing:
                    raise ApiError("Такой ник уже занят.", 409)
                # Only a guest can be upgraded. Adding an account starts a clean profile.
                target = db.execute("INSERT INTO profiles DEFAULT VALUES").lastrowid if name else profile
                salt = os.urandom(16)
                db.execute("UPDATE profiles SET name=?, salt=?, password_hash=? WHERE id=?",
                           (nickname, salt, storage.digest(password, salt), target))
            else:
                if not existing or not hmac.compare_digest(storage.digest(password, existing["salt"]),
                                                            existing["password_hash"]):
                    raise ApiError("Проверь ник и пароль.", 401)
                target = existing["id"]
                if not name:
                    storage.migrate_guest(db, profile, target)
        storage.event(db, target, route)
        return storage.replace_session(db, token, target, others)

    def mutate(self, db, route, profile, body):
        if route == "preferences":
            genres = body.get("genres")
            if not isinstance(genres, list) or len(genres)>len(GENRES) or any(g not in GENRES for g in genres):
                raise ApiError("Выбери жанры из списка.")
            genres = list(dict.fromkeys(genres))
            user = db.execute("SELECT genres,browser_only FROM profiles WHERE id=?", (profile,)).fetchone()
            browser = False
            if not isinstance(browser, bool):
                raise ApiError("Проверь фильтр платформы.")
            if set(json.loads(user["genres"])) != set(genres) or browser != user["browser_only"]:
                db.execute("UPDATE profiles SET current_game=NULL WHERE id=?", (profile,))
            if browser != user["browser_only"]:
                db.execute("UPDATE profiles SET trend_game=NULL WHERE id=?", (profile,))
            db.execute("UPDATE profiles SET genres=?,browser_only=?,configured=1 WHERE id=?",
                       (json.dumps(genres),browser,profile))
            storage.event(db, profile, "preferences", detail=json.dumps(genres, ensure_ascii=False))
        elif route == "trend-shown":
            storage.show_trend(db, profile, game_id(body), self.adaptive)
        elif route == "period":
            period = body.get("period")
            if period not in ("day","week"):
                raise ApiError("Неизвестный период.")
            db.execute("UPDATE profiles SET trend_game=NULL,trend_period=? WHERE id=? AND trend_period<>?",
                       (period,profile,period))
        elif route == "react":
            game, kind = game_id(body), body.get("kind")
            lane = body.get("lane","feed")
            if kind not in ("skip","like") or lane not in ("feed","trend"):
                raise ApiError("Неизвестная реакция.")
            prior = db.execute("SELECT kind FROM reactions WHERE profile=? AND game=?", (profile,game)).fetchone()
            if lane == "trend":
                valid = storage.show_trend(db, profile, game, self.adaptive)
            else:
                valid = storage.state(db, profile, self.adaptive)["current"] == game
            if not valid:
                if prior and prior[0] == kind:
                    return {}
                raise ApiError("Карточка уже сменилась. Обнови ленту.", 409)
            # A pass on a previously saved card must never erase the like.
            if prior and prior[0] == "like":
                if kind == "skip":
                    kind = "pass"
            else:
                db.execute("INSERT OR REPLACE INTO reactions(profile,game,kind,lane) VALUES(?,?,?,?)",
                           (profile,game,kind,lane))
            field = "trend_game" if lane=="trend" else "current_game"
            db.execute(f"UPDATE profiles SET {field}=NULL WHERE id=?", (profile,))
            storage.event(db, profile, kind, game, lane)
        elif route == "undo":
            game = game_id(body)
            row = db.execute("SELECT lane FROM reactions WHERE profile=? AND game=?", (profile,game)).fetchone()
            if row:
                field = "trend_game" if row["lane"]=="trend" else "current_game"
                db.execute("DELETE FROM reactions WHERE profile=? AND game=?", (profile,game))
                storage.event(db,profile,"undo",game,row["lane"])
                db.execute(f"UPDATE profiles SET {field}=? WHERE id=?", (game,profile))
        elif route == "remove-like":
            game = game_id(body)
            if db.execute("DELETE FROM reactions WHERE profile=? AND game=? AND kind='like'",(profile,game)).rowcount:
                storage.event(db,profile,"remove-like",game)
        elif route == "revisit":
            snapshot = storage.state(db, profile, self.adaptive)
            if not snapshot["nextRound"]:
                raise ApiError("В колоде ещё есть новые игры.", 409)
            storage.start_round(db,profile,snapshot)
        elif route == "save":
            game, value = game_id(body), body.get("value")
            if not isinstance(value, bool):
                raise ApiError("Укажи состояние закладки.")
            sql = "INSERT OR IGNORE INTO saved VALUES(?,?)" if value else "DELETE FROM saved WHERE profile=? AND game=?"
            if db.execute(sql, (profile,game)).rowcount:
                storage.event(db,profile,"save" if value else "unsave",game)
        elif route == "import":
            ids = body.get("ids")
            if not isinstance(ids,list) or not 1<=len(ids)<=2000 or any(not isinstance(i,str) or not re.fullmatch(r"\d{1,12}", i) for i in ids):
                raise ApiError("Укажи от 1 до 2000 Steam App ID.")
            added = known = 0
            for ident in set(ids):
                key = "steam-"+ident
                if key in BY_ID:
                    known += 1
                    if db.execute("INSERT OR IGNORE INTO owned VALUES(?,?)",(profile,key)).rowcount:
                        added += 1
                        storage.event(db,profile,"import",key)
            return {"imported":added,"matched":known,"unmatched":len(set(ids))-known}
        elif route == "prompt":
            if db.execute("UPDATE profiles SET prompt_seen=1 WHERE id=? AND prompt_seen=0",(profile,)).rowcount:
                storage.event(db,profile,"signup_prompt")
        elif route == "event":
            kind = body.get("kind")
            if kind not in ("details","store_open","launch_click","visit"):
                raise ApiError("Неизвестное событие.")
            storage.event(db,profile,kind,None if kind=="visit" else game_id(body))
        else:
            raise ApiError("Маршрут не найден.",404)
        return {}


def main():
    parser = argparse.ArgumentParser(description="Playdeck")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--steam", action="store_true", help="200 Steam games in English")
    parser.add_argument("--ranker", choices=("game_bandit", "adaptive", "bandit_plus"), default="game_bandit")
    parser.add_argument("--beta", type=float, default=BETA, choices=[BETA],
                        help="Playdeck Duo uses game_bandit with exploration disabled")
    parser.add_argument("--open", action="store_true", help="Open the app in the default browser")
    args = parser.parse_args()
    preview = args.ranker == "adaptive"
    plus = args.ranker == "bandit_plus"
    if plus and not STEAM:
        parser.error("bandit_plus requires --steam")
    if args.port is None:
        if STEAM:
            args.port = {"game_bandit": 8769, "adaptive": 8770, "bandit_plus": 8771}[args.ranker]
        else:
            args.port = 8768 if preview else 8766
    if preview:
        from backend.adaptive import AdaptiveRanker
        Handler.adaptive = AdaptiveRanker()
        Handler.cookie_name = os.environ.get("PLAYDECK_COOKIE", "pd_duo_adaptive")
        if not STEAM:
            os.environ.setdefault("PLAYDECK_DB", str(storage.DEFAULT_DB.with_name("adaptive.sqlite3")))
    if plus:
        from backend.bandit.plus import BanditPlus
        Handler.adaptive = BanditPlus(ENGINE)
    if STEAM:
        instance = {"game_bandit": "steam", "adaptive": "steam_adaptive", "bandit_plus": "steam_plus"}[args.ranker]
        Handler.cookie_name = os.environ.get("PLAYDECK_COOKIE", f"pd_duo_{instance}")
        os.environ.setdefault("PLAYDECK_DB", str(storage.DEFAULT_DB.with_name(f"{instance}.sqlite3")))
    storage.initialize()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        if not args.open:
            raise
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_port}"
    if preview:
        print(f"adaptive · {Handler.adaptive.encoder} · centroid / multi-max / multi-turns")
    else:
        print(f"{args.ranker} · {ENGINE.info()['encoder']} · beta={args.beta}")
    print(f"Playdeck открыт на {url}\nДля остановки нажми Ctrl+C.", flush=True)
    if args.open:
        threading.Timer(.3, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
