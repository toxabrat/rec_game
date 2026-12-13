#!/usr/bin/env python3
"""Playdeck local application. Run with .venv/bin/python server.py --beta 0 --open."""
import argparse
import hmac
import json
import logging
import os
import re
import sqlite3
import sys
import threading
import webbrowser
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

# Keep the original python3 server.py launcher usable after adding NumPy.
if __name__ == "__main__" and sys.prefix == sys.base_prefix:
    local_python = Path(__file__).resolve().parent / ".venv" / "bin" / "python"
    if local_python.is_file() and Path(sys.executable) != local_python:
        os.execv(str(local_python), [str(local_python), *sys.argv])

# The catalog and its feature cache are loaded once, at import time.
if __name__ == "__main__" and "--steam" in sys.argv[1:]:
    os.environ["PLAYDECK_CATALOG"] = "steam"

from prometheus_client import CollectorRegistry, Histogram, generate_latest, CONTENT_TYPE_LATEST
from waitress import create_server
from werkzeug.exceptions import HTTPException
from werkzeug.utils import send_file
from werkzeug.wrappers import Request, Response

from backend import steam_library, storage
from backend.telemetry import LiveStats, rank_times
from backend.bandit.inputs import STEAM
from backend.bandit.fusion import production_model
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


_DEFAULT_RANKER = object()


class Application:
    """One WSGI application per catalog. No per-request state on this object."""

    def __init__(self, adaptive=_DEFAULT_RANKER, cookie_name=SESSION_COOKIE, *, secure=False, metrics=False):
        self.adaptive = production_model(ENGINE) if adaptive is _DEFAULT_RANKER else adaptive
        self.cookie_name = cookie_name
        self.secure = secure
        self.started = perf_counter()
        self.writer = threading.Lock()
        self.metrics = metrics
        self.live = LiveStats() if metrics else None
        self.registry = CollectorRegistry()
        self.rank_timer = Histogram("playdeck_rank_seconds", "Personal feed ranking", registry=self.registry,
                                    buckets=(.00025,.0005,.001,.002,.005,.01,.025,.05,.1,.25,.5,1))
        self.timer = Histogram("playdeck_request_seconds", "HTTP handling, excluding transfer",
                               ["operation", "status"], registry=self.registry,
                               buckets=(.005,.01,.025,.05,.1,.2,.3,.5,1,2,5))

    def __call__(self, environ, start_response):
        request = Request(environ)
        ranks = []
        token = rank_times.set(ranks) if self.metrics and request.path.startswith("/api/") else None
        start = perf_counter()
        try:
            response = self.dispatch(request)
        except ApiError as exc:
            response = self.json({"error": exc.message}, exc.status)
        except HTTPException as exc:
            response = self.json({"error": exc.name}, exc.code)
        except sqlite3.Error:
            logging.exception("Storage request failed")
            response = self.json({"error": "Хранилище недоступно. Попробуй ещё раз."}, 503)
        except Exception:
            logging.exception("Request failed")
            response = self.json({"error": "Не удалось выполнить запрос."}, 500)
        finally:
            if token is not None:
                rank_times.reset(token)
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if token is not None:
            operation = request.path[5:]
            if operation not in {"swipe", "state", "card", "react", "login", "register"}:
                operation = "other"
            elapsed = perf_counter() - start
            self.timer.labels(operation, str(response.status_code)).observe(elapsed)
            for duration in ranks:
                self.rank_timer.observe(duration)
            self.live.record(response.status_code, elapsed, ranks)
        return response(environ, start_response)

    def json(self, data, status=200, token=None):
        response = Response(json.dumps(data, ensure_ascii=False, separators=(",", ":")),
                            status=status, content_type="application/json; charset=utf-8")
        if token:
            response.set_cookie(self.cookie_name, token, max_age=15552000, httponly=True,
                                secure=self.secure, samesite="Strict")
        return response

    def dispatch(self, req):
        path = req.path
        if req.method in ("GET", "HEAD"):
            if path == "/healthz":
                # Probe actual storage without creating sessions, events or a missing DB.
                result = {"uptime": int(perf_counter() - self.started)}
                start = perf_counter()
                try:
                    storage.check_ready()
                except sqlite3.Error:
                    return self.json({**result, "ok": False, "database": False}, 503)
                return self.json({**result, "ok": True, "database": True,
                                  "db_ms": round(1000 * (perf_counter() - start), 2)})
            if path in ("/metrics", "/metrics/live"):
                if not self.metrics:
                    raise ApiError("Маршрут не найден.", 404)
                if path == "/metrics/live":
                    return self.json(self.live.snapshot(ENGINE, self.adaptive))
                return Response(generate_latest(self.registry), content_type=CONTENT_TYPE_LATEST)
            if path == "/api/model":
                return self.json((self.adaptive or ENGINE).info())
            if path == "/api/trends":
                period = req.args.get("period", "week")
                if period not in ("day", "week"):
                    raise ApiError("Неизвестный период.", 400)
                with closing(storage.readonly()) as db:
                    return self.json({"period": period, "demo": not STEAM, "items": trends(period, db)})
            if path in ("/api/state", "/api/history"):
                return self.api(req, path[5:], {})
            if path.startswith("/play/"):
                return self.launch(req, BY_ID[game_id({"game": path[6:]})])
            if path.startswith("/api/"):
                raise ApiError("Маршрут не найден.", 404)
            file = (WEB / (path.lstrip("/") or "index.html")).resolve()
            if WEB not in file.parents or not file.is_file():
                raise ApiError("Страница не найдена.", 404)
            return send_file(file, req.environ, max_age=86400 if path.startswith("/assets/") else 0)
        if req.method != "POST" or not path.startswith("/api/"):
            raise ApiError("Недопустимый метод.", 405)
        origin = req.headers.get("Origin")
        if origin and urlsplit(origin).netloc != req.headers.get("Host"):
            raise ApiError("Запрос с другого сайта.", 403)
        if req.mimetype != "application/json":
            raise ApiError("Ожидается JSON.", 415)
        if not 0 < (req.content_length or 0) <= 65000:
            raise ApiError("Слишком большой запрос.", 413)
        body = req.get_json(silent=True)
        if not isinstance(body, dict):
            raise ApiError("Некорректный JSON.")
        return self.api(req, path[5:], body)

    @staticmethod
    def session_row(db, token, body):
        row = db.execute("""SELECT s.profile,p.name FROM sessions s JOIN profiles p ON p.id=s.profile
                            WHERE s.token=?""", (token,)).fetchone()
        if row and "activeUser" in body and body["activeUser"] != row["name"]:
            raise ApiError("Аккаунт сменился в другой вкладке. Обнови страницу.", 409)
        return row

    @contextmanager
    def write_transaction(self, db):
        # SQLite allows a single writer. Queue Waitress threads here instead of
        # making each connection retry BEGIN IMMEDIATE with increasing delays.
        with self.writer, db:
            db.execute("BEGIN IMMEDIATE")
            yield

    def launch(self, req, game):
        # The request can select the store, never supply a destination URL.
        force_store = game["store"] == "steam" and req.args.get("dest") == "store"
        url = game["url"] if force_store else game["launch_url"]
        response = Response(status=302, headers={"Location": url})
        token = req.cookies.get(self.cookie_name)
        if req.method == "HEAD" or not token:
            return response
        source = req.args.get("from", "feed")
        if source not in ("feed", "collection", "trend", "baseline"):
            source = "other"
        kind = "launch_click"
        if game["store"] == "steam":
            kind = "community_open" if game["steam_community"] and not force_store else "store_open"
        # Copied links and stale sessions can still open public catalog pages.
        try:
            with closing(storage.connect()) as db, self.write_transaction(db):
                row = self.session_row(db, token, {})
                if row:
                    storage.event(db, row["profile"], kind, game["id"], source)
        except sqlite3.Error:
            logging.exception("Could not record outbound transition")
        return response

    def api(self, req, route, body):
        token = req.cookies.get(self.cookie_name, "")
        fresh = None
        result = {}
        if STEAM and route == "import" and "steamId" in body:
            # Authorize before contacting Steam, then recheck after I/O outside the write lock.
            with closing(storage.readonly()) as db:
                row = db.execute("""SELECT p.name FROM sessions s JOIN profiles p ON p.id=s.profile
                                   WHERE s.token=?""", (token,)).fetchone()
            if not row or not row[0] or row[0] != body.get("activeUser"):
                raise ApiError("Войди в профиль Playdeck.", 401)
            try:
                apps = steam_library.owned_apps(body["steamId"])
            except steam_library.LibraryError as error:
                raise ApiError(str(error)) from None
            matched = [app for app in apps if "steam-"+app in BY_ID]
            if not matched:
                raise ApiError("В библиотеке нет игр из каталога Playdeck.")
            body = {**body, "ids": matched}
            result["outside"] = len(apps) - len(matched)
        with closing(storage.connect()) as db, db:
            read = route in ("state", "history", "card")
            if read:
                db.execute("BEGIN")
            with nullcontext() if read else self.write_transaction(db):
                row = self.session_row(db, token, body)
                if row:
                    profile = row["profile"]
                elif route == "state" and req.method == "GET":
                    db.commit()
                    with self.write_transaction(db):
                        profile, fresh = storage.guest(db)
                else:
                    raise ApiError("Сессия истекла. Обнови страницу.", 401)
                if route in ("register", "login", "switch", "logout", "reset"):
                    profile, fresh = self.auth(db, route, profile, token, body, row["name"])
                elif route == "history":
                    rows = db.execute("""SELECT kind,game,detail,at FROM events WHERE profile=?
                                         ORDER BY id DESC LIMIT 100""", (profile,))
                    return self.json({"events": [dict(row) for row in rows]})
                elif route not in ("state", "card"):
                    result.update(self.mutate(db, "react" if route == "swipe" else route, profile, body))
                    if route in ("event", "prompt"):
                        return self.json({"ok": True})

            # A committed reaction survives a lost connection. A retry or a
            # reload can safely resume at the same pending draw.
            if not read or fresh:
                db.execute("BEGIN")
                current = self.session_row(db, fresh or token, {})
                if not current or current["profile"] != profile:
                    raise ApiError("Сессия изменилась. Обнови страницу.", 409)
            if route in ("card", "swipe"):
                data = self.deal(db, profile, token)
            else:
                data = storage.state(db, profile, self.adaptive)
            data["accounts"] = ([data["user"]] if data["user"] else []) + [
                a["name"] for a in storage.other_accounts(db, fresh or token)]
            data.update(result)
            if route == "state":
                data["supportsSwipe"] = True
            data["steamLookup"] = STEAM and steam_library.enabled()
        if route == "swipe" or req.headers.get("X-Playdeck-Compact") == "1":
            data.pop("catalog", None)
        return self.json(data, token=fresh)

    def deal(self, db, profile, token):
        # Compute on a consistent WAL snapshot without holding the writer.
        # Retry only if this profile changed between ranking and reservation.
        for _ in range(4):
            stamp = storage.draw_stamp(db, profile)
            data = storage.state(db, profile, self.adaptive)
            if data["current"] or not data["configured"] or not data["feed"]:
                return data
            db.commit()
            with self.write_transaction(db):
                row = self.session_row(db, token, {})
                if not row or row["profile"] != profile:
                    raise ApiError("Сессия изменилась. Обнови страницу.", 409)
                if stamp == storage.draw_stamp(db, profile):
                    return storage.reserve_card(db, profile, data, self.adaptive)
            db.execute("BEGIN")
            row = self.session_row(db, token, {})
            if not row or row["profile"] != profile:
                raise ApiError("Сессия изменилась. Обнови страницу.", 409)
        raise ApiError("Карточка уже сменилась. Обнови ленту.", 409)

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
            user = db.execute("SELECT genres,strict_genres FROM profiles WHERE id=?", (profile,)).fetchone()
            strict = body.get("strictGenres", bool(user["strict_genres"]))
            if type(strict) is not bool:
                raise ApiError("Проверь фильтр жанров.")
            strict = bool(genres and strict)
            changed = set(json.loads(user["genres"])) != set(genres) or strict != user["strict_genres"]
            if changed:
                db.execute("UPDATE profiles SET current_game=NULL WHERE id=?", (profile,))
                if strict or user["strict_genres"]:
                    db.execute("UPDATE profiles SET trend_game=NULL WHERE id=?", (profile,))
            db.execute("UPDATE profiles SET genres=?,strict_genres=?,configured=1 WHERE id=?",
                       (json.dumps(genres), strict, profile))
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
                valid = db.execute("""SELECT 1 FROM profiles WHERE id=? AND current_game=?
                                    AND NOT EXISTS (SELECT 1 FROM owned WHERE profile=? AND game=?)""",
                                   (profile,game,profile,game)).fetchone()
            if not valid:
                if prior and prior[0] == kind:
                    return {}
                raise ApiError("Карточка уже сменилась. Обнови ленту.", 409)
            # A pass on a previously saved card must never erase the like.
            if prior and prior[0] == "like":
                if kind == "skip":
                    kind = "pass"
            else:
                db.execute("""INSERT OR REPLACE INTO reactions(profile,game,kind,lane,liked_at)
                            VALUES(?,?,?,?,CASE WHEN ?='like' THEN strftime('%Y-%m-%dT%H:%M:%fZ','now') END)""",
                           (profile,game,kind,lane,kind))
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
            for ident in dict.fromkeys(ids):
                key = "steam-"+ident
                if key in BY_ID:
                    known += 1
                    if db.execute("INSERT OR IGNORE INTO owned VALUES(?,?)",(profile,key)).rowcount:
                        added += 1
                        # Imported games seed the model but never vote in public trends.
                        db.execute("""INSERT OR IGNORE INTO reactions(profile,game,kind,lane)
                                   VALUES(?,?,'like','import')""", (profile,key))
                        storage.event(db,profile,"import",key)
            if added:
                db.execute("UPDATE profiles SET current_game=NULL WHERE id=?", (profile,))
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
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--secure-cookie", action="store_true",
                        default=os.environ.get("PLAYDECK_SECURE_COOKIE") == "1",
                        help="HTTPS deployments only")
    parser.add_argument("--metrics", action="store_true", help="Internal metrics at /metrics and /metrics/live")
    parser.add_argument("--steam", action="store_true", help="200 Steam games in English")
    parser.add_argument("--ranker", choices=("game_bandit", "adaptive", "bandit_plus", "fusion"), default="bandit_plus",
                        help="Default bandit_plus combines Game Bandit, tags, BGE and SigLIP 2")
    parser.add_argument("--fusion-share", type=float, help="Fusion share in [0,1], default .40")
    for channel in ("text", "genre", "visual"):
        parser.add_argument(f"--{channel}-weight", type=float, help=f"Relative {channel} weight in fusion")
    parser.add_argument("--first-shot", action="store_true", help="Use one frame per game in fusion")
    parser.add_argument("--beta", type=float, default=BETA, choices=[BETA],
                        help="Disable the kernel uncertainty bonus. Diversity reranking is independent.")
    parser.add_argument("--open", action="store_true", help="Open the app in the default browser")
    args = parser.parse_args()
    if not 1 <= args.threads <= 64:
        parser.error("--threads must be between 1 and 64")
    preview = args.ranker == "adaptive"
    plus = args.ranker == "bandit_plus"
    fusion = args.ranker == "fusion"
    weights = (args.text_weight, args.genre_weight, args.visual_weight)
    if not fusion and (args.first_shot or args.fusion_share is not None or any(w is not None for w in weights)):
        parser.error("Fusion parameters require --ranker fusion")
    app = Application(adaptive=production_model(ENGINE) if plus else None,
                      secure=args.secure_cookie, metrics=args.metrics)
    if args.port is None:
        if fusion:
            args.port = 8773 if STEAM else 8772
        elif STEAM:
            args.port = {"game_bandit": 8769, "adaptive": 8770, "bandit_plus": 8771}[args.ranker]
        else:
            args.port = 8768 if preview else 8766
    if preview:
        from backend.adaptive import AdaptiveRanker
        app.adaptive = AdaptiveRanker()
        app.cookie_name = os.environ.get("PLAYDECK_COOKIE", "pd_duo_adaptive")
        if not STEAM:
            os.environ.setdefault("PLAYDECK_DB", str(storage.DEFAULT_DB.with_name("adaptive.sqlite3")))
    if fusion:
        from backend.bandit.fusion import BLEND, SHARE, Weights, FusionDeck
        share = SHARE if args.fusion_share is None else args.fusion_share
        defaults = Weights() if share == 1 else BLEND
        try:
            chosen = Weights(*(default if w is None else w for w, default in
                               zip(weights, (defaults.text, defaults.genre, defaults.visual))))
            app.adaptive = FusionDeck(ENGINE, chosen, share, first=args.first_shot)
        except (ValueError, FileNotFoundError) as err:
            parser.error(str(err))
    if STEAM or fusion:
        if fusion:
            instance = "steam_fusion" if STEAM else "yandex_fusion"
        else:
            instance = {"game_bandit": "steam", "adaptive": "steam_adaptive", "bandit_plus": "steam_plus"}[args.ranker]
        app.cookie_name = os.environ.get("PLAYDECK_COOKIE", f"pd_duo_{instance}")
        os.environ.setdefault("PLAYDECK_DB", str(storage.DEFAULT_DB.with_name(f"{instance}.sqlite3")))
    storage.initialize()

    def listen(port):
        return create_server(app, host=args.host, port=port, threads=args.threads,
                             max_request_body_size=65536, max_request_header_size=16384,
                             expose_tracebacks=False, ident="Playdeck")
    try:
        server = listen(args.port)
    except OSError:
        if not args.open:
            raise
        server = listen(0)
    url = f"http://{args.host}:{server.effective_port}"
    if preview:
        print(f"adaptive · {app.adaptive.encoder} · centroid / multi-max / multi-turns")
    elif plus or fusion:
        info = app.adaptive.info()
        print(f"{info['method']} · {info['catalog']} · {info['encoder']} + {info['visual_encoder']} · "
              f"share={info['fusion_share']} · beta={args.beta}")
    else:
        print(f"{args.ranker} · {ENGINE.info()['encoder']} · beta={args.beta}")
    print(f"Playdeck открыт на {url}\nДля остановки нажми Ctrl+C.", flush=True)
    if args.open:
        threading.Timer(.3, webbrowser.open, args=(url,)).start()
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()


if __name__ == "__main__":
    main()
