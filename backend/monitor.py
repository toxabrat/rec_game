"""Independent, local Playdeck availability monitor. No access to user profiles."""
import argparse
from collections import deque
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import json
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, time
from urllib.parse import urlsplit

from waitress import serve
from werkzeug.utils import send_file
from werkzeug.wrappers import Request, Response

INTERVAL = 5
STALE = INTERVAL * 3
WINDOWS = (300, 900, 3600)
HERE = Path(__file__).parent


def get(target, path):
    conn_type = HTTPSConnection if target.scheme == "https" else HTTPConnection
    conn = conn_type(target.hostname, target.port, timeout=2)
    start = monotonic()
    try:
        conn.request("GET", path, headers={"Cache-Control": "no-cache"})
        reply = conn.getresponse()
        payload = reply.read(65536)
        return reply.status, payload, round((monotonic()-start)*1000, 2)
    except (OSError, HTTPException):
        return None, b"", None
    finally:
        conn.close()


def probe(target):
    code, html, web_ms = get(target, "/")
    web = code == 200 and b"/app.js" in html and b"Playdeck" in html
    status, payload, api_ms = get(target, "/healthz")
    try:
        data = json.loads(payload)
    except (ValueError, UnicodeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    db = data.get("database")
    if type(db) is not bool:
        db = None
    # A structured SQLite failure means that the API process still answers.
    api = (status == 200 and data.get("ok") is True) or (
        status == 503 and data.get("ok") is False and db is False)
    if not api:
        db = None
    good = web and api and db is True
    return dict(at=int(time()), status="ok" if good else "partial" if web or api else "down",
                web=web, api=api, db=db, web_ms=web_ms, api_ms=api_ms,
                db_ms=data.get("db_ms") if db else None, uptime=data.get("uptime") if api else None)


class Monitor:
    def __init__(self, target):
        self.target = target
        self.history = deque(maxlen=WINDOWS[-1]//INTERVAL + 1)
        self.lock = Lock()

    def run(self, stop):
        while not stop.is_set():
            start = monotonic()
            sample = probe(self.target)
            with self.lock:
                self.history.append(sample)
            stop.wait(max(.1, INTERVAL-(monotonic()-start)))

    def snapshot(self, window):
        now = int(time())
        with self.lock:
            rows = [r for r in self.history if now-window < r["at"] <= now]
        last = rows[-1] if rows and now-rows[-1]["at"] < STALE else None
        # Each column shows the worst observed status. Missing samples stay gray.
        columns = [None]*60
        events = []
        previous = None
        for row in rows:
            i = 59 - (now-row["at"]) * 60 // window
            if columns[i] is None:
                columns[i] = {"checks": 0, "failed": 0, "status": "ok"}
            col = columns[i]
            col["checks"] += 1
            if row["status"] != "ok":
                col["failed"] += 1
                if col["status"] != "down":
                    col["status"] = row["status"]
            state = (row["web"], row["api"], row["db"])
            if previous and row["at"] - previous["at"] >= STALE:
                events.append({"at": previous["at"]+INTERVAL, "status": "gap"})
                previous = None
            if previous and state != previous["state"] or not previous and row["status"] != "ok":
                events.append(dict(at=row["at"], status=row["status"], web=state[0], api=state[1], db=state[2]))
            previous = dict(at=row["at"], state=state)
        return dict(now=now, latest=last, window=window, interval=INTERVAL, checks=len(rows),
                    passed=sum(r["status"]=="ok" for r in rows), columns=columns, events=events[-4:][::-1])

    @Request.application
    def app(self, request):
        if request.method not in ("GET", "HEAD"):
            return Response(status=405)
        if request.path == "/":
            response = send_file(HERE/"monitor.html", request.environ, conditional=False)
        elif request.path == "/inter.ttf":
            return send_file(HERE.parent/"web/assets/inter.ttf", request.environ, max_age=86400)
        elif request.path == "/status.json":
            window = request.args.get("window", 300, type=int)
            if window not in WINDOWS:
                return Response(status=400)
            response = Response(json.dumps(self.snapshot(window)), mimetype="application/json")
        else:
            return Response(status=404)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = ("default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                                       "script-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="http://127.0.0.1:8771")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9071)
    args = parser.parse_args()
    target = urlsplit(args.target)
    if (target.scheme not in {"http", "https"} or not target.hostname or target.username
            or target.path not in ("", "/") or target.query or target.fragment):
        parser.error("--target must be the HTTP(S) origin of the Playdeck website")
    monitor = Monitor(target)
    stop = Event()
    thread = Thread(target=monitor.run, args=(stop,), daemon=True)
    thread.start()
    try:
        print(f"Playdeck · http://{args.host}:{args.port}/ → {args.target}", flush=True)
        serve(monitor.app, host=args.host, port=args.port, threads=2, expose_tracebacks=False)
    finally:
        stop.set()
        thread.join(timeout=5)


if __name__ == "__main__":
    main()
