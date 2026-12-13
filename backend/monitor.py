"""Independent, local Playdeck availability monitor. No access to user profiles."""
import argparse
from collections import deque
from functools import lru_cache
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import json
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, time
from urllib.parse import urlsplit

from waitress import serve
from werkzeug.utils import send_file
from werkzeug.wrappers import Request, Response

from .telemetry import WINDOWS

INTERVAL = 5
STALE = INTERVAL * 3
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


@lru_cache(maxsize=4)
def offline_quality(catalog, method, games):
    """Only show the saved reference experiment matching this deployment."""
    try:
        data = json.loads((HERE.parent/"reports/measurements/catalog.json").read_text())[catalog]
        if data["catalog_size"] != games or data["ranker"] != method:
            return None
        test = data["quality"][-1]
        return dict(profiles=len(test["profiles"]), candidates=test["candidates"],
                    model=test["current"], baseline=test["fixed"])
    except (OSError, ValueError, IndexError, KeyError, TypeError):
        return None


def collect(target, previous, row):
    code, payload, _ = get(target, "/metrics/live")
    if code != 200:
        return
    try:
        stats = json.loads(payload)
        if not isinstance(stats, dict) or not isinstance(stats.get("windows"), dict):
            return
        prev = previous.get("stats") if previous else None
        if prev and prev["started"] == stats["started"] and row["at"] - previous["at"] < STALE:
            elapsed = stats["clock"] - prev["clock"]
            if elapsed > 0:
                row["cpu_pct"] = round(100 * (stats["cpu"] - prev["cpu"]) / elapsed, 2)
        row["model"] = stats["probe_ms"] is not None
        row["stats"] = stats
        if not row["model"] and row["status"] == "ok":
            row["status"] = "partial"
    except (TypeError, KeyError, ValueError):
        return


class Monitor:
    def __init__(self, target, metrics_target=None):
        self.metrics_target = metrics_target or target
        self.target = target
        self.history = deque(maxlen=WINDOWS[-1]//INTERVAL + 1)
        self.lock = Lock()

    def run(self, stop):
        while not stop.is_set():
            start = monotonic()
            sample = probe(self.target)
            collect(self.metrics_target, self.history[-1] if self.history else None, sample)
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
        series = []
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
            stats = row.get("stats", {})
            traffic = stats.get("windows", {}).get("5", {})
            series.append(dict(rps=traffic.get("rps"), api_p95=traffic.get("api_p95"),
                               rank_p95=traffic.get("rank_p95"), at=row["at"], api=row["api_ms"] if row["api"] else None,
                               db=row["db_ms"], model=stats.get("probe_ms"),
                               cpu=row.get("cpu_pct"), rss=stats.get("rss")))
            state = (row["web"], row["api"], row["db"], row.get("model"))
            if previous and row["at"] - previous["at"] >= STALE:
                events.append({"at": previous["at"]+INTERVAL, "status": "gap"})
                previous = None
            if previous and state != previous["state"] or not previous and row["status"] != "ok":
                events.append(dict(at=row["at"], status=row["status"], web=state[0], api=state[1], db=state[2], model=state[3]))
            previous = dict(at=row["at"], state=state)
        latest = {k: v for k, v in last.items() if k != "stats"} if last else None
        metrics = None
        if last and last.get("stats"):
            stats = last["stats"]
            metrics = {k: stats.get(k) for k in ("catalog", "method", "games", "rss", "probe_ms")}
            metrics["http"] = stats["windows"].get(str(window))
            metrics["feed"] = stats.get("feed", {}).get(str(window))
            metrics["offline"] = offline_quality(metrics["catalog"], metrics["method"], metrics["games"])
        return dict(now=now, latest=latest, window=window, interval=INTERVAL, checks=len(rows),
                    metrics=metrics, series=series,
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
    parser.add_argument("--metrics-target", help="Private origin of the API, defaults to --target")
    parser.add_argument("--target", default="http://127.0.0.1:8771")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9071)
    args = parser.parse_args()
    target = urlsplit(args.target)
    metrics_target = urlsplit(args.metrics_target or args.target)
    for origin in (target, metrics_target):
        if (origin.scheme not in {"http", "https"} or not origin.hostname or origin.username
                or origin.path not in ("", "/") or origin.query or origin.fragment):
            parser.error("Expected an HTTP(S) origin")
    monitor = Monitor(target, metrics_target)
    stop = Event()
    thread = Thread(target=monitor.run, args=(stop,), daemon=True)
    thread.start()
    try:
        print(f"Playdeck · http://{args.host}:{args.port}/ → {args.target}", flush=True)
        serve(monitor.app, host=args.host, port=args.port, threads=2, expose_tracebacks=False)
    finally:
        stop.set()
        thread.join(timeout=7)


if __name__ == "__main__":
    main()
