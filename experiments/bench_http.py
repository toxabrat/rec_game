"""Local-only HTTP experiment. Run with python -m experiments.bench_http."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, closing
from http.client import HTTPConnection
from pathlib import Path
from statistics import mean
from threading import Barrier, Event, Thread
from time import perf_counter, sleep
import argparse
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import tempfile

import psutil  # Only the benchmark client needs psutil.

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def local_server(ranker, catalog):
    # A fresh WAL database for each mode, even when PLAYDECK_DB was set.
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, "-B", "-u", "server.py", "--host", "127.0.0.1", "--ranker", ranker,
               "--port", "0", "--metrics"]
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True,
                                env={**os.environ, "PLAYDECK_DB": str(Path(tmp)/"test.sqlite3"),
                                     "PLAYDECK_CATALOG": catalog, "PLAYDECK_SECURE_COOKIE": "0"})
        try:
            lines = proc.stdout.readline() + proc.stdout.readline()
            match = re.search(r"http://127\.0\.0\.1:(\d+)", lines)
            if not match:
                raise RuntimeError("Test server failed to start")
            port = int(match[1])
            with closing(HTTPConnection("127.0.0.1", port, timeout=5)) as conn:
                conn.request("GET", "/api/model")
                info = json.loads(conn.getresponse().read())
            assert info["catalog"] == catalog and info["method"] == ranker
            assert info["weights"]["visual"] > 0 and info["fusion_share"] > 0
            yield port, psutil.Process(proc.pid), info
        finally:
            proc.terminate()
            proc.wait()


class Guest:
    def __init__(self, port, index, mode):
        self.port, self.index, self.mode = port, index, mode
        self.cookie, self.received, self.seen = "", 0, set()
        state = self.api("state")
        steam = state["recommendation"]["catalog"] == "steam"
        assert len(state["catalog"]) == (200 if steam else 42) and not state["reactions"]
        genres = ["Racing", "Puzzle", "Adventure"] if steam else ["Гонки", "Головоломки", "Стратегии"]
        self.api("preferences", {"genres": [[], *[[g] for g in genres]][index % 4]})
        self.game = self.api("card", {})["current"]

    def api(self, path, payload=None):
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=15)) as conn:
            data = json.dumps(payload) if payload is not None else None
            conn.request("POST" if data else "GET", "/api/"+path, data,
                         {"Cookie": self.cookie, "Content-Type": "application/json"})
            response = conn.getresponse()
            body = response.read()
            self.received += len(body)
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}")
            if response.getheader("Set-Cookie"):
                self.cookie = response.getheader("Set-Cookie").split(";")[0]
            return json.loads(body)

    def swipe(self):
        before, game = self.received, self.game
        kind = "like" if (len(self.seen)+self.index)%3 == 0 else "skip"
        data = self.api(self.mode, {"game": game, "lane": "feed", "kind": kind, "activeUser": None})
        assert data["reactions"][game] == kind
        if self.mode == "react":
            assert data["current"] is None
            data = self.api("card", {})
        else:
            assert "catalog" not in data
        self.seen.add(game)
        self.game = data["current"]
        assert self.game and self.game not in self.seen and len(data["reactions"]) == len(self.seen)
        return self.received-before


def measure(port, process, mode, users, steps, paced):
    guests = [Guest(port, i, mode) for i in range(users)]
    for guest in guests:
        guest.swipe()
    gate = Barrier(users+1)

    def client(guest):
        rng = random.Random(926 + guest.index)
        samples = []
        gate.wait()
        if paced:
            sleep(rng.uniform(0, 3))
        for i in range(steps):
            start = perf_counter()
            try:
                size = guest.swipe()
            except Exception as exc:
                return samples, (type(exc).__name__ + " " + str(exc))[:70]
            elapsed = perf_counter()-start
            samples.append((elapsed*1000, size))
            if paced and i+1 < steps:
                sleep(max(0, rng.uniform(1.5, 4.5)-elapsed))
        return samples, None

    # Measure only the server process, excluding the clients and warm-up.
    stop = Event()
    rss = []

    def sample():
        while not stop.wait(.1):
            rss.append(process.memory_info().rss)

    with ThreadPoolExecutor(users) as pool:
        futures = [pool.submit(client, g) for g in guests]
        monitor = Thread(target=sample, daemon=True)
        monitor.start()
        process.cpu_percent()
        start = perf_counter()
        try:
            gate.wait()
            cases = [f.result() for f in futures]
            duration = perf_counter()-start
            cpu = process.cpu_percent()
            rss.append(process.memory_info().rss)
        finally:
            stop.set()
            monitor.join()
    rows = [r for case,_ in cases for r in case]
    times = sorted(x for x,_ in rows)
    errors = Counter(err for _,err in cases if err)
    return dict(mode=mode, users=users, paced=paced, target=steps*users, complete=len(rows),
                errors=errors, aborted=steps*users-len(rows)-sum(errors.values()),
                seconds=round(duration, 3), swipes_s=round(len(rows)/duration, 2),
                cpu_pct=cpu, rss_max_MiB=round(max(rss)/2**20, 1),
                **{f"p{q}_ms": round(times[math.ceil(q*len(times)/100)-1], 2) if times else None
                   for q in (50, 95, 99)},
                response_KiB=round(mean(size for _,size in rows)/1024, 2) if rows else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ranker", choices=["bandit_plus", "fusion"], default="bandit_plus")
    parser.add_argument("--sweep", action="store_true", help="Repeat the single-call stress test three times")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is None:
        filename = "sweep" if args.sweep else "http"
        suffix = "-fusion" if args.ranker == "fusion" else ""
        args.out = ROOT/"reports/measurements"/(filename+suffix+".json")
    rows, configs = [], {}
    for catalog in ("yandex", "steam"):
        for mode in (["swipe"] if args.sweep else ["react", "swipe"]):
            with local_server(args.ranker, catalog) as (port, process, info):
                configs[catalog] = info
                cases = [(1, 25, False), (20, 20, False), (50, 16, False)]
                if args.sweep:
                    sizes = (10, 20, 30, 40, 50, 80)
                    cases = [(n, 20, False) for order in (sizes, reversed(sizes), sizes) for n in order]
                elif mode == "swipe":
                    cases.append((100, 10, True))
                for case in cases:
                    row = dict(catalog=catalog, **measure(port, process, mode, *case))
                    print(catalog, mode, *case, row["complete"], row["swipes_s"],
                          row["p95_ms"], row["cpu_pct"], row["rss_max_MiB"], row["errors"], flush=True)
                    rows.append(row)
    report = dict(platform=platform.platform(), python=platform.python_version(), ranker=args.ranker,
                  configs=configs, workers=6, cores=psutil.cpu_count(),
                  ram_GiB=round(psutil.virtual_memory().total/2**30, 2), rows=rows)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2)+"\n")
    if any(row["target"] != row["complete"] for row in rows):
        raise SystemExit("Some HTTP sessions failed, see the results file")


if __name__ == "__main__":
    main()
