"""Local-only HTTP experiment. Run with python -m experiments.bench_http."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, closing
from http.client import HTTPConnection
from pathlib import Path
from statistics import mean
from threading import Barrier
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

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def local_server(ranker):
    # A fresh WAL database for each mode, even when PLAYDECK_DB was set.
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, "-B", "-u", "server.py", "--steam", "--ranker", ranker,
               "--port", "0", "--metrics"]
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True,
                                env={**os.environ, "PLAYDECK_DB": str(Path(tmp)/"test.sqlite3")})
        try:
            lines = proc.stdout.readline() + proc.stdout.readline()
            match = re.search(r"http://127\.0\.0\.1:(\d+)", lines)
            if not match:
                raise RuntimeError("Test server failed to start")
            yield int(match[1])
        finally:
            proc.terminate()
            proc.wait()


class Guest:
    def __init__(self, port, index, mode):
        self.port, self.index, self.mode = port, index, mode
        self.cookie, self.received, self.seen = "", 0, set()
        state = self.api("state")
        assert len(state["catalog"]) == 200 and not state["reactions"]
        self.api("preferences", {"genres": [[], ["Racing"], ["Puzzle"], ["Adventure"]][index%4]})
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


def measure(port, mode, users, steps, paced):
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

    with ThreadPoolExecutor(users) as pool:
        futures = [pool.submit(client, g) for g in guests]
        start = perf_counter()
        gate.wait()
        cases = [f.result() for f in futures]
        duration = perf_counter()-start
    rows = [r for case,_ in cases for r in case]
    times = sorted(x for x,_ in rows)
    errors = Counter(err for _,err in cases if err)
    return dict(mode=mode, users=users, paced=paced, target=steps*users, complete=len(rows),
                errors=errors, aborted=steps*users-len(rows)-sum(errors.values()),
                seconds=round(duration, 3), swipes_s=round(len(rows)/duration, 2),
                p95_ms=round(times[math.ceil(.95*len(times))-1], 2) if times else None,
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
    rows = []
    for mode in (["swipe"] if args.sweep else ["react", "swipe"]):
        with local_server(args.ranker) as port:
            cases = [(1, 50, False), (20, 20, False), (50, 16, False)]
            if args.sweep:
                sizes = (20, 30, 40, 50, 80)
                cases = [(n, 20, False) for order in (sizes, reversed(sizes), sizes) for n in order]
            elif mode == "swipe":
                cases.append((100, 10, True))
            for case in cases:
                row = measure(port, mode, *case)
                print(row, flush=True)
                rows.append(row)
    report = dict(platform=platform.platform(), python=platform.python_version(), ranker=args.ranker,
                  catalog="steam200", workers=6, rows=rows)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2)+"\n")
    if any(row["target"] != row["complete"] for row in rows):
        raise SystemExit("Some HTTP sessions failed, see the results file")


if __name__ == "__main__":
    main()
