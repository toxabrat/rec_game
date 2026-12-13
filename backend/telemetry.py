"""Aggregate metrics for one API process. No request bodies or user identifiers."""
from collections import deque
from contextvars import ContextVar
from math import ceil
import sqlite3
from threading import Lock
from time import perf_counter, process_time

import psutil

WINDOWS = (300, 900, 3600)
rank_times = ContextVar("rank_times", default=None)


def timed_rank(fn, *args, **kwargs):
    times = rank_times.get()
    if times is None:
        return fn(*args, **kwargs)
    start = perf_counter()
    result = fn(*args, **kwargs)
    times.append(perf_counter() - start)
    return result


def percentile_ms(values):
    if not values:
        return None
    return round(sorted(values)[ceil(.95 * len(values)) - 1] * 1000, 3)


class LiveStats:
    def __init__(self):
        self.lock = Lock()
        self.requests = deque(maxlen=60000)
        self.since = perf_counter()
        self.process = psutil.Process()
        self.snapshot_lock = Lock()
        self.cached = None

    def record(self, status, duration, ranks):
        with self.lock:
            if len(self.requests) == self.requests.maxlen:
                self.since = self.requests[0][0]
            self.requests.append((perf_counter(), status, duration, ranks))

    def windows(self):
        with self.lock:
            now = perf_counter()
            while self.requests and self.requests[0][0] <= now - WINDOWS[-1]:
                self.requests.popleft()
            rows = list(self.requests)
            age = max(.001, now - self.since)
        result = {}
        for window in (5, *WINDOWS):
            within = [row for row in rows if row[0] > now - window]
            ranks = [t for row in within for t in row[3]]
            seconds = min(age, window)
            result[str(window)] = dict(
                seconds=round(seconds, 1), requests=len(within),
                rps=round(len(within) / seconds, 4),
                errors=sum(row[1] >= 500 for row in within),
                client_errors=sum(400 <= row[1] < 500 for row in within),
                api_p95=percentile_ms([row[2] for row in within]),
                rankings=len(ranks), rank_p95=percentile_ms(ranks))
        return result

    def snapshot(self, engine, adaptive, read_feed):
        # Multiple dashboards must not trigger concurrent probes or SQL scans.
        with self.snapshot_lock:
            now = perf_counter()
            if self.cached and now - self.cached["clock"] < 2:
                return self.cached
            try:
                rss = round(self.process.memory_info().rss / 2**20, 1)
            except (psutil.Error, OSError):
                rss = None
            try:
                totals = read_feed(WINDOWS)
            except sqlite3.Error:
                totals = {}
            info = (adaptive or engine).info()
            self.cached = dict(
                clock=now, cpu=process_time(), rss=rss, started=self.process.create_time(),
                windows=self.windows(), feed=totals, games=len(engine.ids),
                catalog=engine.info().get("catalog", "yandex"), method=info["method"],
                probe_ms=probe_rank(engine, adaptive))
            return self.cached


def probe_rank(engine, adaptive):
    """Fixed in-memory request, with no writes, impressions or request metrics."""
    history = {key: ("like" if i % 2 else "skip") for i, key in enumerate(engine.ids[:6])}
    pool = set(engine.ids) - history.keys()
    start = perf_counter()
    try:
        if adaptive is None:
            feed = engine.rank([], history, (), pool)
        else:
            feed, _ = adaptive.rank([], history, pool, answered=len(history), recent=list(history)[:2])
        elapsed = perf_counter() - start
        if feed and feed[0] in pool:
            return round(elapsed * 1000, 3)
    except Exception:
        # A broken model is itself a measurement. Keep exposing HTTP and DB data.
        pass
    return None
