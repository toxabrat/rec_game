import json
import os
import tempfile
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from werkzeug.test import Client

from backend import storage
from backend.monitor import Monitor, collect, probe
from backend.telemetry import LiveStats, percentile_ms
from server import Application


class MonitorTest(unittest.TestCase):
    def setUp(self):
        self.target = urlsplit("http://127.0.0.1:8771")
        self.monitor = Monitor(self.target)
        self.client = Client(self.monitor.app)

    def test_outage_and_recovery(self):
        ok = (200, b'<title>Playdeck</title><script src="/app.js"></script>', 1.3)
        ready = (200, b'{"ok":true,"database":true,"uptime":20,"db_ms":0.5}', 1)
        unavailable = (None, b"", None)
        with patch("backend.monitor.time", side_effect=[100, 105, 110]), patch(
            "backend.monitor.get", side_effect=[ok, ready, unavailable, unavailable, ok, ready]
        ):
            for _ in range(3):
                self.monitor.history.append(probe(self.target))
        with patch("backend.monitor.time", return_value=111):
            result = self.client.get("/status.json?window=300").json
            self.assertEqual((result["checks"], result["passed"]), (3, 2))
            self.assertEqual([e["status"] for e in result["events"]], ["ok", "down"])
            self.assertEqual(result["columns"][-2]["status"], "down")
            self.assertIsNone(self.monitor.snapshot(300)["events"][1]["db"])
            self.assertEqual(self.monitor.snapshot(3600)["columns"][-1]["status"], "down")
        with patch("backend.monitor.time", return_value=130):
            self.assertIsNone(self.monitor.snapshot(300)["latest"])
        with patch("backend.monitor.time", return_value=500):
            self.assertEqual(self.monitor.snapshot(300)["checks"], 0)

    def test_sql_failure_reports_api_alive(self):
        with patch("backend.storage.check_ready", side_effect=sqlite3.OperationalError("private")):
            response = Client(Application()).get("/healthz")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private", response.text)
        with patch("backend.monitor.get", side_effect=[
            (200, b"Playdeck /app.js", 1), (503, response.data, 1)
        ]):
            row = probe(self.target)
        self.assertEqual(row["status"], "partial")
        self.assertTrue(row["api"])
        self.assertFalse(row["db"])

    def test_empty_invalid_and_read_only(self):
        with self.client.get("/") as page:
            self.assertEqual(page.status_code, 200)
        self.assertIsNone(self.client.get("/status.json").json["latest"])
        self.assertEqual(self.client.get("/status.json?window=1").status_code, 400)
        self.assertEqual(self.client.post("/status.json").status_code, 405)
        self.assertEqual(self.client.get("/api/state").status_code, 404)
        with patch("backend.monitor.get", return_value=(200, json.dumps({}).encode(), 1)):
            self.assertEqual(probe(self.target)["status"], "down")

    def test_failed_model_probe_and_recovery(self):
        for at, latency in [(100, None), (105, 1.5)]:
            row = dict(at=at, status="ok", web=True, api=True, db=True, api_ms=3, db_ms=1)
            stats = dict(started=1, clock=at, cpu=at / 2, windows={"300": {"requests": 2}},
                         probe_ms=latency, feed={"300": {"answers": 1}})
            with patch("backend.monitor.get", return_value=(200, json.dumps(stats).encode(), 1)):
                collect(self.target, self.monitor.history[-1] if self.monitor.history else None, row)
            self.monitor.history.append(row)
        with patch("backend.monitor.time", return_value=106):
            snap = self.monitor.snapshot(300)
            self.assertEqual(snap["passed"], 1)
            self.assertEqual([e["status"] for e in snap["events"]], ["ok", "partial"])
            self.assertFalse(snap["events"][1]["model"])
            self.assertEqual(snap["latest"]["cpu_pct"], 50)
            self.assertEqual(snap["metrics"]["http"]["requests"], 2)
            self.assertEqual(snap["series"][1]["model"], 1.5)
            self.assertNotIn("stats", snap["latest"])
        with patch("backend.monitor.time", return_value=150):
            self.assertIsNone(self.monitor.snapshot(300)["metrics"])

    def test_p95_traffic_and_errors_per_window(self):
        self.assertIsNone(percentile_ms([]))
        self.assertEqual(percentile_ms([i / 1000 for i in range(1, 21)]), 19)
        with patch("backend.telemetry.perf_counter", return_value=0):
            stats = LiveStats()
            stats.record(500, .120, [])
        with patch("backend.telemetry.perf_counter", return_value=400):
            stats.record(200, .020, [.002, .003])
            stats.record(404, .004, [])
        with patch("backend.telemetry.perf_counter", return_value=410):
            windows = stats.windows()
        self.assertIsNone(windows["5"]["api_p95"])
        self.assertEqual(windows["300"]["api_p95"], 20)
        self.assertEqual(windows["300"]["rank_p95"], 3)
        self.assertEqual(windows["300"]["rankings"], 2)
        self.assertEqual(windows["300"]["errors"], 0)
        self.assertEqual(windows["300"]["client_errors"], 1)
        self.assertEqual(windows["900"]["errors"], 1)
        self.assertEqual(windows["900"]["seconds"], 410)
        self.assertEqual(windows["900"]["api_p95"], 120)

    def test_real_swipe_and_private_probe(self):
        self.assertEqual(Client(Application()).get("/metrics/live").status_code, 404)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"PLAYDECK_DB": str(Path(tmp) / "stats.sqlite3")}
        ):
            storage.initialize()
            client = Client(Application(metrics=True))
            client.get("/api/state")
            client.post("/api/preferences", json={"genres": []})
            game = client.post("/api/card", json={}).json["current"]
            client.post("/api/swipe", json={"game": game, "kind": "like"})
            client.get("/healthz")
            before = storage.feed_totals([300])
            snapshot = client.get("/metrics/live").json
            self.assertEqual(snapshot["feed"]["300"], dict(
                profiles=1, impressions=2, unique_games=2, likes=1, answers=1))
            self.assertEqual(storage.feed_totals([300]), before)
            self.assertIsNotNone(snapshot["probe_ms"])
            self.assertEqual(snapshot["windows"]["300"]["requests"], 4)
            self.assertGreater(snapshot["windows"]["300"]["rankings"], 0)
            self.assertNotIn(game, json.dumps(snapshot))
            self.assertIn(b"playdeck_rank_seconds_count", client.get("/metrics").data)
