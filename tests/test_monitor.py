"""Production Prometheus contract. No live accounts or network calls."""
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from prometheus_client.parser import text_string_to_metric_families
from werkzeug.test import Client

from backend import storage
from server import Application


class MonitorTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, {"PLAYDECK_DB": str(Path(tmp.name) / "monitor.sqlite3")})
        env.start()
        self.addCleanup(env.stop)
        storage.initialize()
        self.app = Application(metrics=True)
        self.client = Client(self.app)

    def counts(self):
        response = self.client.get("/metrics")
        self.assertEqual(response.status_code, 200)
        return {(s.name, s.labels.get("status")): s.value
                for m in text_string_to_metric_families(response.text)
                for s in m.samples if s.name.endswith("_count")}

    def test_metrics_are_opt_in(self):
        self.assertEqual(Client(Application()).get("/metrics").status_code, 404)
        self.assertEqual(self.client.get("/metrics/live").status_code, 404)

    def test_health_is_read_only_and_excluded(self):
        before = self.counts()
        self.assertTrue(all(v == 0 for v in before.values()))
        self.assertTrue(self.client.get("/healthz").json["ok"])
        self.assertEqual(self.counts(), before)
        with storage.readonly() as db:
            for table in ("profiles", "events", "sessions"):
                self.assertEqual(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0)

    def test_reports_db_and_model_outage_without_polluting_requests(self):
        before = self.counts()
        with patch("backend.storage.check_ready", side_effect=sqlite3.OperationalError("private")):
            response = self.client.get("/healthz")
        self.assertEqual(response.status_code, 503)
        self.assertFalse(response.json["database"])
        self.assertNotIn("private", response.text)
        with patch.object(self.client.application.adaptive, "rank", side_effect=ValueError("private")):
            self.assertEqual(self.client.get("/healthz").status_code, 503)
        self.assertTrue(self.client.get("/healthz").json["model"])
        self.assertEqual(self.counts(), before)

    def test_request_classes_and_rankings(self):
        self.client.get("/api/state")
        self.client.post("/api/preferences", json={"genres": []})
        game = self.client.post("/api/card", json={}).json["current"]
        self.client.post("/api/swipe", json={"game": game, "kind": "like"})
        self.client.get("/api/no-such-operation")
        with patch("backend.storage.connect", side_effect=sqlite3.OperationalError("busy")), self.assertLogs():
            self.assertEqual(self.client.get("/api/state").status_code, 503)
        counters = self.counts()
        self.assertEqual(counters["playdeck_request_seconds_count", "2xx"], 4)
        self.assertEqual(counters["playdeck_request_seconds_count", "4xx"], 1)
        self.assertEqual(counters["playdeck_request_seconds_count", "5xx"], 1)
        self.assertGreater(counters["playdeck_rank_seconds_count", None], 0)
        data = self.client.get("/metrics").text
        self.assertNotIn(game, data)
        self.assertNotIn("no-such-operation", data)
