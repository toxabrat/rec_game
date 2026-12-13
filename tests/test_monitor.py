import json
import sqlite3
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from werkzeug.test import Client

from backend.monitor import Monitor, probe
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
