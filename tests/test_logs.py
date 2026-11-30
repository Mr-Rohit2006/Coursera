from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from aavail.logs import EventLog


class LogTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "logs" / "transactions.sqlite3"
        self.log = EventLog(self.path)

    def test_event_round_trip_and_reopen(self):
        self.log.append("prediction", 200, 1.5, {"country": "Germany", "predicted_revenue": 45.3})
        record, = EventLog(self.path).read()
        self.assertEqual(record["event"], "prediction")
        self.assertEqual(record["status"], 200)
        self.assertEqual(record["duration_ms"], 1.5)
        self.assertEqual(record["details"]["predicted_revenue"], 45.3)
        self.assertTrue(record["logged_at"].endswith("+00:00"))

    def test_filter_and_limit(self):
        self.log.append("training", 200, 10, {"version": "fixture"})
        self.log.append("prediction", 400, 2, {})
        self.log.append("prediction", 200, 3, {"country": "all"})
        self.assertEqual([x["status"] for x in self.log.read("prediction")], [200, 400])
        self.assertEqual(len(self.log.read(limit=1)), 1)
        self.assertEqual(len(self.log.read("training")), 1)

    def test_concurrent_events_are_all_persisted(self):
        def emit(number):
            self.log.append("prediction", 200, 1, {"number": number})
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(emit, range(24)))
        self.assertEqual({row["details"]["number"] for row in self.log.read()}, set(range(24)))

    def test_unknown_event_is_rejected(self):
        with self.assertRaises(ValueError):
            self.log.append("unknown", 200, 1, {})
        self.assertEqual(self.log.read(), [])
