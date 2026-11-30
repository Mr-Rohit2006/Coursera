from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from aavail.monitor import replay, score_events
from tests.fixtures import saved_fixture


class MonitoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        root = Path(temporary.name)
        cls.bundle, _ = saved_fixture(root / "data", root / "state")
        cls.dates = pd.date_range(cls.bundle.trained_through + pd.Timedelta(days=1), periods=45)
        cls.actuals = pd.DataFrame({"Germany": 10.0, "United Kingdom": 30.0, "all": 40.0}, index=cls.dates)

    def test_scores_complete_windows_only_and_tracks_duplicates(self):
        events = replay(self.bundle, self.actuals)
        result, scores = score_events([events[0], *events], self.actuals, self.bundle.version)
        self.assertEqual(result["event_counts"]["duplicates"], 1)
        self.assertEqual(result["event_counts"]["scored"], 16 * 3)
        self.assertEqual(result["event_counts"]["pending"], 29 * 3)
        self.assertTrue((scores.loc[scores["country"] == "all", "actual"] == 1200.0).all())

    def test_replay_prediction_uses_only_observations_already_available(self):
        first = replay(self.bundle, self.actuals)[0]["details"]
        changed = self.actuals * 1000
        revised = replay(self.bundle, changed)[0]["details"]
        self.assertEqual(first["predicted_revenue"], revised["predicted_revenue"])
        self.assertEqual(first["novel"], revised["novel"])

    def test_historical_and_rejected_transactions_are_excluded(self):
        event = replay(self.bundle, self.actuals)[0]
        historical = {"status": 200, "details": {**event["details"], "retrospective": True}}
        failed = {"status": 400, "details": {}}
        result, scores = score_events([historical, failed], self.actuals, self.bundle.version)
        self.assertEqual(result["event_counts"]["excluded"], 2)
        self.assertTrue(scores.empty)
