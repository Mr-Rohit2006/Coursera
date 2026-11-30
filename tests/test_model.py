from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from aavail.features import FEATURES, HORIZON, model_frame
from aavail.model import BASELINE, CANDIDATES, MODEL_FILE, eligible_before, load_bundle, select_and_fit
from tests.fixtures import saved_fixture, training_fixture


class FeatureTests(unittest.TestCase):
    def test_window_boundaries_are_inclusive_on_the_correct_side(self):
        dates = pd.date_range("2022-01-01", periods=150)
        revenue = pd.Series(np.arange(150), index=dates)
        origin = dates[100]
        row = model_frame(revenue).loc[origin]
        self.assertEqual(row["past_30"], sum(range(70, 100)))
        self.assertEqual(row["actual"], sum(range(100, 130)))

    def test_current_and_future_values_cannot_change_origin_features(self):
        dates = pd.date_range("2022-01-01", periods=500)
        revenue = pd.Series(np.arange(500), index=dates)
        start = dates[400]
        updated = revenue.copy()
        updated.loc[start:] += 50000
        before = model_frame(revenue).loc[start]
        after = model_frame(updated).loc[start]
        pd.testing.assert_series_equal(before[list(FEATURES)], after[list(FEATURES)])
        self.assertNotEqual(before["actual"], after["actual"])

    def test_last_real_date_has_a_next_day_forecast_but_no_labels(self):
        revenue = pd.Series(5.0, index=pd.date_range("2022-01-01", periods=150))
        frame = model_frame(revenue, include_next=True)
        self.assertEqual(frame.index[-1], revenue.index[-1] + pd.Timedelta(days=1))
        self.assertEqual(frame.iloc[-1]["past_30"], 150)
        self.assertTrue(np.isnan(frame.iloc[-1]["actual"]))

    def test_training_cutoff_excludes_windows_crossing_the_test_boundary(self):
        revenue = pd.Series(5.0, index=pd.date_range("2022-01-01", periods=200))
        frame = model_frame(revenue)
        cutoff = revenue.index[150]
        training = eligible_before(frame, cutoff)
        self.assertEqual(training.index[-1] + pd.Timedelta(days=HORIZON), cutoff)
        self.assertNotIn(training.index[-1] + pd.Timedelta(days=1), training.index)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.bundle, cls.predictions = saved_fixture(cls.root / "data", cls.root / "state")

    def test_comparison_contains_all_estimators_and_both_metrics(self):
        report = self.bundle.evaluation
        self.assertEqual(set(report["holdout"]), set(CANDIDATES))
        self.assertEqual(report["baseline"], BASELINE)
        self.assertIn("all", report["scopes"])
        for metrics in report["holdout"].values():
            self.assertGreaterEqual(metrics["all_rmse"], metrics["all_mae"])
        self.assertEqual(len(self.predictions["all"]), 12)

    def test_selection_follows_validation_and_validation_labels_precede_holdout(self):
        report = self.bundle.evaluation
        best = min(CANDIDATES, key=lambda key: report["validation"][key]["macro_normalized_rmse"])
        self.assertEqual(self.bundle.candidate, best)
        validation_last_label = pd.Timestamp(report["validation_window"]["last_origin"]) + pd.Timedelta(days=29)
        self.assertLess(validation_last_label, pd.Timestamp(report["holdout_window"]["first_origin"]))

    def test_round_trip_serves_every_scope(self):
        reloaded = load_bundle(self.root / "state" / MODEL_FILE)
        _, end = reloaded.date_limits()
        self.assertEqual(set(reloaded.models), {"Germany", "United Kingdom", "all"})
        for scope in reloaded.models:
            with self.subTest(scope=scope):
                result = self.bundle.forecast(scope, end)
                self.assertEqual(reloaded.forecast(scope, end), result)
                self.assertTrue(np.isfinite(result["prediction"]))
                self.assertIsInstance(result["novel"], bool)

    def test_invalid_scope_and_unsupported_future_date(self):
        _, end = self.bundle.date_limits()
        with self.assertRaisesRegex(ValueError, "Unknown country"):
            self.bundle.forecast("Not a country", end)
        with self.assertRaisesRegex(ValueError, "outside"):
            self.bundle.forecast("all", end + pd.Timedelta(days=1))

    def test_insufficient_history_cannot_train(self):
        dataset = training_fixture(self.root / "short")
        dataset.revenue = dataset.revenue.iloc[:120]
        with self.assertRaisesRegex(ValueError, "Not enough"):
            select_and_fit(dataset, evaluation_days=12)
