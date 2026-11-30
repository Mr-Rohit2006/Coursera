import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from aavail.api import create_app
from aavail.model import MODEL_FILE
from tests.fixtures import saved_fixture


class APITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.bundle, _ = saved_fixture(cls.root / "data", cls.root / "seed")
        cls.first, cls.latest = cls.bundle.date_limits()
        cls.date = cls.latest.date().isoformat()

    def setUp(self):
        temporary = TemporaryDirectory(dir=self.root)
        self.addCleanup(temporary.cleanup)
        self.state = Path(temporary.name)
        self.config = {"TESTING": True, "STATE_DIR": self.state, "TRAIN_DIR": self.root / "data",
                       "SEED_MODEL": self.root / "seed" / MODEL_FILE}
        self.client = create_app(self.config).test_client()

    def test_health_and_aggregate_prediction(self):
        self.assertEqual(self.client.get("/health").get_json()["status"], "ok")
        response = self.client.post("/predict", json={"country": "all", "date": self.date})
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(result["country"], "all")
        self.assertEqual(result["horizon_days"], 30)
        self.assertEqual(result["end_date"], (self.latest + pd.Timedelta(days=29)).date().isoformat())
        self.assertEqual(result["predicted_revenue"], self.bundle.forecast("all", self.latest)["prediction"])
        self.assertFalse(result["retrospective"])
        self.assertIn("X-Request-ID", response.headers)

    def test_country_prediction_accepts_starter_date_fields(self):
        date = self.latest.date()
        response = self.client.post("/predict", json={
            "country": " united_kingdom ", "year": str(date.year), "month": date.month, "day": date.day,
        })
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(result["country"], "United Kingdom")
        self.assertEqual(result["predicted_revenue"],
                         self.bundle.forecast("United Kingdom", self.latest)["prediction"])

    def test_retrospective_forecast_is_explicit(self):
        result = self.client.post("/predict", json={"country": "Germany", "date": str(self.first.date())})
        self.assertTrue(result.get_json()["retrospective"])

    def test_invalid_prediction_requests_are_rejected(self):
        for payload in (
            {}, {"country": "all"}, {"date": self.date}, {"country": True, "date": self.date},
            {"country": "Outside model", "date": self.date}, {"country": "all", "date": "2022-02-30"},
            {"country": "all", "date": "2022-1-1"}, {"country": "all", "date": self.date, "day": 1},
            {"country": "all", "year": True, "month": 1, "day": 1},
            {"country": "all", "year": -2022, "month": 1, "day": 1},
            {"country": "all", "date": self.date, "unrecognized": 1}, ["Germany"],
        ):
            with self.subTest(payload=payload):
                response = self.client.post("/predict", json=payload)
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.get_json())

    def test_date_range_and_content_type_errors(self):
        response = self.client.post("/predict", json={"country": "all", "date": "2099-01-01"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.post("/predict", data="hello").status_code, 415)
        invalid = self.client.post("/predict", data="{", content_type="application/json")
        self.assertEqual(invalid.status_code, 400)
        too_large = self.client.post("/predict", json={"country": "a" * 9000, "date": self.date})
        self.assertEqual(too_large.status_code, 413)

    def test_missing_model_is_reported(self):
        client = create_app({**self.config, "SEED_MODEL": None}).test_client()
        self.assertEqual(client.get("/health").status_code, 503)
        response = client.post("/predict", json={"country": "all", "date": self.date})
        self.assertEqual(response.status_code, 503)

    def test_training_updates_model_and_logs_success(self):
        old_version = self.client.get("/health").get_json()["model_version"]
        response = self.client.post("/train", json={})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["trained_through"], str(self.bundle.trained_through.date()))
        self.assertTrue((self.state / MODEL_FILE).is_file())
        new_version = self.client.get("/health").get_json()["model_version"]
        self.assertEqual(new_version, response.get_json()["model_version"])
        self.assertTrue(old_version)
        events = self.client.get("/logfile?event=training&limit=1").get_json()["events"]
        self.assertEqual(events[0]["details"]["model_version"], new_version)

    def test_training_rejects_client_path_and_handles_missing_data(self):
        response = self.client.post("/train", json={"source": "../somewhere"})
        self.assertEqual(response.status_code, 400)
        client = create_app({**self.config, "TRAIN_DIR": self.state / "missing"}).test_client()
        self.assertEqual(client.post("/train").status_code, 503)

    def test_log_reads_include_success_and_rejected_requests(self):
        prediction = self.client.post("/predict", json={"country": "all", "date": self.date})
        self.client.post("/predict", json={"country": "private input", "date": self.date})
        records = self.client.get("/logs?event=prediction&limit=2").get_json()["events"]
        self.assertEqual([record["status"] for record in records], [400, 200])
        self.assertNotIn("private input", str(records))
        self.assertEqual(records[1]["details"]["request_id"], prediction.headers["X-Request-ID"])
        self.assertEqual(self.client.get("/logfile?limit=0").status_code, 400)
        self.assertEqual(self.client.get("/logfile?event=unknown").status_code, 400)

    def test_test_config_overrides_production_model_and_log_paths(self):
        decoy = self.state / "production"
        decoy.mkdir()
        protected = {decoy / MODEL_FILE: b"production model", decoy / "transactions.sqlite3": b"production log"}
        for path, value in protected.items():
            path.write_bytes(value)
        with patch.dict(os.environ, {"AAVAIL_STATE_DIR": str(decoy), "AAVAIL_SEED_MODEL": str(decoy / MODEL_FILE)}):
            client = create_app(self.config).test_client()
            self.assertEqual(client.post("/predict", json={"country": "all", "date": self.date}).status_code, 200)
            self.assertEqual(client.get("/logfile").status_code, 200)
            self.assertEqual(client.post("/train", json={}).status_code, 200)
        self.assertEqual({path: path.read_bytes() for path in protected}, protected)
