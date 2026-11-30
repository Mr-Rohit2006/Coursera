from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from aavail.data import load_daily
from tests.fixtures import invoice, write_invoices


class IngestionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def test_aliases_calendar_and_additive_aggregate(self):
        line = invoice("2024-02-28", price=9)
        write_invoices(self.folder, [line, line])
        row = invoice("2024-03-01", "United Kingdom", -3)
        for before, after in (("price", "total_price"), ("stream_id", "StreamID"),
                              ("times_viewed", "TimesViewed")):
            row[after] = row.pop(before)
        write_invoices(self.folder, [row], name="invoices-override.json")
        dataset = load_daily(self.folder)

        self.assertEqual(dataset.files, 2)
        self.assertEqual(dataset.revenue["all"].tolist(), [18.0, 0.0, -3.0])
        self.assertEqual(dataset.revenue.index[-1], pd.Timestamp("2024-03-01"))
        self.assertEqual(dataset.country_summary.loc["Germany", "rows"], 2)
        self.assertEqual(len(dataset.fingerprint), 64)

    def test_missing_json_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "No invoice JSON"):
            load_daily(self.folder)

    def test_ambiguous_alias_is_rejected(self):
        write_invoices(self.folder, [invoice("2024-01-01", total_price=3)])
        with self.assertRaisesRegex(ValueError, "ambiguous field aliases"):
            load_daily(self.folder)

    def test_invalid_calendar_date_is_rejected(self):
        write_invoices(self.folder, [invoice("2024-02-28", day="30")])
        with self.assertRaisesRegex(ValueError, "invoices-fixture.json"):
            load_daily(self.folder)

    def test_invalid_price_is_rejected(self):
        write_invoices(self.folder, [invoice("2024-01-01", price="unknown")])
        with self.assertRaisesRegex(ValueError, "invoices-fixture.json"):
            load_daily(self.folder)
