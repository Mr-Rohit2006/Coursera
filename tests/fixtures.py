"""Small deterministic fixtures used only by the unit tests."""

import json
from pathlib import Path

import pandas as pd

from aavail.data import load_daily
from aavail.model import MODEL_FILE, save_bundle, select_and_fit


def invoice(invoice_date, country="Germany", price=12, **fields):
    date = pd.Timestamp(invoice_date)
    return {"country": country, "customer_id": None, "day": str(date.day), "invoice": "fixture1",
            "month": str(date.month), "price": price, "stream_id": "fixture",
            "times_viewed": 1, "year": str(date.year), **fields}


def write_invoices(folder: Path, rows, name="invoices-fixture.json"):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def training_fixture(folder: Path):
    dates = pd.date_range("2022-01-01", periods=330)
    rows = []
    for index, date in enumerate(dates):
        rows.append(invoice(date, "United Kingdom", 30 + index % 7 + index % 30))
        if index % 3 == 0:
            rows.append(invoice(date, "Germany", 4 + index % 5))
    write_invoices(folder, rows)
    return load_daily(folder)


def saved_fixture(data: Path, state: Path):
    dataset = training_fixture(data)
    bundle, predictions = select_and_fit(dataset, evaluation_days=12)
    save_bundle(bundle, state / MODEL_FILE)
    return bundle, predictions
