"""Download the upstream JSON and aggregate invoice lines into calendar-day revenue."""

import argparse
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

SOURCE_COMMIT = "fd6182c4458bccb56024047a1a85f506a90caf98"
SOURCE_URL = f"https://codeload.github.com/aavail/ai-workflow-capstone/zip/{SOURCE_COMMIT}"
AGGREGATE = "all"
SPLITS = {"train": ("2017-11", "2019-07"), "production": ("2019-08", "2019-12")}
ALIASES = {"StreamID": "stream_id", "TimesViewed": "times_viewed", "total_price": "price"}
FIELDS = {"country", "customer_id", "day", "invoice", "month", "price", "stream_id",
          "times_viewed", "year"}


@dataclass
class DailyRevenue:
    revenue: pd.DataFrame
    country_summary: pd.DataFrame
    files: int
    fingerprint: str


def download(output: Path, splits=("train", "production")) -> None:
    with urlopen(SOURCE_URL, timeout=60) as response:
        archive_bytes = response.read()
    with ZipFile(BytesIO(archive_bytes)) as archive:
        for split in splits:
            folder = f"cs-{split}"
            first, last = SPLITS[split]
            target = output / folder
            target.mkdir(parents=True, exist_ok=True)
            for month in pd.period_range(first, last, freq="M"):
                filename = f"invoices-{month}.json"
                member = f"ai-workflow-capstone-{SOURCE_COMMIT}/{folder}/{filename}"
                path = target / filename
                temporary = path.with_suffix(".tmp")
                with archive.open(member) as source, temporary.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                temporary.replace(path)


def load_daily(folder: Path) -> DailyRevenue:
    folder = Path(folder)
    files = sorted(folder.glob("*.json"))
    if not files:
        raise ValueError(f"No invoice JSON files found in {folder}")

    daily_parts = []
    fingerprint = hashlib.sha256()
    for path in files:
        raw = path.read_bytes()
        fingerprint.update(path.name.encode() + b"\0" + hashlib.sha256(raw).digest())
        try:
            rows = json.loads(raw)
            if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
                raise ValueError("expected a nonempty array of invoice objects")
            frame = pd.DataFrame.from_records(rows).rename(columns=ALIASES)
            if set(frame.columns) != FIELDS or frame.columns.has_duplicates:
                raise ValueError("unexpected fields or ambiguous field aliases")
            country = frame["country"]
            valid_country = country.map(lambda value: isinstance(value, str) and bool(value.strip()))
            if not valid_country.all():
                raise ValueError("country must be a nonempty string")
            country = country.str.strip()
            if country.str.casefold().isin({"all", "all countries"}).any():
                raise ValueError("country uses a reserved aggregate label")

            parts = frame[["year", "month", "day"]].apply(pd.to_numeric, errors="raise")
            if not np.isfinite(parts.to_numpy(dtype=float)).all() or (parts % 1 != 0).any().any():
                raise ValueError("date components must be finite integers")
            dates = pd.to_datetime(parts, errors="raise")
            price = pd.to_numeric(frame["price"], errors="raise")
            if not np.isfinite(price.to_numpy(dtype=float)).all():
                raise ValueError("prices must be finite numbers")
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{path.name}: {error}") from error

        daily_parts.append(
            pd.DataFrame({"date": dates, "country": country, "revenue": price})
            .groupby(["date", "country"], as_index=False)
            .agg(revenue=("revenue", "sum"), rows=("revenue", "size"))
        )

    daily = (
        pd.concat(daily_parts, ignore_index=True)
        .groupby(["date", "country"], as_index=False)[["revenue", "rows"]].sum()
    )
    start, end = daily["date"].min(), daily["date"].max()
    calendar = pd.date_range(start, end, freq="D", name="date")
    revenue = (
        daily.pivot(index="date", columns="country", values="revenue")
        .reindex(calendar).fillna(0.0).astype(float)
    )
    revenue[AGGREGATE] = revenue.sum(axis=1)
    summary = daily.groupby("country").agg(
        rows=("rows", "sum"), revenue=("revenue", "sum"),
        first_date=("date", "min"), last_date=("date", "max"),
        observed_days=("date", "size"),
    ).sort_values("revenue", ascending=False)
    return DailyRevenue(revenue, summary, len(files), fingerprint.hexdigest())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download")
    fetch.add_argument("--output", type=Path, default=Path("data/source"))
    fetch.add_argument("--split", choices=tuple(SPLITS), action="append")
    aggregate = commands.add_parser("aggregate")
    aggregate.add_argument("--input", type=Path, default=Path("data/source/cs-train"))
    aggregate.add_argument("--output", type=Path, default=Path("data/daily_revenue.csv"))
    args = parser.parse_args()
    if args.command == "download":
        download(args.output, args.split or tuple(SPLITS))
        print(f"Downloaded {', '.join(args.split or tuple(SPLITS))} from {SOURCE_COMMIT}")
        return

    result = load_daily(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.revenue.to_csv(args.output, float_format="%.10f")
    result.country_summary.to_csv(args.output.with_name(args.output.stem + "_by_country.csv"))
    print(f"{result.files} files, {result.country_summary.rows.sum():,} rows, "
          f"{len(result.country_summary)} countries, {result.revenue.index[0].date()} through "
          f"{result.revenue.index[-1].date()}, revenue {result.revenue[AGGREGATE].sum():,.3f}")
    print(f"Input fingerprint {result.fingerprint}")


if __name__ == "__main__":
    main()
