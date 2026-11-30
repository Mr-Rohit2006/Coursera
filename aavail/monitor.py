"""Score matured service forecasts or replay point-in-time forecasts on newer invoices."""

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from .data import AGGREGATE, load_daily
from .features import HORIZON, model_frame
from .logs import EventLog
from .model import MODEL_FILE, errors, load_bundle
from .visuals import comparison_plot

MIN_ALERT_WINDOWS = 20
NOVELTY_ALERT_RATE = 0.20


def coverage(dataset, bundle):
    if dataset.revenue.index[0] <= bundle.trained_through:
        raise ValueError("Actuals must start after the model training data")
    return dataset.revenue.reindex(columns=bundle.history.columns, fill_value=0.0)


def replay(bundle, actuals):
    if actuals.index[0] != bundle.trained_through + pd.Timedelta(days=1):
        raise ValueError("Replay actuals must begin immediately after the training coverage ends")
    combined = pd.concat([bundle.history, actuals])
    events = []
    for scope in combined:
        frame = model_frame(combined[scope]).loc[actuals.index[0]:]
        forecasts = bundle.forecast_frame(scope, frame)
        for row in forecasts.itertuples():
            start = row.Index
            events.append({"status": 200, "details": {
                "model_version": bundle.version, "country": scope, "retrospective": False,
                "start_date": start.date().isoformat(), "horizon_days": HORIZON,
                "end_date": (start + pd.Timedelta(days=HORIZON - 1)).date().isoformat(),
                "predicted_revenue": row.prediction, "baseline_revenue": row.baseline,
                "novel": row.novel,
            }})
    return events


def score_events(events, actuals, version):
    records = []
    seen = set()
    counts = {"events_received": len(events), "scored": 0, "pending": 0,
              "before_actuals": 0, "excluded": 0, "duplicates": 0}
    for event in events:
        detail = event["details"]
        if event["status"] != 200 or detail.get("model_version") != version or detail.get("retrospective"):
            counts["excluded"] += 1
            continue
        country = detail["country"]
        start, end = pd.Timestamp(detail["start_date"]), pd.Timestamp(detail["end_date"])
        key = (country, start)
        if key in seen:
            counts["duplicates"] += 1
            continue
        seen.add(key)
        if start < actuals.index[0] or country not in actuals.columns:
            counts["before_actuals"] += 1
            continue
        if end > actuals.index[-1]:
            counts["pending"] += 1
            continue
        window = actuals.loc[start:end, country]
        if len(window) != HORIZON:
            counts["excluded"] += 1
            continue
        records.append({"country": country, "start_date": start, "actual": float(window.sum()),
                        "prediction": detail["predicted_revenue"], "baseline": detail["baseline_revenue"],
                        "novel": detail["novel"]})

    scores = {}
    values = pd.DataFrame(records)
    counts["scored"] = len(values)
    if not values.empty:
        for scope, frame in values.groupby("country"):
            selected = errors(frame["actual"], frame["prediction"])
            baseline = errors(frame["actual"], frame["baseline"])
            rate = float(frame["novel"].mean())
            count = len(frame)
            scores[scope] = {
                "scored_windows": count, "model": selected, "baseline": baseline,
                "novelty_rate": rate,
                "alerts": {
                    "rmse_above_baseline": count >= MIN_ALERT_WINDOWS and selected["rmse"] > baseline["rmse"],
                    "novelty_rate_high": count >= MIN_ALERT_WINDOWS and rate >= NOVELTY_ALERT_RATE,
                },
            }
    return {"event_counts": counts, "scores_by_scope": scores}, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("replay", "logs"))
    parser.add_argument("--actuals", type=Path, default=Path("data/source/cs-production"))
    parser.add_argument("--state", type=Path, default=Path(os.environ.get("AAVAIL_STATE_DIR", "state")))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model_path = args.state / MODEL_FILE
    seed = os.environ.get("AAVAIL_SEED_MODEL")
    if not model_path.is_file() and seed:
        model_path = Path(seed)
    bundle = load_bundle(model_path)
    source = load_daily(args.actuals)
    actuals = coverage(source, bundle)
    if args.mode == "replay":
        events = replay(bundle, actuals)
    else:
        logfile = args.state / "transactions.sqlite3"
        if not logfile.is_file():
            parser.error("Transaction log does not exist")
        events = EventLog(logfile).read("prediction")

    report, values = score_events(events, actuals, bundle.version)
    report.update({
        "mode": args.mode, "model_version": bundle.version, "candidate": bundle.candidate,
        "actuals_fingerprint": source.fingerprint,
        "actuals_start": actuals.index[0].date().isoformat(),
        "actuals_end": actuals.index[-1].date().isoformat(),
        "minimum_alert_windows": MIN_ALERT_WINDOWS,
        "novelty_alert_rate": NOVELTY_ALERT_RATE,
    })
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / f"monitor_{args.mode}.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not values.empty and AGGREGATE in values["country"].values:
        plot = values[values["country"] == AGGREGATE].set_index("start_date").sort_index()
        if len(plot) > 1:
            comparison_plot(plot, "prediction", "baseline",
                            args.output / f"monitor_{args.mode}.png",
                            f"Production {args.mode} · all countries",
                            selected_label=bundle.candidate, baseline_label="previous 30 days")
    print(json.dumps({"report": str(destination), **report["event_counts"]}))


if __name__ == "__main__":
    main()
