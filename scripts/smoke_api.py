"""Verify the live HTTP service against the original AAVAIL training release."""

import argparse
import json
import math
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def call(base, route, method="GET", payload=None, raw=None):
    headers = {}
    if payload is not None:
        raw = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    if raw is not None and not headers:
        headers["Content-Type"] = "application/json"
    request = Request(base + route, method=method, data=raw, headers=headers)
    try:
        with urlopen(request, timeout=120) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        with error:
            return error.code, json.load(error)


def verify(base, train, extra_countries):
    checked = []

    def expect(label, status, *args, **kwargs):
        code, result = call(base, *args, **kwargs)
        if code != status:
            raise RuntimeError(f"{label}: HTTP {code}, expected {status}: {result}")
        checked.append({"check": label, "http": code})
        return result

    ready = expect("health", 200, "/health")
    if ready["status"] != "ok":
        raise RuntimeError("Service is not ready")

    forecasts = {}
    queries = [
        ("all", {"country": "all", "date": "2019-08-01"}),
        ("United Kingdom", {"country": "united_kingdom", "year": "2019", "month": 8, "day": "01"}),
        ("Germany", {"country": "GERMANY", "date": "2019-08-01"}),
        *[(name, {"country": name, "date": "2019-08-01"}) for name in extra_countries],
    ]
    for scope, query in queries:
        result = expect(f"predict {scope}", 200, "/predict", "POST", query)
        if (result["country"] != scope or result["start_date"] != "2019-08-01"
                or result["end_date"] != "2019-08-30" or result["horizon_days"] != 30
                or result["retrospective"] or result["model_version"] != ready["model_version"]
                or not math.isfinite(result["predicted_revenue"])):
            raise RuntimeError(f"Unexpected forecast: {result}")
        if scope in {"all", "United Kingdom", "Germany"}:
            forecasts[scope] = result

    midmonth = expect("mid-month historical start", 200, "/predict", "POST",
                      {"country": "all countries", "date": "2019-07-15"})
    monthend = expect("month-end historical start", 200, "/predict", "POST",
                      {"country": "all", "date": "2019-07-31"})
    if not (midmonth["retrospective"] and monthend["retrospective"]):
        raise RuntimeError("Historical forecasts were not marked retrospective")

    expect("unknown country", 400, "/predict", "POST", {"country": "Atlantis", "date": "2019-08-01"})
    expect("invalid date", 400, "/predict", "POST", {"country": "all", "date": "2019-02-30"})
    expect("missing date", 400, "/predict", "POST", {"country": "all"})
    expect("malformed JSON", 400, "/predict", "POST", raw=b"{")
    expect("unsupported future date", 422, "/predict", "POST", {"country": "all", "date": "2019-08-02"})

    events = expect("prediction logs", 200, "/logfile?event=prediction&limit=100")["events"]
    if not ({200, 400, 422} <= {entry["status"] for entry in events}):
        raise RuntimeError("Expected both accepted and rejected predictions in the transaction log")
    expect("invalid log limit", 400, "/logfile?limit=501")
    if train:
        trained = expect("train from mounted/configured source", 200, "/train", "POST", {})
        if trained["model_version"] != ready["model_version"]:
            raise RuntimeError(f"Retraining pinned input changed the release: {trained}")
        log = expect("training logs", 200, "/logfile?event=training&limit=1")["events"]
        if len(log) != 1 or log[0]["status"] != 200:
            raise RuntimeError("Successful training did not appear in the transaction log")

    return {"model_version": ready["model_version"], "checks_passed": len(checked),
            "countries_and_aggregate_checked": len(queries), "checks": checked, "forecasts": forecasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--country-list", type=Path, help="Optional newline-delimited source country names")
    args = parser.parse_args()
    countries = []
    if args.country_list:
        countries = [name for name in args.country_list.read_text(encoding="utf-8-sig").splitlines()
                     if name and name not in {"all", "United Kingdom", "Germany"}]
    rendered = json.dumps(verify(args.url.rstrip("/"), args.train, countries), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
