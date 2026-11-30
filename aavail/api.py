"""Flask API for model training, 30-day forecasts, and transaction logs."""

from datetime import date
import os
from pathlib import Path
import re
from threading import Lock
from time import perf_counter
from uuid import uuid4

from flask import Flask, g, jsonify, request
import pandas as pd
from werkzeug.exceptions import HTTPException

from .data import AGGREGATE, load_daily
from .features import HORIZON
from .logs import EVENT_TYPES, EventLog
from .model import MODEL_FILE, load_bundle, save_bundle, select_and_fit

DATE_FIELDS = {"year", "month", "day"}


def parse_origin(payload: dict) -> pd.Timestamp:
    allowed = {"country", "date", *DATE_FIELDS}
    if set(payload) - allowed:
        raise ValueError("Unexpected request field")
    if "date" in payload:
        value = payload["date"]
        if DATE_FIELDS.intersection(payload) or not isinstance(value, str) or not re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value
        ):
            raise ValueError("Use date in YYYY-MM-DD format or separate year, month, and day")
        try:
            return pd.Timestamp(date.fromisoformat(value))
        except ValueError as error:
            raise ValueError("Invalid calendar date") from error

    if not DATE_FIELDS.issubset(payload):
        raise ValueError("Provide date or all of year, month, and day")
    components = []
    for name, width in (("year", 4), ("month", 2), ("day", 2)):
        value = payload[name]
        if type(value) is int:
            components.append(value)
        elif isinstance(value, str) and re.fullmatch(rf"[0-9]{{1,{width}}}", value):
            components.append(int(value))
        else:
            raise ValueError(f"{name} must be an integer")
    try:
        return pd.Timestamp(date(*components))
    except (ValueError, OverflowError) as error:
        raise ValueError("Invalid calendar date") from error


def country_key(name: str) -> str:
    return " ".join(name.replace("_", " ").split()).casefold()


def create_app(config=None):
    app = Flask(__name__)
    app.config.from_mapping(
        STATE_DIR=os.environ.get("AAVAIL_STATE_DIR", "state"),
        TRAIN_DIR=os.environ.get("AAVAIL_TRAIN_DIR", "data/source/cs-train"),
        SEED_MODEL=os.environ.get("AAVAIL_SEED_MODEL"),
        MAX_CONTENT_LENGTH=8192,
    )
    if config:
        app.config.update(config)
    state = Path(app.config["STATE_DIR"])
    model_path = state / MODEL_FILE
    seed = app.config["SEED_MODEL"]
    bundle = load_bundle(model_path) if model_path.is_file() else None
    if bundle is None and seed:
        bundle = load_bundle(Path(seed))
    ready_lock = Lock()
    log = EventLog(state / "transactions.sqlite3")

    def begin_event(kind):
        g.event = kind
        g.started_at = perf_counter()
        g.details = {"request_id": uuid4().hex}

    def fail(message, status):
        return jsonify(error=message), status

    @app.after_request
    def audit_response(response):
        if hasattr(g, "event"):
            log.append(g.event, response.status_code, (perf_counter() - g.started_at) * 1000, g.details)
            response.headers["X-Request-ID"] = g.details["request_id"]
        return response

    @app.errorhandler(HTTPException)
    def http_error(error):
        return fail(error.description, error.code)

    @app.get("/health")
    def health():
        current = bundle
        if current is None:
            return jsonify(status="untrained"), 503
        return jsonify(status="ok", model_version=current.version)

    @app.post("/predict")
    def forecast():
        begin_event("prediction")
        payload = request.get_json()
        if not isinstance(payload, dict):
            return fail("Expected a JSON object", 400)
        name = payload.get("country")
        if not isinstance(name, str) or not name.strip():
            return fail("Provide a nonempty country name or all", 400)
        try:
            origin = parse_origin(payload)
        except ValueError as error:
            return fail(str(error), 400)
        current = bundle
        if current is None:
            return fail("No trained model is available", 503)
        aliases = {country_key(scope): scope for scope in current.models}
        aliases["all countries"] = AGGREGATE
        scope = aliases.get(country_key(name))
        if scope is None:
            return fail("Country is outside the training dataset", 400)
        first, last = current.date_limits()
        if not first <= origin <= last:
            return fail(f"Forecast start date must be between {first.date()} and {last.date()}", 422)

        result = current.forecast(scope, origin)
        response = {
            "country": scope, "start_date": origin.date().isoformat(),
            "end_date": (origin + pd.Timedelta(days=HORIZON - 1)).date().isoformat(),
            "horizon_days": HORIZON, "predicted_revenue": result["prediction"],
            "baseline_revenue": result["baseline"], "novel": result["novel"],
            "model_version": current.version, "trained_through": current.trained_through.date().isoformat(),
            "retrospective": origin <= current.trained_through,
        }
        g.details.update(response)
        return jsonify(response)

    @app.post("/train")
    def train():
        nonlocal bundle
        begin_event("training")
        if request.get_data(cache=True):
            payload = request.get_json()
            if payload != {}:
                return fail("Send an empty JSON object or an empty body", 400)
        directory = Path(app.config["TRAIN_DIR"])
        if not directory.is_dir():
            return fail("Training data directory is unavailable", 503)
        if not ready_lock.acquire(blocking=False):
            return fail("Training is already in progress", 409)
        try:
            try:
                trained, _ = select_and_fit(load_daily(directory))
            except (OSError, ValueError) as error:
                app.logger.warning("Training data rejected: %s", error)
                return fail("Training data is missing or invalid", 422)
            save_bundle(trained, model_path)
            bundle = trained
        finally:
            ready_lock.release()
        response = {"model_version": trained.version, "selected": trained.candidate,
                    "trained_through": trained.trained_through.date().isoformat()}
        g.details.update(response)
        return jsonify(response)

    @app.get("/logfile")
    @app.get("/logs")
    def logfile():
        event = request.args.get("event")
        if event is not None and event not in EVENT_TYPES:
            return fail("Unknown log event type", 400)
        try:
            limit = int(request.args.get("limit", "100"))
        except ValueError:
            return fail("limit must be an integer from 1 to 500", 400)
        if not 1 <= limit <= 500:
            return fail("limit must be an integer from 1 to 500", 400)
        return jsonify(events=log.read(event, limit))

    return app
