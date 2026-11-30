"""Compare and serve direct 30-day revenue models with chronological backtests."""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import AGGREGATE, DailyRevenue
from .features import FEATURES, HORIZON, NOVELTY_FEATURES, model_frame

BASELINE = "previous_30_days"
CANDIDATES = (BASELINE, "ridge_10", "ridge_100", "forest_leaf_5", "forest_leaf_20")
MODEL_FILE = "forecast.joblib"
ARTIFACT_VERSION = 1


def estimator(candidate: str):
    if candidate == BASELINE:
        return None
    if candidate.startswith("ridge_"):
        return make_pipeline(StandardScaler(), Ridge(alpha=int(candidate.rsplit("_", 1)[1])))
    return RandomForestRegressor(
        n_estimators=48, min_samples_leaf=int(candidate.rsplit("_", 1)[1]),
        max_features=0.8, random_state=42, n_jobs=1,
    )


def fit(candidate: str, frame: pd.DataFrame):
    model = estimator(candidate)
    if model is not None:
        model.fit(frame[list(FEATURES)], frame["actual"])
    return model


def predict(model, frame: pd.DataFrame) -> np.ndarray:
    if model is None:
        return frame["past_30"].to_numpy()
    return model.predict(frame[list(FEATURES)])


def errors(actual, forecast) -> dict:
    residual = np.asarray(forecast, dtype=float) - np.asarray(actual, dtype=float)
    return {
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mae": float(np.abs(residual).mean()),
        "bias": float(residual.mean()),
    }


def eligible_before(frame: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    latest_origin = cutoff - pd.Timedelta(days=HORIZON)
    return frame.loc[:latest_origin].dropna(subset=["actual"])


def assess(frames, scopes, start, end, candidates=CANDIDATES):
    per_scope = {key: {} for key in candidates}
    predictions = {}
    for scope in scopes:
        frame = frames[scope]
        train = eligible_before(frame, start)
        evaluate = frame.loc[start:end]
        if train.empty or evaluate.empty or evaluate["actual"].isna().any():
            raise ValueError("Insufficient data for complete chronological evaluation")
        scale = max(1.0, float(train["actual"].abs().mean()))
        results = pd.DataFrame({"actual": evaluate["actual"]}, index=evaluate.index)
        for key in candidates:
            forecast = predict(fit(key, train), evaluate)
            score = errors(evaluate["actual"], forecast)
            score["normalized_rmse"] = score["rmse"] / scale
            score["normalizer"] = scale
            per_scope[key][scope] = score
            results[key] = forecast
        predictions[scope] = results

    summary = {}
    for key, scores in per_scope.items():
        summary[key] = {
            "macro_normalized_rmse": float(np.mean([score["normalized_rmse"] for score in scores.values()])),
            "all_rmse": scores[AGGREGATE]["rmse"],
            "all_mae": scores[AGGREGATE]["mae"],
            "per_scope": scores,
        }
    return summary, predictions


@dataclass
class ForecastModel:
    version: str
    candidate: str
    fingerprint: str
    history: pd.DataFrame
    models: dict
    bounds: dict
    evaluation: dict

    @property
    def trained_through(self) -> pd.Timestamp:
        return self.history.index[-1]

    def date_limits(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        dates = model_frame(self.history[AGGREGATE], include_next=True).index
        return dates[0], dates[-1]

    def forecast_frame(self, scope: str, frame: pd.DataFrame) -> pd.DataFrame:
        comparison = frame[list(NOVELTY_FEATURES)]
        lower, upper = self.bounds[scope]
        novel = (comparison.lt(lower) | comparison.gt(upper)).any(axis=1)
        return pd.DataFrame({
            "prediction": predict(self.models[scope], frame),
            "baseline": comparison["past_30"],
            "novel": novel,
        }, index=frame.index)

    def forecast(self, scope: str, origin: pd.Timestamp) -> dict:
        if scope not in self.models:
            raise ValueError("Unknown country")
        frame = model_frame(self.history[scope].loc[:origin], include_next=True)
        if origin not in frame.index:
            raise ValueError("Forecast start date is outside the available history")
        row = self.forecast_frame(scope, frame.loc[[origin]]).iloc[0]
        return {"prediction": float(row["prediction"]), "baseline": float(row["baseline"]),
                "novel": bool(row["novel"])}


def select_and_fit(dataset: DailyRevenue, evaluation_days: int = 60):
    history = dataset.revenue
    frames = {scope: model_frame(history[scope]) for scope in history}
    origins = frames[AGGREGATE].dropna(subset=["actual"]).index
    if evaluation_days <= 0 or len(origins) < 2 * evaluation_days + 2 * HORIZON:
        raise ValueError("Not enough daily history for training, validation, and holdout windows")
    test_start, test_end = origins[-evaluation_days], origins[-1]
    val_end = test_start - pd.Timedelta(days=HORIZON)
    val_start = val_end - pd.Timedelta(days=evaluation_days - 1)
    active_countries = dataset.country_summary.index[dataset.country_summary.first_date < val_start]
    scopes = [AGGREGATE, *active_countries]

    validation, _ = assess(frames, scopes, val_start, val_end)
    winner = min(CANDIDATES, key=lambda name: validation[name]["macro_normalized_rmse"])
    holdout, predictions = assess(frames, scopes, test_start, test_end)

    models, bounds = {}, {}
    for scope, frame in frames.items():
        train = frame.dropna(subset=["actual"])
        models[scope] = fit(winner, train)
        limits = train[list(NOVELTY_FEATURES)].quantile([0.01, 0.99])
        bounds[scope] = (limits.iloc[0], limits.iloc[1])

    def fold(start, end):
        return {"first_origin": start.date().isoformat(), "last_origin": end.date().isoformat(),
                "latest_fit_origin": (start - pd.Timedelta(days=HORIZON)).date().isoformat(),
                "latest_fit_label_day": (start - pd.Timedelta(days=1)).date().isoformat()}

    report = {
        "selected": winner, "baseline": BASELINE, "scopes": scopes,
        "selection_metric": "macro_normalized_rmse",
        "baseline_definition": "Observed revenue on the preceding 30 calendar days",
        "validation_window": fold(val_start, val_end),
        "holdout_window": fold(test_start, test_end),
        "dataset_fingerprint": dataset.fingerprint,
        "data_start": history.index[0].date().isoformat(),
        "trained_through": history.index[-1].date().isoformat(),
        "validation": validation, "holdout": holdout,
    }
    release = hashlib.sha256(f"{ARTIFACT_VERSION}:{winner}:{dataset.fingerprint}".encode()).hexdigest()[:12]
    bundle = ForecastModel(f"v{ARTIFACT_VERSION}-{release}", winner, dataset.fingerprint, history,
                           models, bounds, report)
    return bundle, predictions


def save_bundle(bundle: ForecastModel, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        joblib.dump(bundle, temporary, compress=3)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_bundle(path: Path) -> ForecastModel:
    return joblib.load(path)
