"""MODEL: write the predictions of the active models into the `predictions` table.

Owner: Dennis  (Stage 2 + 3)

Two tasks (the same as in train_model.py):
    direction    P(the next 15m candle closes higher)
    volatility   expected volatility of the next hour (std of the next four 15m log returns)

How it fits the API: the API never loads models. This script writes predictions into
the `predictions` table, and GET /predict/{symbol}?task=... reads the newest one of the
active model from there (view v_latest_predictions). Run it after every build_features.py
run (the Airflow DAG does that), otherwise the API marks the answer as `stale`.

What predict(symbol, task) does:
1. finds the active model for the task in model_registry: the symbol's own model,
   otherwise a shared one (symbol_id NULL)
2. loads its artifact (models/<task>/<symbol>/<version>.joblib, cached in memory)
3. reads the newest row of gold_features for the symbol
4. asks the model, using exactly the feature columns it was trained with
5. stores the prediction in `predictions`, unless save=False, and returns e.g.
       {"symbol": "BTCUSDT", "task": "direction", "open_time": "2026-10-19T09:00:00+00:00",
        "prob_up": 0.57, "predicted_up": True, "model_version": "..."}
       {"symbol": "BTCUSDT", "task": "volatility", "open_time": "...",
        "predicted_vol": 0.0021, "model_version": "..."}
   open_time is the candle the features come from; the prediction is about what follows it.

Errors:
    ModelNotFound     no active model for this symbol and task (train one first)
    FeaturesNotFound  no gold_features row for this symbol yet
    PredictionError   anything else that makes a prediction impossible

Backfill: `--backfill` also writes predictions for every candle after the active model's training
period (source 'backfill'). Those candles were never used to fit the model, so the predictions are
out-of-sample, like the test part in train_model.py. They give the prediction history (GET
/predictions/history, the Streamlit page) real data right after training instead of after days of
15-minute runs. Candles inside the training period are never backfilled: the model has seen them.

Run from the repo root:
    python src/models/predict_model.py --all                   # every task and symbol with an active model
    python src/models/predict_model.py --all --backfill        # plus history since each model's training period
    python src/models/predict_model.py BTCUSDT                 # one symbol, direction
    python src/models/predict_model.py SOLUSDT --task volatility --no-save
"""
import argparse
import json
import sys
from contextlib import closing
from datetime import timezone
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from psycopg2 import sql
from psycopg2.extras import execute_batch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "data"))
from db import get_pg_connection  # noqa: E402

TASKS = ("direction", "volatility")
TASK = "direction"
INTERVAL = "15m"
THRESHOLD = 0.5              # direction: prob_up above this counts as "up"
BASELINE_PROB = 0.5          # direction: the naive forecast stored next to every prediction
BASELINE_FEATURE = "rv_16"   # volatility: the naive forecast is the volatility of the last 4 hours


class PredictionError(Exception):
    """A prediction is not possible right now."""


class ModelNotFound(PredictionError):
    """No active model for this symbol and task."""


class FeaturesNotFound(PredictionError):
    """No features for this symbol in gold_features."""


ACTIVE_MODEL_SQL = """
SELECT s.symbol_id, r.model_id, r.model_version, r.artifact_path, r.feature_set, r.train_end
FROM dim_symbol s
JOIN model_registry r
  ON r.task = %(task)s AND r.interval = %(interval)s AND r.is_active
 AND (r.symbol_id = s.symbol_id OR r.symbol_id IS NULL)
WHERE s.symbol = %(symbol)s
ORDER BY r.symbol_id IS NULL, r.trained_at DESC     -- the symbol's own model before a shared one
LIMIT 1;
"""

SAVE_SQL = """
INSERT INTO predictions (symbol_id, interval, open_time, task, model_id, horizon_candles,
                         y_pred_label, y_pred_value, y_baseline, source)
VALUES (%(symbol_id)s, %(interval)s, %(open_time)s, %(task)s, %(model_id)s, %(horizon)s,
        %(label)s, %(value)s, %(baseline)s, %(source)s)
ON CONFLICT (symbol_id, interval, open_time, task, model_id) DO UPDATE SET
    y_pred_label = EXCLUDED.y_pred_label, y_pred_value = EXCLUDED.y_pred_value,
    y_baseline = EXCLUDED.y_baseline, source = EXCLUDED.source, predicted_at = NOW();
"""

# symbols that have an active model of their own, or all symbols if a shared model is active
SYMBOLS_WITH_MODEL_SQL = """
SELECT s.symbol FROM dim_symbol s
WHERE EXISTS (SELECT 1 FROM model_registry r
              WHERE r.task = %(task)s AND r.interval = %(interval)s AND r.is_active
                AND (r.symbol_id = s.symbol_id OR r.symbol_id IS NULL))
ORDER BY s.symbol;
"""


# --- Database ---------------------------------------------------------------
def load_active_model(conn, symbol, task=TASK, interval=INTERVAL):
    """The registry row of the model to use for this symbol and task."""
    with conn.cursor() as cur:
        cur.execute(ACTIVE_MODEL_SQL, {"symbol": symbol, "task": task, "interval": interval})
        row = cur.fetchone()
    if row is None:
        raise ModelNotFound(f"No active {task} model for {symbol} ({interval}). "
                            f"Train one: python src/models/train_model.py --task {task} --activate")
    keys = ("symbol_id", "model_id", "model_version", "artifact_path", "feature_set", "train_end")
    return dict(zip(keys, row))


def load_latest_features(conn, symbol_id, feature_cols, interval=INTERVAL):
    """Newest gold_features row: (open_time, feature_set, {column: value})."""
    query = sql.SQL("""
        SELECT open_time, feature_set, {cols} FROM gold_features
        WHERE symbol_id = %(symbol_id)s AND interval = %(interval)s
        ORDER BY open_time DESC LIMIT 1;
    """).format(cols=sql.SQL(", ").join(sql.Identifier(c) for c in feature_cols))
    with conn.cursor() as cur:
        cur.execute(query, {"symbol_id": symbol_id, "interval": interval})
        row = cur.fetchone()
    if row is None:
        raise FeaturesNotFound(f"No gold_features for symbol_id {symbol_id} ({interval}). "
                               "Run: python src/features/build_features.py")
    return row[0], row[1], dict(zip(feature_cols, row[2:]))


def load_features_since(conn, symbol_id, feature_cols, since, interval=INTERVAL):
    """Every gold_features row after `since`, oldest first, as a DataFrame (open_time, feature_set, columns)."""
    query = sql.SQL("""
        SELECT open_time, feature_set, {cols} FROM gold_features
        WHERE symbol_id = %(symbol_id)s AND interval = %(interval)s AND open_time > %(since)s
        ORDER BY open_time;
    """).format(cols=sql.SQL(", ").join(sql.Identifier(c) for c in feature_cols))
    with conn.cursor() as cur:
        cur.execute(query, {"symbol_id": symbol_id, "interval": interval, "since": since})
        rows = cur.fetchall()
    return pd.DataFrame(rows, columns=["open_time", "feature_set", *feature_cols])


def prediction_row(entry, open_time, value, horizon, interval, task, source, baseline):
    label = int(value > THRESHOLD) if task == "direction" else None   # only direction has an up/down label
    return {"symbol_id": entry["symbol_id"], "interval": interval, "open_time": open_time, "task": task,
            "model_id": entry["model_id"], "horizon": horizon, "label": label,
            "value": value, "baseline": baseline, "source": source}


def save_prediction(conn, entry, open_time, value, horizon, interval=INTERVAL, task=TASK,
                    source="adhoc", baseline=BASELINE_PROB):
    """One row in `predictions`. A second run for the same candle and model updates it."""
    with conn.cursor() as cur:
        cur.execute(SAVE_SQL, prediction_row(entry, open_time, value, horizon, interval, task, source, baseline))
    conn.commit()


def save_predictions(conn, rows):
    """Many rows (dicts from prediction_row) in one transaction."""
    with conn.cursor() as cur:
        execute_batch(cur, SAVE_SQL, rows, page_size=500)
    conn.commit()


def symbols_with_model(conn, task=TASK, interval=INTERVAL):
    with conn.cursor() as cur:
        cur.execute(SYMBOLS_WITH_MODEL_SQL, {"task": task, "interval": interval})
        return [r[0] for r in cur.fetchall()]


# --- The model --------------------------------------------------------------
@lru_cache(maxsize=32)
def load_artifact(artifact_path):
    """The saved model and its metadata. Cached: each file is loaded only once per process."""
    path = ROOT / artifact_path
    if not path.is_file():
        raise PredictionError(f"Model file {artifact_path} is missing on this machine. "
                              "Artifacts are not in git: train locally with src/models/train_model.py")
    artifact = joblib.load(path)
    # A model saved with one scikit-learn version can fail in odd ways under another, so refuse
    # early with a clear message. requirements.txt pins the version for exactly this reason.
    saved_with = artifact.get("lib_versions", {}).get("scikit-learn")
    if saved_with and saved_with != sklearn.__version__:
        raise PredictionError(f"Model file {artifact_path} was saved with scikit-learn {saved_with}, but this "
                              f"environment has {sklearn.__version__}. Install the pinned version "
                              "(pip install -r requirements.txt) or retrain here.")
    return artifact


def score(artifact, features):
    """The model's answer for one row of features, in the column order it was trained with.

    direction:  P(up), between 0 and 1
    volatility: expected volatility; the model learned log(volatility), so exp() turns it back
    """
    cols = artifact["feature_cols"]
    row = pd.DataFrame([[features.get(c) for c in cols]], columns=cols)
    value = float(score_many(artifact, row)[0])
    if not np.isfinite(value):
        raise PredictionError("The model returned no valid number.")
    return value


def score_many(artifact, frame):
    """score() for many rows at once: one value per row of `frame` (NaN where the model gives none)."""
    rows = frame[artifact["feature_cols"]].astype(float)   # the training column order; None -> NaN
    model = artifact["model"]
    if artifact.get("kind", "classification") == "classification":
        return model.predict_proba(rows)[:, 1]
    values = model.predict(rows)
    return np.exp(values) if artifact.get("log_target") else values


def naive_forecast(task, features):
    """The baseline stored next to the prediction, so the two can be compared later."""
    if task == "volatility":
        return features.get(BASELINE_FEATURE)
    return BASELINE_PROB


def to_response(symbol, open_time, value, model_version, task=TASK):
    """The dict returned for one prediction (see the top of the file)."""
    ts = pd.Timestamp(open_time)
    ts = ts.tz_localize(timezone.utc) if ts.tzinfo is None else ts.tz_convert(timezone.utc)
    out = {"symbol": symbol, "task": task, "open_time": ts.isoformat()}
    if task == "direction":
        out.update(prob_up=round(value, 4), predicted_up=value > THRESHOLD)
    else:
        out.update(predicted_vol=round(value, 6))
    return {**out, "model_version": model_version}


# --- Predictions --------------------------------------------------------------
def predict_with(conn, symbol, interval=INTERVAL, save=True, source="adhoc", task=TASK):
    """predict() on an open connection (used by predict() and predict_all())."""
    entry = load_active_model(conn, symbol, task=task, interval=interval)
    artifact = load_artifact(entry["artifact_path"])
    open_time, feature_set, features = load_latest_features(
        conn, entry["symbol_id"], artifact["feature_cols"], interval)
    if feature_set != artifact["feature_set"]:
        # a formula in gold changed since training: the model would get numbers it never saw
        raise PredictionError(f"Model {entry['model_version']} was trained on feature set "
                              f"{artifact['feature_set']}, gold now has {feature_set}. Retrain the model.")
    value = score(artifact, features)
    if save:
        save_prediction(conn, entry, open_time, value, artifact["horizon_candles"], interval,
                        task=task, source=source, baseline=naive_forecast(task, features))
    return to_response(symbol, open_time, value, entry["model_version"], task)


def backfill_with(conn, symbol, interval=INTERVAL, task=TASK):
    """Predictions of the active model for every candle after its training period (source 'backfill').

    Returns the number of rows written. Out-of-sample only: train_end is the newest candle the model was
    fitted on, so everything after it is new to the model.
    """
    entry = load_active_model(conn, symbol, task=task, interval=interval)
    artifact = load_artifact(entry["artifact_path"])
    rows = load_features_since(conn, entry["symbol_id"], artifact["feature_cols"], entry["train_end"], interval)
    if rows.empty:
        return 0
    if (rows["feature_set"] != artifact["feature_set"]).any():
        raise PredictionError(f"Model {entry['model_version']} was trained on feature set "
                              f"{artifact['feature_set']}, gold has other rows. Retrain the model.")
    values = score_many(artifact, rows)
    batch = []
    for i, value in enumerate(values):
        if not np.isfinite(value):
            continue                                  # the model gives no answer for this candle: skip it
        features = rows.iloc[i]
        baseline = naive_forecast(task, features)
        batch.append(prediction_row(entry, features["open_time"].to_pydatetime(), float(value),
                                    artifact["horizon_candles"], interval, task, "backfill",
                                    None if pd.isna(baseline) else float(baseline)))
    save_predictions(conn, batch)
    return len(batch)


def backfill_all(interval=INTERVAL, tasks=TASKS):
    """backfill_with() for every task and symbol with an active model: ({"direction/BTCUSDT": rows}, errors)."""
    counts, errors = {}, {}
    with closing(get_pg_connection()) as conn:
        for task in tasks:
            for symbol in symbols_with_model(conn, task=task, interval=interval):
                try:
                    counts[f"{task}/{symbol}"] = backfill_with(conn, symbol, interval, task=task)
                except PredictionError as error:
                    conn.rollback()
                    errors[f"{task}/{symbol}"] = str(error)
    return counts, errors


def predict(symbol, interval=INTERVAL, save=True, task=TASK):
    """One prediction for the newest candle of a symbol. See the top of the file."""
    with closing(get_pg_connection()) as conn:
        return predict_with(conn, symbol.upper(), interval, save, task=task)


def predict_all(interval=INTERVAL, save=True, tasks=TASKS):
    """The batch run: one prediction per task and symbol that has an active model (source 'batch').

    A combination that fails (e.g. no features yet) is reported and skipped; the others still run.
    """
    results, errors = [], {}
    with closing(get_pg_connection()) as conn:
        for task in tasks:
            for symbol in symbols_with_model(conn, task=task, interval=interval):
                try:
                    results.append(predict_with(conn, symbol, interval, save, source="batch", task=task))
                except PredictionError as error:
                    conn.rollback()
                    errors[f"{task}/{symbol}"] = str(error)
    return results, errors


def main():
    parser = argparse.ArgumentParser(description="Write model predictions for the newest candle.")
    parser.add_argument("symbol", nargs="?", default="BTCUSDT")
    parser.add_argument("--task", choices=TASKS, default=None, help="default: direction (all tasks with --all)")
    parser.add_argument("--all", action="store_true", help="every symbol with an active model (batch)")
    parser.add_argument("--no-save", action="store_true", help="do not write to the predictions table")
    parser.add_argument("--backfill", action="store_true",
                        help="with --all: also predict every candle after each active model's training period")
    args = parser.parse_args()
    if args.backfill and (not args.all or args.no_save):
        parser.error("--backfill works together with --all and writes to the database (no --no-save)")
    try:
        if args.all:
            tasks = (args.task,) if args.task else TASKS
            if args.backfill:
                counts, errors = backfill_all(tasks=tasks)
                print(json.dumps({"backfilled": counts, "errors": errors}, indent=2))
            results, errors = predict_all(save=not args.no_save, tasks=tasks)
            print(json.dumps({"predictions": results, "errors": errors}, indent=2))
            if errors and not results:
                raise SystemExit("No predictions written. " + " ".join(errors.values()))
            if not results:
                # nothing to do is not a failure: a scheduled run before the first training stays green
                print("No active models yet. Train first: python src/models/train_model.py --activate")
        else:
            print(json.dumps(predict(args.symbol, save=not args.no_save, task=args.task or TASK), indent=2))
    except PredictionError as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()
