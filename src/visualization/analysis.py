"""Numbers the front-end shows, computed from what the API returned.

Plain pandas, no Streamlit, so every function here is unit-tested (tests/test_frontend.py).
"""
from datetime import datetime, timezone

import numpy as np
import pandas as pd

CANDLE = pd.Timedelta(minutes=15)
FRESH_MINUTES = 45      # minutes after the candle closed; the quality gate (check_quality.py) counts its 45 from the open

ALGO_NAMES = {
    "HistGradientBoostingClassifier": "Gradient boosting",
    "HistGradientBoostingRegressor": "Gradient boosting",
    "LogisticRegression": "Logistic regression",
    "Ridge": "Ridge regression",
}


def auc(y_true, score):
    """ROC AUC from ranks: the chance that a random up-candle got a higher score than a random down-candle.

    0.5 is a coin flip, 1.0 is perfect. None if the rows hold only one class.
    """
    y = np.asarray(y_true, dtype=bool)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = pd.Series(score, dtype=float).rank().to_numpy()     # ties share the average rank
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def direction_scores(history):
    """How the direction predictions did on candles whose outcome is known.

    hit_rate       share of correct up/down calls (P(up) > 0.5 counts as "up")
    majority_rate  what "always say the more common direction of this period" scores: the bar to beat
    auc            ranking quality, see auc()
    """
    if history.empty:
        return {"n": 0}
    rows = history.dropna(subset=["realized_up", "predicted"])
    if rows.empty:
        return {"n": 0}
    went_up = rows["realized_up"].astype(bool)
    called_up = rows["predicted"] > 0.5
    up_share = float(went_up.mean())
    return {"n": len(rows), "hit_rate": float((called_up == went_up).mean()), "up_share": up_share,
            "majority_rate": max(up_share, 1 - up_share), "auc": auc(went_up, rows["predicted"])}


def volatility_scores(history):
    """How the volatility predictions did against the persistence baseline, on candles with a known outcome."""
    if history.empty:
        return {"n": 0}
    rows = history.dropna(subset=["realized_vol", "predicted", "baseline"])
    if rows.empty:
        return {"n": 0}
    rmse = float(np.sqrt(((rows["predicted"] - rows["realized_vol"]) ** 2).mean()))
    rmse_baseline = float(np.sqrt(((rows["baseline"] - rows["realized_vol"]) ** 2).mean()))
    return {"n": len(rows), "rmse": rmse, "rmse_baseline": rmse_baseline,
            "improvement": 1 - rmse / rmse_baseline if rmse_baseline > 0 else None,
            "corr": float(rows["predicted"].corr(rows["realized_vol"])) if len(rows) > 2 else None}


def rolling_hit_rate(history, window=96):
    """Share of correct up/down calls over the last `window` scored candles (96 = one day), per candle."""
    rows = history.dropna(subset=["realized_up", "predicted"]) if not history.empty else history
    if rows.empty:
        return pd.DataFrame(columns=["open_time", "hit_rate"])
    hit = ((rows["predicted"] > 0.5) == rows["realized_up"].astype(bool)).astype(float)
    return pd.DataFrame({"open_time": rows["open_time"],
                         "hit_rate": hit.rolling(window, min_periods=max(1, window // 2)).mean()})


def minutes_since_close(last_open_time, now=None):
    """Age of the newest candle in minutes, counted from when it closed (open time + 15 minutes)."""
    now = now or datetime.now(timezone.utc)
    return (now - (pd.Timestamp(last_open_time) + CANDLE)).total_seconds() / 60


def is_fresh(last_open_time, now=None):
    return minutes_since_close(last_open_time, now) <= FRESH_MINUTES


def price_change(candles):
    """Relative change from the first open to the last close of the frame, e.g. 0.012 = +1.2 %."""
    if candles.empty:
        return None
    return float(candles["close"].iloc[-1] / candles["open"].iloc[0] - 1)


def algo_name(algo):
    return ALGO_NAMES.get(str(algo).split(".")[-1], str(algo).split(".")[-1])


def models_table(models):
    """One readable row per model from GET /models: what it is, when it was trained, how it scored on test."""
    if models.empty:
        return pd.DataFrame()
    rows = []
    for _, m in models.iterrows():
        metrics = m["metrics"] or {}
        if m["task"] == "direction":
            score, baseline = metrics.get("test_auc"), metrics.get("baseline_auc", 0.5)
            score_name, better = "AUC", None if score is None else score > baseline
        else:
            score, baseline = metrics.get("test_rmse"), metrics.get("baseline_rmse")
            score_name = "RMSE"
            better = None if score is None or baseline is None else score < baseline
        rows.append({
            "task": m["task"], "symbol": m["symbol"], "model": algo_name(m["algo"]),
            "active": bool(m["is_active"]), "version": m["model_version"], "trained_at": m["trained_at"],
            "trained_on": f"{m['train_start']:%d %b} - {m['train_end']:%d %b %Y}",
            "test_from": metrics.get("test_start", "")[:10], "score_name": score_name,
            "test_score": score, "baseline_score": baseline, "beats_baseline": better,
            "improvement": metrics.get("improvement"), "n_test": metrics.get("n_test"),
        })
    return pd.DataFrame(rows)
