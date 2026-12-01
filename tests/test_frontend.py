"""Tests for the Streamlit front-end (src/visualization/), with a fake API: no server, no database.

- analysis.py: the numbers the pages show
- api_client.py: errors and "no data yet" answers
- charts.py: the figures
- every page runs without an exception (Streamlit's AppTest), with data and with an empty warehouse
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP_DIR = Path(__file__).resolve().parents[1] / "src" / "visualization"
sys.path.insert(0, str(APP_DIR))

import analysis  # noqa: E402
import api_client  # noqa: E402
import charts  # noqa: E402

T0 = pd.Timestamp("2026-11-27 10:00", tz="UTC")
STEP = pd.Timedelta(minutes=15)
PAGES = {"views/overview.py": "OPA CryptoBot", "views/market.py": "Market", "views/predictions.py": "Predictions",
         "views/models.py": "Models"}


# --- A fake API ------------------------------------------------------------------
def fake_candles(limit, start=60000.0):
    rng = np.random.default_rng(0)
    close = start * np.exp(np.cumsum(rng.normal(0, 0.002, limit)))
    rows = []
    for i, c in enumerate(close):
        t = T0 - STEP * (limit - 1 - i)
        rows.append({"symbol": "BTCUSDT", "interval": "15m", "open_time": t.isoformat(),
                     "close_time": (t + STEP).isoformat(), "open": c * 0.999, "high": c * 1.002,
                     "low": c * 0.997, "close": c, "volume": 100.0 + i, "quote_volume": 1e6, "trades": 500})
    return rows


def fake_history(task, limit, pending=4):
    rng = np.random.default_rng(1)
    rows = []
    for i in range(limit):
        known = i < limit - pending
        realized_vol = float(np.exp(rng.normal(-6.5, 0.4)))
        rows.append({
            "open_time": (T0 - STEP * (limit - 1 - i)).isoformat(), "model_version": "20261127T101822Z-71010fa",
            "source": "backfill" if i < limit - 1 else "batch", "horizon_candles": 1 if task == "direction" else 4,
            "predicted": float(rng.uniform(0.4, 0.6)) if task == "direction" else realized_vol * 0.9,
            "predicted_up": None, "baseline": 0.5 if task == "direction" else realized_vol * 1.3,
            "realized_ret": float(rng.normal()) if known else None,
            "realized_up": bool(rng.integers(0, 2)) if known and task == "direction" else None,
            "realized_vol": realized_vol if known and task == "volatility" else None,
        })
    return rows


MODELS = [
    {"model_id": 1, "task": "direction", "symbol": "BTCUSDT", "interval": "15m",
     "model_version": "20261127T101822Z-71010fa", "algo": "sklearn.HistGradientBoostingClassifier",
     "feature_set": "v1", "horizon_candles": 1, "metrics": {"test_auc": 0.5236, "baseline_auc": 0.5,
                                                            "test_start": "2026-10-31 13:30:00+00:00", "n_test": 2578},
     "train_start": "2026-06-01T00:00:00Z", "train_end": "2026-10-31T13:00:00Z",
     "trained_at": "2026-11-27T10:18:22Z", "is_active": True, "promoted_at": None},
    {"model_id": 3, "task": "volatility", "symbol": "BTCUSDT", "interval": "15m",
     "model_version": "20261127T101825Z-71010fa", "algo": "sklearn.HistGradientBoostingRegressor",
     "feature_set": "v1", "horizon_candles": 4, "metrics": {"test_rmse": 0.00172, "baseline_rmse": 0.00207,
                                                            "improvement": 0.1676, "n_test": 2577},
     "train_start": "2026-06-01T00:00:00Z", "train_end": "2026-10-31T11:45:00Z",
     "trained_at": "2026-11-27T10:18:25Z", "is_active": True, "promoted_at": None},
]


def fake_stats():
    return [{"symbol": s, "interval": "15m", "candles": 17279, "first_candle": "2026-05-31T10:30:00Z",
             "last_candle": T0.isoformat(), "min_price": 1.0, "max_price": 2.0, "avg_close": 1.5,
             "total_volume": 10.0} for s in ("BTCUSDT", "SOLUSDT")]


def fake_features(params):
    return {"symbol": params["symbol"], "interval": "15m", "open_time": T0.isoformat(), "feature_set": "v1",
            "ret_1": 0.001, "ret_96": 0.01, "rv_16": 0.002, "rsi_14": 55.0, "atr_14_rel": 0.003, "vol_z_96": 0.4}


def fake_prediction(path, params):
    task = params["task"]
    body = {"symbol": path.rsplit("/", 1)[1], "task": task, "open_time": T0.isoformat(),
            "horizon_candles": 1 if task == "direction" else 4, "model_version": "v1", "source": "model",
            "stale": False}
    body.update({"prob_up": 0.46, "predicted_up": False} if task == "direction" else {"predicted_vol": 0.0014})
    return body


def no_data(*args):
    raise api_client.ApiError("no data yet", 404)


def make_fake_api(empty=False, down=False):
    """A stand-in for api_client._get: canned answers per endpoint, like the real API would give."""
    routes = {
        "/health": lambda p: {"status": "ok"},
        "/ready": lambda p: {"status": "ready"},
        "/symbols": lambda p: [{"symbol": "BTCUSDT"}, {"symbol": "SOLUSDT"}],
        "/stats": lambda p: [] if empty else fake_stats(),
        "/candles": no_data if empty else lambda p: fake_candles(p["limit"]),
        "/features/latest": no_data if empty else fake_features,
        "/predictions/history": lambda p: [] if empty else fake_history(p["task"], p["limit"]),
        "/models": lambda p: [] if empty else MODELS,
    }

    def get(path, params=None):
        if down:
            raise api_client.ApiError("The API at http://test is not reachable (ConnectionError).")
        if path.startswith("/predict/"):
            return no_data() if empty else fake_prediction(path, params)
        return routes[path](params)

    return get


@pytest.fixture(autouse=True)
def fresh_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def run_page(monkeypatch, page=None, **fake):
    monkeypatch.setattr(api_client, "_get", make_fake_api(**fake))
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=30)
    if page:
        at.switch_page(page)
    return at.run()


# --- Every page runs ---------------------------------------------------------------
@pytest.mark.parametrize("page", PAGES)
def test_every_page_runs_with_data(monkeypatch, page):
    at = run_page(monkeypatch, page)
    assert not at.exception, at.exception
    assert not at.error
    assert at.title[0].value == PAGES[page]       # the page itself ran, not only the frame around it


@pytest.mark.parametrize("page", PAGES)
def test_every_page_runs_on_an_empty_warehouse(monkeypatch, page):
    at = run_page(monkeypatch, page, empty=True)
    assert not at.exception, at.exception
    assert at.info                                # tells the user what to run first


def test_overview_shows_the_predictions(monkeypatch):
    at = run_page(monkeypatch)
    labels = {m.label: m.value for m in at.metric}
    assert labels["Next 15 min: up?"] == "46%"
    assert labels["Next hour: typical move"] == "0.14 %"


def test_api_down_shows_an_error_and_stops(monkeypatch):
    at = run_page(monkeypatch, "views/market.py", down=True)
    assert not at.exception
    assert "not reachable" in at.error[0].value and "docker compose up -d" in at.error[0].value
    assert not at.metric                           # the page itself did not run


# --- api_client ----------------------------------------------------------------------
class FakeResponse:
    def __init__(self, status_code, body):
        self.status_code, self.body, self.text = status_code, body, str(body)

    def json(self):
        if isinstance(self.body, Exception):
            raise self.body
        return self.body


def test_get_returns_json_and_wraps_errors(monkeypatch):
    responses = iter([FakeResponse(200, {"status": "ok"}), FakeResponse(404, {"detail": "no candles"}),
                      FakeResponse(500, ValueError("not json"))])
    monkeypatch.setattr(api_client.requests, "get", lambda url, params, timeout: next(responses))
    assert api_client._get("/health") == {"status": "ok"}
    with pytest.raises(api_client.ApiError) as error:
        api_client._get("/candles")
    assert error.value.status_code == 404 and "no candles" in str(error.value)
    with pytest.raises(api_client.ApiError, match="HTTP 500"):
        api_client._get("/stats")


def test_unreachable_api_gives_a_readable_error(monkeypatch):
    def refuse(url, params, timeout):
        raise api_client.requests.ConnectionError("refused")
    monkeypatch.setattr(api_client.requests, "get", refuse)
    with pytest.raises(api_client.ApiError, match="not reachable"):
        api_client._get("/health")
    assert api_client.status() == {"api": False, "database": False,
                                   "error": f"The API at {api_client.API_URL} is not reachable (ConnectionError)."}


def test_no_data_yet_is_none_but_other_errors_raise(monkeypatch):
    errors = iter([404, 503, 500])

    def fail(path, params=None):
        raise api_client.ApiError("x", next(errors))
    monkeypatch.setattr(api_client, "_get", fail)
    assert api_client._optional("/features/latest") is None
    assert api_client._optional("/predict/BTCUSDT") is None
    with pytest.raises(api_client.ApiError):
        api_client._optional("/predict/BTCUSDT")


def test_candles_and_history_become_dataframes_with_utc_times(monkeypatch):
    monkeypatch.setattr(api_client, "_get", make_fake_api())
    candles = api_client.candles("BTCUSDT", 10)
    assert len(candles) == 10 and str(candles["open_time"].dt.tz) == "UTC"
    history = api_client.history("BTCUSDT", "volatility", 20)
    assert len(history) == 20 and history["open_time"].is_monotonic_increasing


# --- analysis --------------------------------------------------------------------------
def test_auc_perfect_inverse_ties_and_one_class():
    assert analysis.auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert analysis.auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert analysis.auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert analysis.auc([1, 1, 1], [0.1, 0.2, 0.3]) is None


def test_auc_matches_scikit_learn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(3)
    y, s = rng.integers(0, 2, 500), rng.normal(size=500).round(1)   # rounding creates ties
    assert analysis.auc(y, s) == pytest.approx(roc_auc_score(y, s))


def test_direction_scores_ignore_pending_rows():
    history = pd.DataFrame({"predicted": [0.6, 0.4, 0.6, 0.7], "realized_up": [True, True, False, None]})
    scores = analysis.direction_scores(history)
    assert scores["n"] == 3 and scores["hit_rate"] == pytest.approx(1 / 3)
    assert scores["majority_rate"] == pytest.approx(2 / 3)
    assert analysis.direction_scores(pd.DataFrame())["n"] == 0


def test_volatility_scores_against_the_baseline():
    history = pd.DataFrame({"predicted": [1.0, 2.0, 3.0, 9.0], "baseline": [2.0, 3.0, 4.0, 9.0],
                            "realized_vol": [1.0, 2.0, 3.0, None]})
    scores = analysis.volatility_scores(history)
    assert scores["n"] == 3 and scores["rmse"] == 0 and scores["rmse_baseline"] == pytest.approx(1)
    assert scores["improvement"] == pytest.approx(1) and scores["corr"] == pytest.approx(1)


def test_rolling_hit_rate_and_freshness():
    history = pd.DataFrame({"open_time": pd.date_range("2026-11-01", periods=4, freq="15min", tz="UTC"),
                            "predicted": [0.6, 0.6, 0.4, 0.4], "realized_up": [True, False, False, True]})
    assert list(analysis.rolling_hit_rate(history, window=2)["hit_rate"]) == [1.0, 0.5, 0.5, 0.5]
    now = T0 + STEP + pd.Timedelta(minutes=10)
    assert analysis.minutes_since_close(T0, now) == pytest.approx(10)
    assert analysis.is_fresh(T0, now) and not analysis.is_fresh(T0 - pd.Timedelta(hours=2), now)


def test_models_table_reads_both_tasks():
    table = analysis.models_table(api_client._times(pd.DataFrame(MODELS), "train_start", "train_end", "trained_at"))
    direction, volatility = table.iloc[0], table.iloc[1]
    assert direction["model"] == "Gradient boosting" and direction["score_name"] == "AUC"
    assert direction["beats_baseline"] and direction["trained_on"] == "01 Jun - 31 Oct 2026"
    assert volatility["score_name"] == "RMSE" and volatility["beats_baseline"]
    assert volatility["improvement"] == pytest.approx(0.1676)
    assert analysis.models_table(pd.DataFrame()).empty


# --- charts ----------------------------------------------------------------------------
def test_charts_have_the_expected_traces():
    candles = api_client._times(pd.DataFrame(fake_candles(50)), "open_time")
    assert [t.type for t in charts.candle_chart(candles, 20).data] == ["candlestick", "scatter", "bar"]
    assert [t.type for t in charts.candle_chart(candles).data] == ["candlestick", "bar"]
    vol = api_client._times(pd.DataFrame(fake_history("volatility", 30)), "open_time")
    figure = charts.volatility_chart(vol)
    assert [t.name for t in figure.data] == ["What really happened", "Model", "Baseline: like the last 4 hours"]
    assert figure.data[1].y[0] == pytest.approx(vol["predicted"].iloc[0] * 100)      # shown in percent
    direction = api_client._times(pd.DataFrame(fake_history("direction", 30)), "open_time")
    names = [t.name for t in charts.direction_chart(direction).data if t.name]
    assert "Not known yet" in names and {"Went up", "Went down"} & set(names)
