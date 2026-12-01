"""The front-end's only data source: the OPA API. Streamlit never connects to a database.

API_URL is where the app reaches the API (in docker-compose: http://api:8000, the service name).
API_PUBLIC_URL is the address the browser can open, used for links to the API docs.
GRAFANA_URL is the monitoring dashboard (Grafana, docker-compose service "grafana"), linked in the sidebar.

Answers are cached for CACHE_SECONDS: new candles arrive every 15 minutes, so a page that
re-runs on every click does not need to ask the API every time. "Refresh" clears the cache.
"""
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
API_PUBLIC_URL = os.getenv("API_PUBLIC_URL", API_URL).rstrip("/")
GRAFANA_URL = os.getenv("GRAFANA_URL", "http://localhost:3000").rstrip("/")
TIMEOUT_SECONDS = 10
CACHE_SECONDS = 60


class ApiError(Exception):
    """The API did not answer, or answered with an error."""

    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def _get(path, params=None):
    """GET one endpoint and return its JSON. Raises ApiError with a readable message."""
    try:
        response = requests.get(f"{API_URL}{path}", params=params, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as error:
        raise ApiError(f"The API at {API_URL} is not reachable ({type(error).__name__}).") from error
    if response.status_code != 200:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise ApiError(f"{path}: HTTP {response.status_code}, {detail}", response.status_code)
    return response.json()


def _optional(path, params=None):
    """Like _get, but "no data yet" (404) or "not ready yet" (503) gives None instead of an error."""
    try:
        return _get(path, params)
    except ApiError as error:
        if error.status_code in (404, 503):
            return None
        raise


def _times(frame, *columns):
    for column in columns:
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], utc=True)
    return frame


def clear_cache():
    st.cache_data.clear()


# --- Endpoints ---------------------------------------------------------------
@st.cache_data(ttl=15, show_spinner=False)
def status():
    """{'api': True/False, 'database': True/False, 'error': message or None}"""
    try:
        _get("/health")
    except ApiError as error:
        return {"api": False, "database": False, "error": str(error)}
    try:
        _get("/ready")
        return {"api": True, "database": True, "error": None}
    except ApiError as error:
        return {"api": True, "database": False, "error": str(error)}


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def symbols():
    return [row["symbol"] for row in _get("/symbols")]


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def stats():
    return _times(pd.DataFrame(_get("/stats")), "first_candle", "last_candle")


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def candles(symbol, limit=96):
    """Newest `limit` candles, oldest first; empty DataFrame if there are none yet."""
    rows = _optional("/candles", {"symbol": symbol, "limit": limit})
    return _times(pd.DataFrame(rows or []), "open_time", "close_time")


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def latest_features(symbol):
    return _optional("/features/latest", {"symbol": symbol})


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def prediction(symbol, task):
    """Newest prediction (model or baseline), or None while there are no features yet."""
    return _optional(f"/predict/{symbol}", {"task": task})


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def history(symbol, task, limit=672):
    """Past predictions next to what really happened, oldest first (empty before the first prediction)."""
    rows = _get("/predictions/history", {"symbol": symbol, "task": task, "limit": limit})
    return _times(pd.DataFrame(rows), "open_time")


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def models(active_only=False, limit=100):
    rows = _get("/models", {"active_only": str(active_only).lower(), "limit": limit})
    return _times(pd.DataFrame(rows), "train_start", "train_end", "trained_at", "promoted_at")
