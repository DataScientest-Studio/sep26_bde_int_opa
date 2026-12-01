"""Small pieces of page layout shared by the views."""
import pandas as pd
import streamlit as st

import api_client as api

SOURCES = {
    "batch": "live (Airflow, every 15 min)",
    "backfill": "after training (out-of-sample)",
    "adhoc": "by hand",
}


def symbol_picker(key, label="Coin"):
    options = api.symbols()
    return st.segmented_control(label, options, default=options[0] if options else None, required=True, key=key)


def window_picker(key, options, default):
    choice = st.segmented_control("Period", list(options), default=default, required=True, key=key)
    return choice, options[choice]


def fmt_time(value):
    return "-" if value is None or pd.isna(value) else f"{pd.Timestamp(value):%d %b, %H:%M} UTC"


def fmt_age(minutes):
    if minutes < 90:
        return f"{minutes:.0f} min ago"
    if minutes < 48 * 60:
        return f"{minutes / 60:.1f} h ago"
    return f"{minutes / 1440:.1f} days ago"


def prediction_caption(prediction):
    """Where a prediction comes from, as one caption line, plus a warning if it is stale."""
    if not prediction:
        st.caption("No prediction yet: the gold layer has no features for this coin.")
        return
    if prediction["source"] == "model":
        source = f"model `{prediction['model_version']}`"
    else:
        source = "baseline (no trained model is active yet)"
    st.caption(f"For the candle of {fmt_time(prediction['open_time'])} · {source}")
    if prediction.get("stale"):
        st.warning("This prediction is older than the newest candle: the predict step has not run since. "
                   "Is Airflow running?", icon=":material/schedule:")


def sources_note(history):
    counts = history["source"].map(SOURCES).fillna(history["source"]).value_counts()
    parts = ", ".join(f"{n} {label}" for label, n in counts.items())
    st.caption(f"Predictions shown: {parts}. Models: {', '.join(sorted(history['model_version'].unique()))}.")
