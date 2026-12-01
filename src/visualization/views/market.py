"""Market: candlestick chart with volume, and the newest gold features."""
import pandas as pd
import streamlit as st

import analysis
import api_client as api
import charts
import ui

PERIODS = {"1 day": 96, "3 days": 288, "1 week": 672, "3 weeks": 2000}   # 15-minute candles; the API allows 2000

KEY_FEATURES = {
    "ret_1": ("Return, last candle", "%", 100),
    "ret_96": ("Return, last 24 h", "%", 100),
    "rv_16": ("Volatility, last 4 h", "%", 100),
    "rsi_14": ("RSI (14)", "", 1),
    "atr_14_rel": ("ATR (14) / price", "%", 100),
    "vol_z_96": ("Volume vs 24 h, z-score", "", 1),
}

st.title("Market")
left, middle, right = st.columns([2, 3, 2], vertical_alignment="bottom")
with left:
    symbol = ui.symbol_picker("market-symbol")
with middle:
    period, limit = ui.window_picker("market-period", PERIODS, "3 days")
with right:
    average = st.toggle("Moving average (20 candles = 5 h)", value=True)

candles = api.candles(symbol, limit)
if candles.empty:
    st.info("No candles for this coin yet.")
    st.stop()

cols = st.columns(4)
cols[0].metric("Last close", f"{candles['close'].iloc[-1]:,.2f}", f"{analysis.price_change(candles):+.2%} in {period}")
cols[1].metric("Highest", f"{candles['high'].max():,.2f}")
cols[2].metric("Lowest", f"{candles['low'].min():,.2f}")
cols[3].metric("Volume", f"{candles['volume'].sum():,.0f} {symbol.removesuffix('USDT')}")
st.plotly_chart(charts.candle_chart(candles, 20 if average else None), key="market-chart")
st.caption(f"{len(candles)} candles from {ui.fmt_time(candles['open_time'].iloc[0])} "
           f"to {ui.fmt_time(candles['open_time'].iloc[-1])}. Source: GET /candles.")

features = api.latest_features(symbol)
st.subheader("Newest features (gold layer)")
if not features:
    st.info("No feature row yet: build_features.py has not run for this coin.")
else:
    st.caption(f"Computed for the candle of {ui.fmt_time(features['open_time'])} from that candle and the ones "
               "before it only, so the models never see the future. Source: GET /features/latest.")
    cols = st.columns(len(KEY_FEATURES))
    for column, (name, (label, unit, scale)) in zip(cols, KEY_FEATURES.items()):
        value = features.get(name)
        column.metric(label, "-" if value is None else f"{value * scale:.2f}{' ' + unit if unit else ''}")
    with st.expander("All features of this row"):
        skip = {"symbol", "interval", "open_time", "feature_set"}
        table = pd.DataFrame([{"feature": k, "value": v} for k, v in features.items() if k not in skip])
        st.dataframe(table, hide_index=True, column_config={"value": st.column_config.NumberColumn(format="%.6f")})
