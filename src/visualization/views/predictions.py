"""Predictions: what the models said, next to what really happened, and how good that was."""
import streamlit as st

import analysis
import api_client as api
import charts
import ui

WINDOWS = {"1 day": 96, "1 week": 672, "3 weeks": 2000}

st.title("Predictions")
st.caption("Every prediction the pipeline wrote, next to what really happened afterwards. "
           "Sources: GET /predict and GET /predictions/history.")
left, right = st.columns([2, 3], vertical_alignment="bottom")
with left:
    symbol = ui.symbol_picker("pred-symbol")
with right:
    window, limit = ui.window_picker("pred-window", WINDOWS, "1 week")

NO_HISTORY = ("No predictions for this coin yet. Train the models and write the history once: "
              "`python src/models/train_model.py --activate`, then `python src/models/predict_model.py --all "
              "--backfill`. After that, Airflow adds one prediction every 15 minutes.")

direction_tab, volatility_tab = st.tabs(["Direction: up or down?", "Volatility: how much movement?"])

with direction_tab:
    now = api.prediction(symbol, "direction")
    history = api.history(symbol, "direction", limit)
    scores = analysis.direction_scores(history)
    cols = st.columns(4)
    prob_up = now and now.get("prob_up")
    cols[0].metric("Now: P(next candle up)", "-" if prob_up is None else f"{prob_up:.1%}")
    if scores["n"]:
        cols[1].metric("Correct calls", f"{scores['hit_rate']:.1%}",
                       f"{(scores['hit_rate'] - scores['majority_rate']) * 100:+.1f} pts vs the simple rule",
                       help="Share of candles where up/down was called right (P(up) above 50 % = up).")
        cols[2].metric("Simple rule", f"{scores['majority_rate']:.1%}",
                       help="Always say the more common direction of this period: what any model must beat.")
        auc = scores["auc"]
        cols[3].metric("AUC", "-" if auc is None else f"{auc:.3f}",
                       help="Ranking quality: 0.5 is a coin flip, 1.0 is perfect.")
    ui.prediction_caption(now)
    if history.empty:
        st.info(NO_HISTORY)
    else:
        st.plotly_chart(charts.direction_chart(history), key="direction-chart")
        rolling = analysis.rolling_hit_rate(history, 96)
        if scores["n"] >= 48:
            st.plotly_chart(charts.hit_rate_chart(rolling, scores["majority_rate"]), key="hit-rate-chart")
        ui.sources_note(history)
        if scores["n"]:
            st.markdown(
                f"**How to read it:** if the model knew something, green points (candles that went up) would sit "
                f"above the dotted line and red ones below. Over these {scores['n']} scored candles it called the "
                f"direction right {scores['hit_rate']:.1%} of the time; always saying the more common direction "
                f"would have scored {scores['majority_rate']:.1%}. The next 15 minutes are close to random, so a "
                "few points either way over a week are within chance, and the honest result is no trading edge.")

with volatility_tab:
    now = api.prediction(symbol, "volatility")
    history = api.history(symbol, "volatility", limit)
    scores = analysis.volatility_scores(history)
    features = api.latest_features(symbol) or {}
    cols = st.columns(4)
    vol = now and now.get("predicted_vol")
    cols[0].metric("Now: typical move, next hour", "-" if vol is None else f"{vol * 100:.3f} %",
                   help="Expected size of one 15-minute move during the next hour (standard deviation).")
    last_4h = features.get("rv_16")
    cols[1].metric("Baseline: last 4 hours", "-" if last_4h is None else f"{last_4h * 100:.3f} %")
    if scores["n"]:
        improvement = scores["improvement"]
        cols[2].metric("Error vs baseline", "-" if improvement is None else f"{-improvement:+.0%}",
                       delta="model is better" if improvement and improvement > 0 else "baseline is better",
                       delta_color="normal" if improvement and improvement > 0 else "inverse",
                       help="How much smaller the model's error (RMSE) is than the baseline's, on this period.")
        corr = scores["corr"]
        cols[3].metric("Correlation with reality", "-" if corr is None else f"{corr:.2f}",
                       help="Do high predictions go with high real volatility? 0 = no relation, 1 = perfect.")
    ui.prediction_caption(now)
    if history.empty:
        st.info(NO_HISTORY)
    else:
        st.plotly_chart(charts.volatility_chart(history), key="volatility-chart")
        ui.sources_note(history)
        st.markdown(
            "**How to read it:** the orange line is what really happened in the hour after each candle. "
            "The blue model line follows its calm and busy phases more closely than the grey baseline, "
            "because volatility clusters: calm hours follow calm hours. The newest hour has no orange "
            "value yet, because it has not happened.")
