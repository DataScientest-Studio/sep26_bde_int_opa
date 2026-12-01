"""Overview: per coin the latest price and both predictions, then how fresh the data is."""
import streamlit as st

import analysis
import api_client as api
import charts
import ui

st.title("OPA CryptoBot")
st.caption("Bitcoin and Solana on Binance, in 15-minute candles. Airflow collects, cleans and scores them "
           "every 15 minutes; this app shows the result through the OPA API.")


def coin_card(symbol):
    day = api.candles(symbol, 96)
    st.subheader(symbol)
    if day.empty:
        st.info("No candles yet. Load data first (README: Pipeline).")
        return
    change = analysis.price_change(day)
    st.metric("Last close", f"{day['close'].iloc[-1]:,.2f} USDT", f"{change:+.2%} in 24 h")
    st.plotly_chart(charts.sparkline(day), config={"displayModeBar": False}, key=f"spark-{symbol}")

    direction = api.prediction(symbol, "direction")
    volatility = api.prediction(symbol, "volatility")
    features = api.latest_features(symbol) or {}
    left, right = st.columns(2)
    prob_up = direction and direction.get("prob_up")
    left.metric("Next 15 min: up?", "-" if prob_up is None else f"{prob_up:.0%}",
                help="The model's probability that the next candle closes higher. Close to 50 % means "
                     "it does not know, which is the honest answer for 15 minutes ahead.")
    vol = volatility and volatility.get("predicted_vol")
    last_4h = features.get("rv_16")
    right.metric("Next hour: typical move", "-" if vol is None else f"{vol * 100:.2f} %",
                 delta=None if vol is None or not last_4h else f"{vol / last_4h - 1:+.0%} vs last 4 h",
                 delta_color="off",
                 help="Expected volatility: the typical size of one 15-minute move in the next hour, "
                      "compared with the last 4 hours (the baseline).")
    ui.prediction_caption(direction)


symbols = api.symbols()
for symbol, column in zip(symbols, st.columns(max(len(symbols), 1))):
    with column.container(border=True):
        coin_card(symbol)

st.subheader("Data freshness")
stats = api.stats()
if stats.empty:
    st.info("The warehouse is empty.")
else:
    stats = stats[stats["interval"] == "15m"]
    for column, (_, row) in zip(st.columns(max(len(stats), 1)), stats.iterrows()):
        age = analysis.minutes_since_close(row["last_candle"])
        if age <= analysis.FRESH_MINUTES:
            column.badge(f"{row['symbol']}: newest candle closed {ui.fmt_age(age)}", icon=":material/check:",
                         color="green")
        else:
            column.badge(f"{row['symbol']}: newest candle closed {ui.fmt_age(age)}. Is Airflow running?",
                         icon=":material/warning:", color="orange")
    st.dataframe(
        stats, hide_index=True,
        column_order=["symbol", "candles", "first_candle", "last_candle", "min_price", "max_price", "avg_close"],
        column_config={
            "symbol": "Coin", "candles": st.column_config.NumberColumn("Candles", format="%d"),
            "first_candle": st.column_config.DatetimeColumn("First candle (UTC)", format="D MMM YYYY, HH:mm"),
            "last_candle": st.column_config.DatetimeColumn("Newest candle (UTC)", format="D MMM YYYY, HH:mm"),
            "min_price": st.column_config.NumberColumn("Lowest", format="%.2f"),
            "max_price": st.column_config.NumberColumn("Highest", format="%.2f"),
            "avg_close": st.column_config.NumberColumn("Average close", format="%.2f"),
        })

with st.expander("How the data gets here", icon=":material/account_tree:"):
    st.graphviz_chart(charts.PIPELINE_DOT, width="stretch")
    st.markdown(
        "- **Bronze:** the extractor stores Binance candles in MongoDB exactly as they arrive.\n"
        "- **Silver:** the transform cleans them into PostgreSQL (`fact_kline`).\n"
        "- **Gold:** 32 features per candle, what really happened afterwards (`outcomes`), "
        "the model registry and the predictions.\n"
        "- **Airflow** runs these steps every 15 minutes, checks the data quality, and writes fresh "
        "predictions; on Sundays it retrains the models.\n"
        "- **FastAPI** is the only way in: this app never connects to a database.\n"
        "- **Prometheus and Grafana** watch the API itself: requests, error codes and response times.")
