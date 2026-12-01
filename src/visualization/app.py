"""OPA front-end (Stage 4): Streamlit, fed only by the OPA API.

Run from the repo root (the API must be running, see README):
    streamlit run src/visualization/app.py            # http://localhost:8501
In docker-compose the service `streamlit` runs it, with API_URL=http://api:8000.

Pages (src/visualization/views/):
    Overview      latest price, prediction and data freshness per coin; how the pipeline fits together
    Market        candlestick chart with volume, newest gold features
    Predictions   past predictions next to what really happened, and how good they were
    Models        the model registry: active models, test scores against their baselines
"""
from pathlib import Path

import streamlit as st

import api_client as api

HERE = Path(__file__).resolve().parent     # absolute: the pages are found however the app is started

st.set_page_config(page_title="OPA CryptoBot", page_icon=":material/monitoring:", layout="wide")

pages = st.navigation([
    st.Page(HERE / "views" / "overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page(HERE / "views" / "market.py", title="Market", icon=":material/candlestick_chart:"),
    st.Page(HERE / "views" / "predictions.py", title="Predictions", icon=":material/insights:"),
    st.Page(HERE / "views" / "models.py", title="Models", icon=":material/model_training:"),
])

with st.sidebar:
    status = api.status()
    if status["api"] and status["database"]:
        st.badge("API and database online", icon=":material/check_circle:", color="green")
    if st.button("Refresh data", icon=":material/refresh:"):
        api.clear_cache()
        st.rerun()
    st.caption(f"All data comes from the OPA API: [{api.API_PUBLIC_URL}/docs]({api.API_PUBLIC_URL}/docs)")
    st.caption(f"Health of the API (requests, errors, response times): [Grafana]({api.GRAFANA_URL})")

if not status["api"]:
    st.error(f"{status['error']}\n\nStart the stack with `docker compose up -d`, or set `API_URL`.",
             icon=":material/cloud_off:")
    st.stop()
if not status["database"]:
    st.error("The API is running, but it cannot reach PostgreSQL. Check `docker compose ps`.",
             icon=":material/database:")
    st.stop()

pages.run()
