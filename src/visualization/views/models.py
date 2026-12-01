"""Models: the model registry. Which models are in use, how they were trained, how they scored."""
import streamlit as st

import analysis
import api_client as api
import charts

st.title("Models")
st.caption("Every training run registers its models in `model_registry`; exactly one model per task and coin "
           "is active, and the pipeline uses that one. Airflow retrains every Sunday. Source: GET /models.")

table = analysis.models_table(api.models())
if table.empty:
    st.info("No models yet. Train them: `python src/models/train_model.py --activate`, or start the "
            "`opa_retrain_weekly` DAG in Airflow.")
    st.stop()

COLUMNS = {
    "symbol": "Coin",
    "model": "Model",
    "test_score": st.column_config.NumberColumn("Test score", format="%.4f"),
    "baseline_score": st.column_config.NumberColumn("Baseline", format="%.4f"),
    "beats_baseline": st.column_config.CheckboxColumn("Beats baseline"),
    "improvement": st.column_config.NumberColumn("Improvement", format="percent"),
    "trained_on": "Trained on",
    "test_from": "Tested from",
    "n_test": st.column_config.NumberColumn("Test candles", format="%d"),
    "trained_at": st.column_config.DatetimeColumn("Trained (UTC)", format="D MMM YYYY, HH:mm"),
    "version": "Version",
    "task": "Task",
    "active": st.column_config.CheckboxColumn("Active"),
}

TASKS = {
    "direction": ("Direction", "Classification: will the next 15-minute candle close higher? Scored with AUC "
                  "(0.5 = coin flip, higher is better)."),
    "volatility": ("Volatility", "Regression: how strongly will the price move in the next hour? Scored with "
                   "RMSE, the typical size of the error (lower is better), against \"the next hour is like the "
                   "last four\"."),
}

active = table[table["active"]]
for task, (title, explanation) in TASKS.items():
    rows = active[active["task"] == task]
    st.subheader(title)
    st.caption(explanation)
    if rows.empty:
        st.info("No active model for this task.")
        continue
    left, right = st.columns([3, 2])
    order = ["symbol", "model", "test_score", "baseline_score", "beats_baseline", "trained_on", "n_test", "version"]
    config = dict(COLUMNS)
    if task == "volatility":
        order.insert(5, "improvement")
        rows = rows.assign(test_score=rows["test_score"] * 100, baseline_score=rows["baseline_score"] * 100)
        config["test_score"] = st.column_config.NumberColumn("Test RMSE", format="%.3f %%")
        config["baseline_score"] = st.column_config.NumberColumn("Baseline RMSE", format="%.3f %%")
    else:
        config["test_score"] = st.column_config.NumberColumn("Test AUC", format="%.3f")
        config["baseline_score"] = st.column_config.NumberColumn("Baseline AUC", format="%.3f")
    left.dataframe(rows, hide_index=True, column_order=order, column_config=config)
    right.plotly_chart(charts.score_bars(table, task), key=f"bars-{task}")

st.divider()
if st.toggle("Show every registered version", key="all-versions"):
    st.dataframe(table, hide_index=True, column_config=COLUMNS,
                 column_order=["task", "symbol", "active", "model", "test_score", "baseline_score", "trained_at",
                               "version"])
st.caption("Scores come from the test part of each training run: the newest 15 % of the data, which the model "
           "never saw while it was trained or chosen. The 'shared' models (coin ALL) are trained on both coins "
           "for comparison and are not used.")
