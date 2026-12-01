"""CI smoke test, step 1: fill the silver layer with synthetic candles, so the rest of the pipeline can run
without Binance (GitHub's runners are in the US, where api.binance.com answers HTTP 451).

Writes N candles per symbol into fact_kline (source 'synthetic'), ending with the last closed 15-minute candle.
Prices follow a random walk whose volatility drifts slowly, so calm and busy phases alternate like in real data.
Then CI runs the real scripts on top: build_features.py, train_model.py --activate, predict_model.py --all --backfill.

    python tests/smoke/seed_silver.py [N]        # default 3000 candles per symbol (about a month)
"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from psycopg2.extras import execute_values

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "data"))
from db import get_pg_connection  # noqa: E402

CANDLE = timedelta(minutes=15)
START_PRICE = {"BTCUSDT": 90000.0, "SOLUSDT": 140.0}

INSERT_SQL = """
INSERT INTO fact_kline (symbol_id, interval, open_time, close_time, open, high, low, close,
                        volume, quote_volume, trades, source)
VALUES %s
ON CONFLICT (symbol_id, interval, open_time) DO NOTHING;
"""


def synthetic_candles(symbol_id, start_price, n, last_open, seed):
    rng = np.random.default_rng(seed)
    log_vol = np.empty(n)
    log_vol[0] = np.log(0.002)
    for i in range(1, n):                                     # volatility clusters: AR(1) on its logarithm
        log_vol[i] = 0.98 * log_vol[i - 1] + 0.02 * np.log(0.002) + rng.normal(0, 0.08)
    vol = np.exp(log_vol)
    returns = rng.normal(0, vol)
    close = start_price * np.exp(np.cumsum(returns))
    open_ = np.concatenate([[start_price], close[:-1]])
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol / 2)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol / 2)))
    volume = np.exp(rng.normal(5, 0.3, n)) * vol / 0.002          # busier when the price moves more
    rows = []
    for i in range(n):
        t = last_open - CANDLE * (n - 1 - i)
        prices = [round(float(x), 8) for x in (open_[i], high[i], low[i], close[i], volume[i], volume[i] * close[i])]
        rows.append((symbol_id, "15m", t, t + CANDLE - timedelta(milliseconds=1), *prices,
                     int(volume[i] * 10), "synthetic"))          # plain floats: psycopg2 cannot write numpy types
    return rows


def main(n=3000):
    now = datetime.now(timezone.utc)
    current = now.replace(minute=now.minute - now.minute % 15, second=0, microsecond=0)
    last_open = current - CANDLE                              # the newest candle that has closed
    conn = get_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT symbol, symbol_id FROM dim_symbol ORDER BY symbol;")
            symbols = dict(cur.fetchall())
            for seed, (symbol, symbol_id) in enumerate(symbols.items()):
                rows = synthetic_candles(symbol_id, START_PRICE.get(symbol, 100.0), n, last_open, seed)
                execute_values(cur, INSERT_SQL, rows, page_size=1000)
                print(f"{symbol}: {len(rows)} synthetic candles up to {last_open:%Y-%m-%d %H:%M} UTC")
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
