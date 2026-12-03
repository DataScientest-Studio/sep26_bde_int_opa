# OPA – Stage 1 Report: Data Discovery & Organization

**Project:** OPA – Crypto data pipeline and trading bot on Binance data
**Team:** Talgat Melisbekov, Dennis Secic
**Mentor:** Nicolas Fradin
**Stage deadline:** 19 October 2026

> This is the Stage 1 report, kept as it was handed in, apart from the open to-do notes, which are closed below.
> The final report covering the whole project is [final_report.pdf](final_report.pdf).

---

## 1. Introduction

### 1.1 Context

**Technical.** Crypto exchanges produce market data around the clock, both as history (past candles) and as live streams. A trading bot or an analytics tool needs this data collected reliably, stored in a clean and queryable form, and kept up to date automatically. This is a typical Data Engineering problem: ingestion from an external API, storage in several layers, transformation, and later automation and serving through an API.

**Economic.** Binance is one of the largest cryptocurrency exchanges by trading volume. BTC/USDT and SOL/USDT are among its most liquid pairs, which means prices are meaningful and data is available continuously. Decisions based on market data (trading, risk monitoring, reporting) are only as good as the pipeline that delivers the data.

**Scientific.** Predicting short-term price movements is a hard problem; markets are noisy and close to random on short horizons. In this project the model is deliberately simple. The focus is on the data architecture that makes training, prediction and monitoring possible on fresh data.

### 1.2 Objectives

1. Collect historical and live candlestick (OHLCV) data for BTCUSDT and SOLUSDT from the Binance API
2. Store raw data unchanged (bronze) and clean, typed, deduplicated data (silver) in two different databases (NoSQL + relational)
3. Prepare a gold layer for features and model predictions (Stage 2)
4. Design the pipeline so it can run repeatedly and automatically without duplicates (Stage 3)

### 1.3 Team and expertise

| Member | Background | Main responsibilities in Stage 1 |
|---|---|---|
| Talgat Melisbekov | Data Engineer / BI Specialist (Python, SQL, data warehousing, BI), M.Sc. Informatics; active crypto investor | Repo setup, Docker environment, PostgreSQL schema, Mongo → Postgres transformation, UML diagrams |
| Dennis Secic | IT Systems, about 6 years in IT (network + systems administration) | Binance REST and WebSocket extraction into MongoDB, API part of this report |

### 1.4 Similar projects

Two earlier DataScientest cohorts built OPA projects that we reviewed for inspiration:
- One team used the same Binance REST + WebSocket sources with MongoDB, Kafka, Airflow, FastAPI and Dash.
- Another team used the CoinGecko API with PostgreSQL only, storing historical and streaming data in separate tables.

Our approach combines both ideas and adds an explicit **bronze / silver / gold** layering: raw data is kept in MongoDB, cleaned data in PostgreSQL, and one transformation step connects them.

---

## 2. Data sources

### 2.1 Binance REST API (historical data)

- Endpoint: GET https://api.binance.com/api/v3/klines, public market data, no API key needed.
- Parameters used: symbol (BTCUSDT, SOLUSDT), interval=15m, startTime, endTime, limit=1000.
- Limits: at most 1,000 candles per request (default 500). Each request costs 2 units of request weight; limits are counted per IP address, and the current usage comes back in the X-MBX-USED-WEIGHT-1M response header. HTTP 429 means "slow down" (Retry-After says for how long); ignoring it leads to HTTP 418, an IP ban from 2 minutes up to 3 days.
- Pagination: 180 days of 15-minute candles are about 17,280 per symbol, fetched in 18 requests. Each request starts at the open time of the last candle received plus 15 minutes (its close time + 1 ms) and ends at the last finished candle, so a candle that is still running is never stored.
- Reruns: the extractor first looks up the newest candle already in MongoDB and only requests newer ones, so running it again creates no duplicates. This makes it ready for scheduled runs in Stage 3.
- Error handling: network errors are retried up to 5 times; on HTTP 429 or 418 the extractor waits as long as Binance asks; HTTP 451 (location blocked) stops with a clear message.
- Storage: one document per kline in raw_klines (source = "rest"), with the kline array unchanged as payload.
- Real example of one stored document (docs/samples/bronze_rest_example.json):
{
  "symbol": "BTCUSDT",
  "interval": "15m",
  "source": "rest",
  "ingested_at": "2026-10-18T21:32:53.795000+00:00",
  "payload": [
    1776807900000,
    "75452.80000000",
    "75585.88000000",
    "75431.62000000",
    "75549.99000000",
    "66.97828000",
    1776808799999,
    "5057941.93808810",
    11563,
    "46.33728000",
    "3499574.60746230",
    "0"
  ]
}
- Each REST kline is an array with a fixed field order:

| Index | Field | Example type |
|---|---|---|
| 0 | Open time (ms) | integer |
| 1–4 | Open, High, Low, Close | string (decimal) |
| 5 | Volume (base asset) | string |
| 6 | Close time (ms) | integer |
| 7 | Quote asset volume (USDT) | string |
| 8 | Number of trades | integer |
| 9–10 | Taker buy base / quote volume | string |
| 11 | Unused | string |

### 2.2 Binance WebSocket API (live data)

- Stream: wss://stream.binance.com:9443/stream?streams=btcusdt@kline_1m/solusdt@kline_1m: one connection carrying a combined stream for both symbols, no API key needed.
- Message structure: {"stream": "btcusdt@kline_1m", "data": {"e": "kline", "E": <event time>, "s": "BTCUSDT", "k": {...}}}. The candle is in data.k, with one-letter keys: t/T open and close time, o/h/l/c prices, v volume, q quote volume, n number of trades, x closed or not.
- Meaning of k.x: Binance pushes the running candle about every 2 seconds with x = false; the last update of each minute has x = true. The extractor stores only those: one document per finished candle, 2 × 1,440 = 2,880 per day instead of about 86,400 messages.
- Storage: the whole message, unchanged, as payload (source = "websocket").
- Connection limits: a connection lasts at most 24 hours. Binance sends a ping every 20 seconds and disconnects if no pong comes back within a minute; the websocket-client library answers automatically.
- Reconnects: the extractor runs in a loop. When Binance closes the connection, the network drops, or no message arrives for 60 seconds, it waits 5 seconds and connects again. Candles missed during a reconnect can be filled later from the REST API.
- Open question for Stage 2: the live stream uses 1m candles while the history uses 15m. A model trained on 15m candles needs 15m live input, so we will either subscribe to kline_15m as well or resample 1m candles to 15m in the silver/gold layer.
- Real example of one stored document (docs/samples/bronze_websocket_example.json):
{
  "symbol": "BTCUSDT",
  "interval": "1m",
  "source": "websocket",
  "ingested_at": "2026-10-18T21:34:00.085000+00:00",
  "payload": {
    "stream": "btcusdt@kline_1m",
    "data": {
      "e": "kline",
      "E": 1792359240033,
      "s": "BTCUSDT",
      "k": {
        "t": 1792359180000,
        "T": 1792359239999,
        "s": "BTCUSDT",
        "i": "1m",
        "f": 6772782447,
        "L": 6772783976,
        "o": "81028.71000000",
        "c": "81037.65000000",
        "h": "81054.39000000",
        "l": "81028.71000000",
        "v": "11.32457000",
        "n": 1530,
        "x": true,
        "q": "917748.77759240",
        "V": "4.90128000",
        "Q": "397165.50504170",
        "B": "0"
      }
    }
  }
}

### 2.3 Availability and ownership

The data is publicly available through Binance's market data endpoints; no API key is needed for klines. The data belongs to Binance and is used here for educational purposes.

### 2.4 Volume

| Data set | Interval | Period | Expected candles per symbol | Actual (18 Oct 2026) |
|---|---|---|---|---|
| REST history | 15m | ~180 days | 180 × 96 ≈ 17,280 | BTCUSDT: 17,279, SOLUSDT: 17,279 |
| WebSocket live | 1m | continuous | 1,440 per day | BTCUSDT: 2, SOLUSDT: 2 (test sample of 2 minutes) |

With two symbols, the historical load is about 35,000 candles: small in size, but enough to design and test a pipeline that would scale to more symbols and longer periods.

---

## 3. Data architecture

Full diagrams: [architecture.md](architecture.md) (data flow: `data_flow.png`, data model: `data_model.png`).

![Data flow](data_flow.png)

### 3.1 Why bronze / silver / gold

| Layer | Storage | Content | Reason |
|---|---|---|---|
| Bronze | MongoDB, collection `raw_klines` | Binance responses exactly as received + metadata | REST (array) and WebSocket (object) payloads have different shapes; a schema-less store keeps both unchanged. If a bug is found in the transformation, everything can be reprocessed without calling the API again. |
| Silver | PostgreSQL, `fact_kline` + `dim_symbol` | One clean, typed row per candle for all symbols and intervals | Fixed schema, a primary key that prevents duplicates, and SQL for joins and aggregations. |
| Gold | PostgreSQL, `gold_features` + `predictions` | Model features and predictions (Stage 2) | Ready-to-serve tables that FastAPI and Streamlit read directly. |

This also covers the Stage 1 requirement to use both a NoSQL and a relational database, each where it fits best.

### 3.2 Bronze document format

Both extractors write the same document structure, which is the contract between the extraction and transformation steps:

| Field | Type | Description |
|---|---|---|
| `symbol` | string | e.g. `BTCUSDT` |
| `interval` | string | `15m` (REST) or `1m` (WebSocket) |
| `source` | string | `rest` or `websocket` |
| `ingested_at` | datetime (UTC) | when the document was stored |
| `payload` | array / object | raw kline as received |

### 3.3 Relational model

![Data model](data_model.png)

- **`dim_symbol`**: one row per trading pair (`symbol_id`, `symbol`, `base_asset`, `quote_asset`). Adding a new pair is a single insert.
- **`fact_kline`**: one row per candle. Primary key `(symbol_id, interval, open_time)`. Prices and volumes are stored as `NUMERIC` (exact decimals, no floating-point rounding).
- **`gold_features`**: one row per candle with engineered features and the target; same primary key as `fact_kline`.
- **`predictions`**: every model run is kept with `model_version` and `created_at`, so predictions can later be compared with what actually happened.

**How the data sets are linked:** bronze and silver share the business key `(symbol, interval, open_time)`. During transformation, `symbol` is mapped to `dim_symbol.symbol_id`, and all PostgreSQL tables reference `dim_symbol`.

---

## 4. Pre-processing (bronze → silver)

The transformation (`src/data/transform.py`) performs these steps:

1. **Parsing:** REST arrays are mapped by position, WebSocket objects by field name (`t`, `o`, `h`, `l`, `c`, `v`, `q`, `n`, `x`), into the same named columns.
2. **Type conversion:** millisecond timestamps become UTC `TIMESTAMPTZ`; price and volume strings become exact decimals (`Decimal` in Python, `NUMERIC` in PostgreSQL). Floats are avoided because they introduce rounding errors.
3. **Filtering open candles:** a candle whose close time is in the future (REST) or that is not yet closed (`x = false`, WebSocket) is skipped, because its values will still change.
4. **Deduplication:** the same candle can arrive from both sources or from repeated runs; only one row per `(symbol, interval, open_time)` is kept.
5. **Idempotent load:** rows are written with `INSERT ... ON CONFLICT DO UPDATE` (upsert). Running the transformation again never creates duplicates, which is required for scheduled runs in Stage 3.

No normalization or dimensionality reduction is done at this stage. Feature scaling, if needed, belongs to the modeling step in Stage 2.

**Testing:** five unit tests cover the parsing logic (REST, closed and open WebSocket candles, different message shapes, unfinished REST candles) and run automatically in GitHub Actions on every push.

---

## 5. Examples of collected data

Real stored documents of both sources are shown in section 2 and saved in `docs/samples/`
(`bronze_rest_example.json`, `bronze_websocket_example.json`). The row counts per symbol and interval come from this query:

```sql
SELECT s.symbol, f.interval, COUNT(*) AS candles,
       MIN(f.open_time) AS first_candle, MAX(f.open_time) AS last_candle
FROM fact_kline f
JOIN dim_symbol s USING (symbol_id)
GROUP BY s.symbol, f.interval
ORDER BY s.symbol, f.interval;
```

The full six-month load gave 17,280 15-minute candles per symbol (21 May to 17 Nov 2026); the final report has the
statistics of the whole dataset.

---

## 6. Limitations and next steps

**Current limitations**
- The transformation reads the whole bronze collection on every run. This is fine for the current volume; for scheduled runs it will be changed to process only new documents.
- Only two symbols are collected; the schema already supports more.
- Live data depends on a running WebSocket connection; gaps can be filled later from the REST API.

**Next steps (Stage 2, until 2 November)**
- Decision taken: the ML path, with two models (direction and volatility)
- Feature engineering into `gold_features` (returns, moving averages, RSI, volatility, target)
- FastAPI endpoints for candles, statistics and predictions

---

## Appendix: code files

| File | Purpose |
|---|---|
| `docker-compose.yml` | Starts MongoDB and PostgreSQL locally |
| `sql/init.sql` | PostgreSQL schema (silver and gold tables) |
| `src/data/db.py` | Shared database connections |
| `src/data/extract_rest.py` | Binance REST → MongoDB (bronze) |
| `src/data/extract_ws.py` | Binance WebSocket → MongoDB (bronze) |
| `src/data/transform.py` | MongoDB → PostgreSQL (silver) |
| `tests/` | Unit tests run by GitHub Actions |
| `docs/architecture.md` | UML diagrams and design decisions |
