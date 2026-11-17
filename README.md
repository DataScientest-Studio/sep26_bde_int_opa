# OPA – Crypto Data Pipeline (Binance)

DataScientest Data Engineering project (sep26_bde_int_opa).

## Architecture

```
Binance REST (history) ─┐
                        ├─> MongoDB: raw_klines   (BRONZE, raw data as received)
Binance WebSocket (live)┘          │
                                   ▼  transform.py
                         PostgreSQL: fact_kline    (SILVER, clean candles)
                                   │
                                   ▼
                         PostgreSQL: gold_features, outcomes, model_registry, predictions (GOLD)
                                   │
                                   ▼
                         FastAPI ──> Streamlit
```

- **Assets:** BTCUSDT, SOLUSDT
- **REST:** 15m candles, ~6 months history
- **WebSocket:** 1m live candles

Detailed UML diagrams (data flow + data model) and design decisions: [docs/architecture.md](docs/architecture.md)

## Local setup

Requirements: Docker, Python 3.10+

```bash
git clone https://github.com/DataScientest-Studio/sep26_bde_int_opa.git
cd sep26_bde_int_opa
cp .env.example .env
docker compose up -d --build         # starts Postgres + Mongo + API (rebuilds the API image)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/data/db.py                # checks that both databases are reachable
```

Each of us runs the databases locally. Data is never committed to git.

### Pipeline

Airflow runs it automatically (see below). To run it by hand:

```bash
python src/data/extract_rest.py          # Binance REST  -> Mongo raw_klines   (bronze)
python src/data/transform.py             # Mongo         -> fact_kline         (silver)
python src/features/build_features.py    # fact_kline    -> gold_features, outcomes (gold)
python src/models/train_model.py --activate   # train, register and activate the models (direction + volatility)
python src/models/predict_model.py --all      # write the newest predictions per symbol for the API
```

The notebooks `01_train_direction.ipynb` and `02_train_volatility.ipynb` do the training step by step with explanations
(`pip install jupyter`, then pick the `.venv` kernel). Model files are written to `models/<task>/<symbol>/`
and are not committed: each of us trains locally against their own database, and `model_registry` records
which file belongs to which model. The API never loads them; it reads what `predict_model.py` wrote to `predictions`.

### Airflow (batch pipeline, Stage 3)

`docker compose up -d --build` also starts Airflow (LocalExecutor, own metadata Postgres: service `airflow-db`).
Give Docker Desktop at least 4 GB of memory (Settings > Resources).
UI: http://localhost:8080 (user `admin`, password `admin` - local only).

DAG `opa_pipeline_15m` runs at minute 1, 16, 31 and 46 of every hour, one minute after each 15m candle closes:

```
extract_rest_bronze -> transform_silver -> build_features_gold -> check_quality -> predict
```

Each task runs one project script unchanged, so the DAG is exactly the manual pipeline above.
`predict` writes the newest prediction of every active model into `predictions`, which the API reads; it only runs
after `check_quality` passed. Before the first training there is no active model, and `predict` writes nothing.

DAG `opa_retrain_weekly` (Sunday 03:30 UTC) retrains both models with `train_model.py --activate`, then runs `predict`.
Trigger it once by hand after the first data load (Airflow UI: the play button), so the pipeline has models to use.
Models trained in the notebooks on your PC work too: `./models` is mounted into the Airflow containers, and the
Airflow image uses the same scikit-learn version as `requirements.txt` (and numpy 2), so the files load in both places.
`check_quality` fails the run if the newest candle is older than 45 minutes, if any candle has no
gold feature row, or if outcomes lag behind. Failed tasks are retried twice, runs never overlap,
and old runs are not backfilled (`extract_rest.py` fills gaps by itself).

Notes:
- The pipeline only runs while the machine is awake and Docker is running; after a pause the next run catches up.
- Pause the DAG in the UI before running the scripts by hand, so two runs don't overlap.
- Don't keep `extract_ws.py` running next to Airflow for now: `transform.py` reads the whole `raw_klines`
  collection every run, and the WebSocket adds a document every ~2 s. (Planned: incremental transform.)

### API

Runs in Docker (`opa_api`, port 8000). For local development with auto-reload, stop the container first
(`docker compose stop api`) or use another port: `uvicorn src.api.main:app --reload --port 8001`.
Interactive docs: http://localhost:8000/docs

| Endpoint | Returns |
|---|---|
| `GET /health` | `{"status": "ok"}` if the process is up |
| `GET /ready` | 200 if PostgreSQL answers, 503 otherwise |
| `GET /symbols` | trading pairs |
| `GET /candles?symbol=BTCUSDT&interval=15m&limit=96` | newest closed candles, oldest first (max 2000) |
| `GET /stats` | count, period, min/max/avg price per symbol |
| `GET /features/latest?symbol=BTCUSDT` | newest gold feature row |
| `GET /predict/{symbol}?task=direction\|volatility` | newest prediction of the active model, or a naive baseline (`source: "baseline"`) while no model is active; `stale: true` if the model's prediction is older than the newest candle |
| `GET /predict?symbol=BTCUSDT&task=direction` | same, symbol as query parameter |

### Monitoring (Grafana, Stage 4)

`docker compose up -d` also starts **Prometheus** (http://localhost:9090) and **Grafana** (http://localhost:3000,
opens without login; admin: `admin` / `admin`, local only).

```
FastAPI  --GET /metrics-->  Prometheus (every 10 s)  -->  Grafana dashboard "OPA API health"
```

- The API exposes `GET /metrics` (`prometheus-fastapi-instrumentator`): every request is counted per endpoint,
  method and exact status code, and timed. Not counted: `/metrics` (the scrapes) and `/health` (the Docker
  healthcheck), so the dashboard shows real traffic only.
- Prometheus scrapes it every 10 s (`monitoring/prometheus/prometheus.yml`) and keeps 15 days.
- Grafana loads the data source and the dashboard from files at start-up (`monitoring/grafana/`), so nothing has
  to be clicked together: API up, requests per second, 4xx / 5xx error rates, average and p95 response time,
  traffic per endpoint and per status code, and a request count table.
- To fill the dashboard with traffic for a demo: `python src/monitoring/traffic.py` (2 min, includes a few
  deliberate 404 / 422 calls).

## Mongo document format (bronze contract)

Collection: `raw_klines`. Every extractor writes documents in this format:

| Field | Type | Example |
|---|---|---|
| `symbol` | string | `"BTCUSDT"` |
| `interval` | string | `"15m"` |
| `source` | string | `"rest"` or `"websocket"` |
| `ingested_at` | datetime (UTC) | `2026-10-16T13:00:00Z` |
| `payload` | array / object | raw kline as received (array from REST, object from WebSocket) |

Do not change this format without telling the team first.

## Repo structure

Based on the DataScientest template (cookiecutter data science).

```
├── docker-compose.yml        # Postgres + Mongo + API + Prometheus + Grafana + Airflow
├── docker/
│   ├── api.Dockerfile        # API image
│   └── airflow.Dockerfile    # Airflow image (official image + our libraries)
├── monitoring/               # Prometheus config, Grafana data source + dashboard  (Talgat, Stage 4)
├── airflow/dags/
│   ├── opa_pipeline.py       # batch DAG: bronze -> silver -> gold -> quality -> predict  (Talgat, Stage 3)
│   └── opa_retrain.py        # weekly DAG: retrain + activate the models, then predict  (Dennis, Stage 3)
├── .dockerignore
├── .env.example              # copy to .env (never commit .env)
├── requirements.txt
├── sql/
│   ├── init.sql              # Postgres schema (silver + gold)
│   └── queries/              # reusable SQL used by the API, features and report
├── src/
│   ├── data/
│   │   ├── db.py             # shared DB connections
│   │   ├── extract_rest.py   # bronze: history            (Dennis)
│   │   ├── extract_ws.py     # bronze: live               (Dennis)
│   │   ├── check_bronze.py   # bronze checks + samples    (Dennis)
│   │   └── transform.py      # silver: Mongo -> Postgres  (Talgat)
│   ├── features/
│   │   └── build_features.py # gold: fact_kline -> gold_features (Talgat, Stage 2)
│   ├── models/
│   │   ├── train_model.py    # train + register the models: direction, volatility (Dennis)
│   │   └── predict_model.py  # predictions -> table read by the API (Dennis)
│   ├── api/
│   │   └── main.py           # FastAPI                    (Talgat, Stage 2)
│   ├── monitoring/
│   │   └── traffic.py        # demo traffic for the Grafana dashboard  (Talgat, Stage 4)
│   ├── pipeline/
│   │   └── check_quality.py  # data quality gate, last DAG task (Talgat, Stage 3)
│   └── visualization/        # Streamlit / charts         (Stage 4)
├── models/                   # saved model artifacts (ignored by git)
├── notebooks/
│   ├── 01_train_direction.ipynb  # direction model, step by step  (Dennis, Stage 2)
│   └── 02_train_volatility.ipynb # volatility model, step by step (Dennis, Stage 3)
├── tests/
├── docs/                     # UML, report, data samples
├── reports/figures/
└── scratch/                  # personal experiments, ignored by git (see scratch/README.md)
```

## Working rules

- **Shared code** lives in `src/`, `sql/`, `tests/`, `docs/` and goes through a pull request.
- **Personal experiments** go to `scratch/`: the folder is in `.gitignore`, so nothing there is ever committed.
  Need to test someone else's script with changes? Copy it to `scratch/` first, never edit their file.
- **More personal ignores** (a local tool, a data dump outside `scratch/`): add the path to `.git/info/exclude`.
  It works like `.gitignore` but stays on your machine and is never pushed.
- **Secrets and data** never go to git: `.env`, model files (`*.joblib`, `*.pkl`) and databases are ignored.
- **Contracts between our parts** are written down here or in the code: the Mongo document format (above),
  the `gold_features` columns (`sql/init.sql`) and the `predict()` output (`src/api/main.py`).

## Git workflow

- `master` always works; no direct pushes
- one branch per task: `feature/extract-rest`, `feature/postgres-schema`, ...
- small commits, clear messages
- pull request -> review by the other -> merge
- before a new task: `git checkout master && git pull`
