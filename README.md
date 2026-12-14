# OPA CryptoBot: crypto data pipeline (Binance)

Liora Data Engineering project (`sep26_bde_int_opa`), September to December 2026.
Team: Talgat Melisbekov and Dennis Secic. Mentor: Nicolas Fradin.

The project collects 15-minute candles for Bitcoin and Solana from Binance and stores them in three layers
(MongoDB bronze, PostgreSQL silver and gold). It computes 32 features per candle and forecasts the direction of the next
candle and the volatility of the next hour. A FastAPI service, a Streamlit app and a Grafana dashboard show the results.
Airflow runs the pipeline every 15 minutes, and GitHub Actions tests every change.

**Documents:** [Final report](docs/final_report.pdf) · [Defense slides](docs/defense_slides.pdf) ·
[Stage 1 report](docs/report_stage1.md) · [Architecture and UML](docs/architecture.md) · [Design decisions](docs/decisions.md)

**Results** on the test month (21 Oct to 17 Nov 2026, never used for training or model choice):

- **Volatility:** the model's error (RMSE) is 15–17 % below the persistence baseline's.
- **Direction:** the model reaches a test AUC of 0.51, which is chance level.

Details are in chapter 4 of the final report.

## Quick start

```bash
git clone https://github.com/DataScientest-Studio/sep26_bde_int_opa.git
cd sep26_bde_int_opa
cp .env.example .env
docker compose up -d --build
```

| Service | Address |
|---|---|
| Streamlit front-end | http://localhost:8501 |
| API and its docs | http://localhost:8000/docs |
| Airflow | http://localhost:8080 (`admin` / `admin`, local only) |
| Grafana | http://localhost:3000 |
| Prometheus | http://localhost:9090 |

On the first start:

1. The first run of `opa_pipeline_15m` loads the last 180 days from Binance.
2. Then trigger `opa_retrain_weekly` once in the Airflow UI (the play button), so the pipeline has models to use.

The sections below explain each part in detail.

## Architecture

```
Binance REST (history) ─┐
                        ├─> MongoDB: raw_klines                        BRONZE  raw data as received
Binance WebSocket (live)┘          │ transform.py
                                   ▼
                         PostgreSQL: fact_kline, dim_symbol            SILVER  clean candles
                                   │ build_features.py
                                   ▼
                         PostgreSQL: gold_features, outcomes           GOLD    features, what really happened
                                   │ train_model.py, predict_model.py
                                   ▼
                         PostgreSQL: model_registry, predictions       GOLD    models, forecasts
                                   │ SQL, read-only
                                   ▼
                         FastAPI ──────────────> Streamlit (4 pages, data only through the API)
                            │ GET /metrics
                            ▼
                         Prometheus ───────────> Grafana (dashboard "OPA API health")
```

- **Airflow** runs every step from extract to predict every 15 minutes, and retrains the models every Sunday.
- **Docker Compose** runs all ten services; **GitHub Actions** tests every push and publishes the tested images to Docker Hub on every merge.
- **Assets:** BTCUSDT and SOLUSDT.
- **REST:** 15-minute candles, the last 180 days, then catch-up on every run.
- **WebSocket:** live candles (`WS_INTERVAL`, default 1m).

Detailed UML diagrams (data flow + data model): [docs/architecture.md](docs/architecture.md). Design decisions: [docs/decisions.md](docs/decisions.md)

## Local setup (development)

Requirements: Docker, Python 3.10+

```bash
git clone https://github.com/DataScientest-Studio/sep26_bde_int_opa.git
cd sep26_bde_int_opa
cp .env.example .env
docker compose up -d --build         # starts Postgres, Mongo, API, Streamlit, Prometheus, Grafana, Airflow (rebuilds the images)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-frontend.txt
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
python src/models/predict_model.py --all --backfill   # once after training: also the history since the training period
```

`--backfill` writes predictions for every candle after each active model's training period (`train_end` in
`model_registry`). The model never saw those candles, so they are out-of-sample, like its test part; they give
the prediction history (API `/predictions/history`, Streamlit page *Predictions*) data right away instead of
after days of 15-minute runs. The weekly retrain DAG runs it after every retraining.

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

DAG `opa_retrain_weekly` (Sunday 03:30 UTC) retrains both models with `train_model.py --activate`, then runs
`predict_model.py --all --backfill`.
Trigger it once by hand after the first data load (Airflow UI: the play button), so the pipeline has models to use.
Models trained in the notebooks on your PC work too: `./models` is mounted into the Airflow containers, and the
Airflow image uses the same scikit-learn version as `requirements.txt` (and numpy 2), so the files load in both places.
`check_quality` fails the run if the newest candle is older than 45 minutes, if any candle has no
gold feature row, or if outcomes lag behind. Failed tasks are retried twice, runs never overlap,
and old runs are not backfilled (`extract_rest.py` fills gaps by itself).

Check that both DAGs load (no pytest needed): `docker compose exec airflow-scheduler airflow dags list-import-errors`.
The DAG tests (`tests/test_dags.py`) need Airflow, so a normal `pytest` run skips them; CI runs them inside the Airflow
image. The same on your PC, after `docker compose build`:

```bash
docker run --rm -v "${PWD}:/opt/airflow/opa" -w /opt/airflow/opa opa-airflow:local bash -c "pip install -q pytest && python -m pytest -q -p no:cacheprovider tests/test_dags.py"
```

Model versions look like `20261127T101825Z-71010fa`: training time (UTC) + the commit of the code. The Airflow
containers have no git, so `./.git` is mounted read-only and `train_model.py` reads the commit from its files.

Notes:
- The pipeline only runs while the machine is awake and Docker is running; after a pause the next run catches up.
- Pause the DAG in the UI before running the scripts by hand, so two runs don't overlap.
- Don't keep `extract_ws.py` running next to Airflow for now: `transform.py` reads the whole `raw_klines`
  collection every run, and the WebSocket adds one document per coin every minute. (Planned: incremental transform.)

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
| `GET /predictions/history?symbol=BTCUSDT&task=volatility&limit=672` | past predictions, one per candle, oldest first, next to what really happened (`realized_*` null until known) |
| `GET /models?task=direction&active_only=true` | trained models from `model_registry`, newest first, with their test scores |

### Streamlit (front-end, Stage 4)

Runs in Docker (`opa_streamlit`): **http://localhost:8501**. It gets every number through the API (`API_URL`,
in compose `http://api:8000`) and never connects to a database.

| Page | Shows | API endpoints |
|---|---|---|
| Overview | price, 24 h change and both predictions per coin; data freshness; how the pipeline fits together | `/candles`, `/predict`, `/features/latest`, `/stats` |
| Market | candlestick chart with volume (1 day to 3 weeks), newest gold features | `/candles`, `/features/latest` |
| Predictions | past predictions next to what really happened: direction hit rate and AUC, volatility against the baseline | `/predict`, `/predictions/history` |
| Models | active models per task and coin, test scores against their baselines, every registered version | `/models` |

Local development with auto-reload (API running on port 8000):

```bash
pip install -r requirements-frontend.txt
streamlit run src/visualization/app.py      # http://localhost:8501 (stop the container first, or add --server.port 8502)
```

Code: `src/visualization/app.py` (navigation, API status), `views/` (one file per page), `api_client.py` (the only
place that talks to the API, answers cached for 60 s), `analysis.py` (scores, tested), `charts.py` (Plotly figures).
Tests: `tests/test_frontend.py` runs every page against a fake API.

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

## CI/CD (GitHub Actions, Stage 4)

| Workflow | Runs on | Jobs |
|---|---|---|
| `.github/workflows/ci.yaml` | every push to a branch, every pull request | **lint** (flake8, settings in `.flake8`) · **test** (pytest, all unit tests) · **dags** (Airflow image built, `tests/test_dags.py` run inside it) · **stack** (API + Streamlit images built and started with Postgres, Prometheus and Grafana; smoke test below) |
| `.github/workflows/release.yaml` | every push to `master` (= every merged pull request) | the whole CI workflow first, then **publish**: build the API, Streamlit and Airflow images and push them to Docker Hub |

**Smoke test** (job *stack*): it starts the real containers and runs the real scripts, without Binance.
`tests/smoke/seed_silver.py` writes a month of synthetic candles into `fact_kline`; then `build_features.py`,
`train_model.py --activate` and `predict_model.py --all --backfill` fill the gold layer; then CI checks the API
answers (`curl` + `jq`), starts Prometheus and Grafana and checks that Prometheus scrapes the API and Grafana has
its dashboard, and runs every Streamlit page inside its container against that API (`tests/smoke/check_streamlit.py`).
It tests what unit tests cannot: that the images start, find each other by service name, and work together on real
tables.

**Docker Hub:** the images are pushed as `$DOCKERHUB_USERNAME/opa-api`, `$DOCKERHUB_USERNAME/opa-streamlit` and
`$DOCKERHUB_USERNAME/opa-airflow`, tagged
`latest` and `sha-<commit>`. The workflow needs two repository secrets (GitHub: *Settings > Secrets and variables >
Actions*): `DOCKERHUB_USERNAME` (lower case) and `DOCKERHUB_TOKEN` (Docker Hub: *Account settings > Personal access
tokens*, permission *Read & Write*). Without them the release still builds the images and only skips the push, with a
warning in the run.

Before you push, the same checks on your PC:

```bash
pip install flake8 pytest
flake8 .                 # code style, settings in .flake8
python -m pytest -q      # unit tests
```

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

Based on the Liora project template (cookiecutter data science).

```
├── .github/workflows/
│   ├── ci.yaml               # every branch and PR: lint, tests, DAG tests, images, smoke test  (Dennis, Stage 4)
│   └── release.yaml          # master: the same checks, then the images to Docker Hub           (Dennis, Stage 4)
├── .flake8                   # code-style settings for flake8 (CI and local)
├── docker-compose.yml        # Postgres + Mongo + API + Streamlit + Prometheus + Grafana + Airflow
├── docker/
│   ├── api.Dockerfile        # API image
│   ├── streamlit.Dockerfile  # front-end image                 (Dennis, Stage 4)
│   └── airflow.Dockerfile    # Airflow image (official image + our libraries)
├── monitoring/               # Prometheus config, Grafana data source + dashboard  (Talgat, Stage 4)
├── airflow/dags/
│   ├── opa_pipeline.py       # batch DAG: bronze -> silver -> gold -> quality -> predict  (Talgat, Stage 3)
│   └── opa_retrain.py        # weekly DAG: retrain + activate the models, then predict  (Dennis, Stage 3)
├── .dockerignore
├── .env.example              # copy to .env (never commit .env)
├── requirements.txt
├── requirements-frontend.txt # Streamlit + Plotly (own file: the API image stays small)
├── .streamlit/config.toml    # Streamlit settings
├── sql/
│   ├── init.sql              # Postgres schema (silver + gold)
│   └── queries/              # one SQL file per API query, plus the training dataset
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
│   │   └── check_quality.py  # data quality gate, runs before predict (Talgat, Stage 3)
│   └── visualization/        # Streamlit front-end        (Dennis, Stage 4)
│       ├── app.py            # entry point: navigation, API status
│       ├── views/            # one file per page: overview, market, predictions, models
│       ├── api_client.py     # the only place that talks to the API
│       ├── analysis.py       # scores shown on the pages (hit rate, AUC, RMSE vs baseline)
│       └── charts.py         # Plotly figures
├── models/                   # saved model artifacts (ignored by git)
├── notebooks/
│   ├── 01_train_direction.ipynb  # direction model, step by step  (Dennis, Stage 2)
│   └── 02_train_volatility.ipynb # volatility model, step by step (Dennis, Stage 3)
├── tests/                    # unit tests (pytest); tests/smoke/: the CI smoke test of the running stack
├── docs/                     # final report, defense slides, Stage 1 report, UML, decisions, bronze samples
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
