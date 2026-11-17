"""Send a mix of API requests so the Grafana dashboard has something to show (demo / smoke test).

Owner: Talgat  (Stage 4)

Mostly normal calls (200), plus a few on purpose: an unknown symbol (404) and invalid
parameters (422), so the status-code and error panels are not empty.

Run from the repo root while docker compose is up:
    python src/monitoring/traffic.py                 # 2 minutes, ~5 requests per second
    python src/monitoring/traffic.py --seconds 30 --rate 10
"""
import argparse
import random
import time

import requests

CALLS = [
    ("/health", {}), ("/ready", {}), ("/symbols", {}), ("/stats", {}),
    ("/candles", {"symbol": "BTCUSDT", "limit": 96}), ("/candles", {"symbol": "SOLUSDT", "limit": 96}),
    ("/features/latest", {"symbol": "BTCUSDT"}),
    ("/predict/BTCUSDT", {}), ("/predict/SOLUSDT", {}), ("/predict/BTCUSDT", {"task": "volatility"}),
]
BAD_CALLS = [
    ("/candles", {"symbol": "ETHUSDT"}),      # 404: no data for this symbol
    ("/candles", {"limit": 5000}),            # 422: above the maximum
    ("/predict/BTCUSDT", {"task": "moon"}),   # 422: unknown task
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--rate", type=float, default=5, help="requests per second")
    args = parser.parse_args()

    counts, end = {}, time.time() + args.seconds
    while time.time() < end:
        path, params = random.choice(BAD_CALLS) if random.random() < 0.1 else random.choice(CALLS)
        try:
            status = requests.get(args.url + path, params=params, timeout=5).status_code
        except requests.RequestException:
            status = "no answer"
        counts[status] = counts.get(status, 0) + 1
        time.sleep(1 / args.rate)
    print("responses by status:", dict(sorted(counts.items(), key=str)))


if __name__ == "__main__":
    main()
