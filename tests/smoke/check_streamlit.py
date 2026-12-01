"""CI smoke test, last step: run every Streamlit page against the real API, inside the Streamlit container.

    docker compose exec -T streamlit python - < tests/smoke/check_streamlit.py

Uses Streamlit's AppTest, so no browser is needed. A page passes if it ran without an exception or an error
box, shows its own title, and has no "no data yet" box (the warehouse was filled before this step).
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

PAGES = {
    "views/overview.py": "OPA CryptoBot",
    "views/market.py": "Market",
    "views/predictions.py": "Predictions",
    "views/models.py": "Models",
}

failed = []
for page, title in PAGES.items():
    at = AppTest.from_file(str(Path("src/visualization/app.py").resolve()), default_timeout=60)
    at.switch_page(page)
    at.run()
    problems = [e.value for e in at.exception] + [e.value for e in at.error] + [i.value for i in at.info]
    titles = [t.value for t in at.title]
    ok = not problems and titles[:1] == [title]
    print(f"{'ok  ' if ok else 'FAIL'} {page:24} title={titles[:1]} charts={len(at.get('plotly_chart'))} "
          f"metrics={len(at.metric)}" + (f" problems={problems}" if problems else ""))
    if not ok:
        failed.append(page)

sys.exit(f"{len(failed)} page(s) failed: {failed}" if failed else 0)
