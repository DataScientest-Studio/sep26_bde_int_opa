"""Basic repository checks: the files the whole stack is built from exist."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_schema_file_exists():
    assert (ROOT / "sql" / "init.sql").is_file()


def test_compose_file_exists():
    assert (ROOT / "docker-compose.yml").is_file()
