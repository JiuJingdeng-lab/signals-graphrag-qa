"""Offline smoke tests (zero API calls required)."""

import csv
from pathlib import Path

from src.llm_client import make_cache_key


def test_make_cache_key_is_deterministic() -> None:
    k1 = make_cache_key("embed", {"model": "BAAI/bge-m3", "text": "Fourier Transform"})
    k2 = make_cache_key("embed", {"text": "Fourier Transform", "model": "BAAI/bge-m3"})
    k3 = make_cache_key("embed", {"model": "BAAI/bge-m3", "text": "Laplace Transform"})
    assert k1 == k2
    assert k1 != k3


def test_aliases_csv_is_valid() -> None:
    path = Path("data/aliases.csv")
    assert path.exists()
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 15
    for row in rows:
        assert row["canonical"].strip()
        assert row["aliases"].strip()
