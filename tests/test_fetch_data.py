"""fetch_data.py: asteroids.csv is replaced only by a complete download (no network, no key)."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fetch_data as F  # noqa: E402


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Page 0 is cached; page 1 is not. An earlier asteroids.csv exists."""
    monkeypatch.setattr(F, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(F, "CSV", tmp_path / "asteroids.csv")
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    monkeypatch.setenv("NASA_API_KEY", "FAKEKEY")
    monkeypatch.setattr(sys, "argv", ["fetch_data.py", "--last-page", "1"])
    F.CACHE.mkdir()
    write_page(0)
    F.CSV.write_text("earlier complete data")
    return tmp_path


def write_page(n):
    (F.CACHE / f"page_{n:03d}.json").write_text(json.dumps({"near_earth_objects": [{"id": str(n)}]}))


def test_stopped_download_keeps_the_earlier_csv(folder, monkeypatch):
    def fail(*a, **k):
        raise F.requests.ConnectionError("no network")
    monkeypatch.setattr(F.requests.Session, "get", fail)
    with pytest.raises(SystemExit) as e:
        F.main()
    assert e.value.code == 1
    assert F.CSV.read_text() == "earlier complete data"


def test_complete_download_replaces_the_csv(folder):
    write_page(1)
    F.main()
    assert pd.read_csv(F.CSV)["id"].tolist() == [0, 1]
