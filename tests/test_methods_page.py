"""The methods page is public, and it has to say the things the code does.

Ten firms were sent the demo link before this page existed. A stranger landing
on it needs to know how a flag is decided and who the product is not for, in
the product's own words rather than a README buried in a repository. These
tests hold the page to the code: every rule family the detector emits has to be
named on it, the model has to be described as provisional, and the things the
owner insisted stay private must not appear.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

PAGE = Path(__file__).resolve().parents[1] / "app" / "static" / "methods.html"


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("PERSISTENCE_PATH", str(tmp_path / "cache.sqlite3"))
    monkeypatch.setenv("ANALYTICS_DB_PATH", str(tmp_path / "analytics.sqlite3"))
    monkeypatch.setenv("ADMIN_KEY", "test-key")
    return TestClient(create_app())


def page_text() -> str:
    return PAGE.read_text()


def test_the_page_is_served(client) -> None:
    response = client.get("/methods")
    assert response.status_code == 200
    assert "Methods - Skelf" in response.text


def test_every_rule_family_the_detector_emits_is_named_on_the_page() -> None:
    """The page promises the named checks, so the names have to match the code."""

    text = page_text().lower()
    for phrase in (
        "peeling chains",
        "splitters and fan-out",
        "mixer and bridge interaction",
        "flash-loan-funded transfers",
        "liquidity drains",
        "exchange touchpoints",
    ):
        assert phrase in text, phrase


def test_it_says_the_model_is_provisional_and_what_it_does_not_do() -> None:
    text = page_text().lower()
    assert "provisional" in text
    assert "does not decide anything" in text
    assert "false positives" in text
    # The page used to promise an unvalidated ranking on TRON. The report no
    # longer ranks TRON at all, so the page says that instead.
    assert "no ranking is produced on tron" in text
    assert "does not transfer" in text


def test_it_says_who_the_product_is_not_for() -> None:
    text = page_text()
    for competitor in ("Chainalysis", "TRM", "Elliptic", "Breadcrumbs"):
        assert competitor in text
    assert "Who this is not for" in text


def test_the_private_things_stay_private() -> None:
    """Thresholds, the exchange registry and the training recipe are not published."""

    text = page_text()
    for leaked in (
        "app/data/exchanges.json",
        "peel_min_path_length",
        "risk_model.json",
        "decision_threshold",
        "0xdAC17F958D2ee523a2206206994597C13D831ec7",
    ):
        assert leaked not in text, leaked
