"""The dataset pipeline can read from more than one provider, and says which.

On 20 December 2026 the public explorer refused every read for a day and the
pipeline could not fetch a single wallet. These tests pin the seam that lets a
rebuild use a keyed provider instead, and pin the default so a rebuild does not
silently start measuring a different provider.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts.ml.history_source import (
    BLOCKSCOUT_SOURCE,
    ETHERSCAN_READER,
    ETHERSCAN_SOURCE,
    BlockscoutSource,
    EtherscanSource,
    HistorySourceError,
    history_source,
)


def _fetch(rows, status):
    return SimpleNamespace(rows=rows, status=status)


def test_blockscout_is_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every published figure was measured from it, so a rebuild keeps it."""

    monkeypatch.delenv("ML_HISTORY_SOURCE", raising=False)
    source = history_source(cache_dir="/tmp/test-history-source")
    assert isinstance(source, BlockscoutSource)
    assert source.name == BLOCKSCOUT_SOURCE


def test_the_environment_can_name_the_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ML_HISTORY_SOURCE", "etherscan")
    source = history_source(api_key="k")
    assert isinstance(source, EtherscanSource)
    assert source.name == ETHERSCAN_SOURCE


def test_etherscan_is_chosen_by_name_and_needs_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ETHERSCAN_HISTORY_API_KEY", raising=False)
    monkeypatch.delenv("ETHERSCAN_API_KEY", raising=False)
    with pytest.raises(ValueError) as caught:
        history_source("etherscan")
    assert "ETHERSCAN_HISTORY_API_KEY" in str(caught.value)


def test_an_unknown_source_is_refused_rather_than_guessed() -> None:
    with pytest.raises(ValueError):
        history_source("polygonscan")


def test_the_blockscout_source_passes_the_depth_through() -> None:
    class Client:
        def __init__(self) -> None:
            self.calls: list[tuple[str, int]] = []

        def token_transfers_capped(self, address: str, *, max_pages: int = 2):
            self.calls.append((address, max_pages))
            return [{"id": 1}], False

    client = Client()
    rows, has_more = BlockscoutSource(client).token_transfers_capped("0xabc", max_pages=3)
    assert rows == [{"id": 1}]
    assert has_more is False
    assert client.calls == [("0xabc", 3)]


def test_the_etherscan_source_hands_the_key_to_the_app_reader() -> None:
    seen: dict[str, object] = {}

    def fake_fetch(address, pages, *, api_key):
        seen.update({"address": address, "pages": pages, "api_key": api_key})
        return _fetch([{"id": 2}], "complete")

    rows, has_more = EtherscanSource("k", fetcher=fake_fetch).token_transfers_capped("0xabc", max_pages=2)
    assert rows == [{"id": 2}]
    assert has_more is False
    assert seen == {"address": "0xabc", "pages": 2, "api_key": "k"}


def test_a_capped_etherscan_read_says_the_history_continued() -> None:
    source = EtherscanSource("k", fetcher=lambda *a, **k: _fetch([{"id": 3}], "page_cap"))
    rows, has_more = source.token_transfers_capped("0xabc", max_pages=1)
    assert rows == [{"id": 3}]
    assert has_more is True


def test_a_refused_etherscan_read_is_a_failed_read_not_an_empty_wallet() -> None:
    """The same rule the app learned the hard way, applied to the pipeline."""

    source = EtherscanSource("k", fetcher=lambda *a, **k: _fetch([], "read_error"))
    with pytest.raises(HistorySourceError) as caught:
        source.token_transfers_capped("0xabc", max_pages=1)
    assert "read_error" in str(caught.value)


def test_an_etherscan_source_without_a_key_does_not_read() -> None:
    def never(*a, **k):  # pragma: no cover - it must not be called
        raise AssertionError("read without a key")

    with pytest.raises(HistorySourceError):
        EtherscanSource(None, fetcher=never).token_transfers_capped("0xabc")


def test_the_missing_app_reader_says_which_piece_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a tree without the app-side reader, the failure names it.

    The pipeline delegates that read rather than keeping a second copy, so the
    one thing a caller needs to hear is which module it was waiting for.
    """

    monkeypatch.setattr("scripts.ml.history_source.ETHERSCAN_READER", "app.services.wallet_history.not_there")
    with pytest.raises(HistorySourceError) as caught:
        EtherscanSource("k").token_transfers_capped("0xabc")
    assert "app.services.wallet_history.not_there" in str(caught.value)
    assert ETHERSCAN_READER == "app.services.wallet_history.fetch_etherscan_history"
