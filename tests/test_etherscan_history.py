"""The second keyed history source.

Blockscout is the provider every published number was measured on and Alchemy is
the first stand-in, so both are tested elsewhere. These tests cover Etherscan as
the source a read falls through to when the other two refuse: that its rows map
into the shape the rest of the module reads, that a page budget is reported
rather than hidden, that a partial read is a failure rather than half a wallet,
and that the provider only asks it last and labels the rows it gets back.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.services.wallet_history import (
    ETHERSCAN_SOURCE,
    HISTORY_COMPLETE,
    HISTORY_DISABLED,
    HISTORY_PAGE_CAP,
    HISTORY_RATE_LIMITED,
    HISTORY_READ_ERROR,
    ALCHEMY_SOURCE,
    BLOCKSCOUT_SOURCE,
    HistoryBudget,
    HistoryFetch,
    WalletHistoryCache,
    WalletHistoryProvider,
)

ALCHEMY_URL = "https://eth-mainnet.g.alchemy.com/v2/not-a-real-key"


def etherscan_row(**overrides) -> dict:
    row = {
        "blockNumber": "19000000",
        "timeStamp": "1704067200",
        "hash": "0x" + "a" * 64,
        "from": "0x" + "1" * 40,
        "to": "0x" + "2" * 40,
        "contractAddress": "0x" + "d" * 40,
        "value": "1500000",
        "tokenName": "Tether USD",
        "tokenSymbol": "USDT",
        "tokenDecimal": "6",
        "logIndex": "7",
    }
    row.update(overrides)
    return row


def blockscout_row(marker: str) -> dict:
    return {
        "block_number": 19_000_000,
        "log_index": 1,
        "timestamp": "2024-01-01T00:00:00.000000Z",
        "transaction_hash": "0x" + marker * 64,
        "from": {"hash": "0x" + "1" * 40},
        "to": {"hash": "0x" + "2" * 40},
        "total": {"value": "1500000"},
        "token": {"address_hash": "0x" + "d" * 40, "symbol": "USDT", "decimals": 6},
    }


def test_an_etherscan_row_maps_into_the_shared_row_shape() -> None:
    from app.services.wallet_history import _etherscan_row, to_event

    mapped = _etherscan_row(etherscan_row())
    assert mapped is not None
    assert mapped["block_number"] == 19_000_000
    assert mapped["log_index"] == 7
    assert mapped["transaction_hash"] == "0x" + "a" * 64
    assert mapped["from"]["hash"] == "0x" + "1" * 40
    assert mapped["to"]["hash"] == "0x" + "2" * 40
    assert mapped["total"]["value"] == "1500000"
    assert mapped["token"]["symbol"] == "USDT"
    assert mapped["token"]["decimals"] == 6
    assert mapped["timestamp"] == "2024-01-01T00:00:00Z"
    event = to_event(mapped)
    assert event is not None
    assert event.amount == 1.5
    assert event.value_raw == 1_500_000
    assert event.block_number == 19_000_000
    assert event.log_index == 7


def test_an_etherscan_row_without_a_log_index_derives_one() -> None:
    from app.services.wallet_history import _etherscan_row

    first = _etherscan_row(etherscan_row(logIndex=""))
    second = _etherscan_row(etherscan_row(logIndex=""))
    other = _etherscan_row(etherscan_row(logIndex="", value="2"))
    assert first is not None and second is not None and other is not None
    # Same transaction, same transfer: one index. A different amount in the same
    # transaction is a different transfer and must not share it.
    assert first["log_index"] == second["log_index"]
    assert other["log_index"] != first["log_index"]


def test_an_etherscan_row_that_is_not_a_transfer_is_dropped() -> None:
    from app.services.wallet_history import _etherscan_row

    assert _etherscan_row(etherscan_row(to="")) is None
    assert _etherscan_row(etherscan_row(value="")) is None
    assert _etherscan_row(etherscan_row(value="not a number")) is None


def test_no_key_means_the_reader_does_not_ask(monkeypatch) -> None:
    from app.services import wallet_history as module

    asked: list[str] = []

    def fake_page(params, *, base_url, timeout):
        asked.append(params["page"])
        return [etherscan_row()], HISTORY_COMPLETE

    monkeypatch.setattr(module, "_etherscan_page", fake_page)
    result = module.fetch_etherscan_history("0xabc", 2, api_key=None)
    assert result.status == HISTORY_DISABLED
    assert result.rows == []
    assert asked == []


def test_a_short_page_ends_the_read_and_a_full_budget_is_reported(monkeypatch) -> None:
    from app.services import wallet_history as module

    pages = {1: [etherscan_row()], 2: []}

    def fake_page(params, *, base_url, timeout):
        return pages[int(params["page"])], HISTORY_COMPLETE

    monkeypatch.setattr(module, "_etherscan_page", fake_page)
    result = module.fetch_etherscan_history("0xabc", 3, api_key="key")
    # Page one came back short of the page size, so the wallet is finished.
    assert result.status == HISTORY_COMPLETE
    assert len(result.rows) == 1

    def always_full(params, *, base_url, timeout):
        return [etherscan_row(hash="0x" + params["page"].zfill(64))], HISTORY_COMPLETE

    monkeypatch.setattr(module, "_etherscan_page", always_full)
    capped = module.fetch_etherscan_history("0xabc", 2, api_key="key", page_size=1)
    assert capped.status == HISTORY_PAGE_CAP
    assert len(capped.rows) == 2


def test_a_refused_page_is_a_failure_not_a_partial_wallet(monkeypatch) -> None:
    from app.services import wallet_history as module

    def fake_page(params, *, base_url, timeout):
        if params["page"] == "1":
            return [etherscan_row()], HISTORY_COMPLETE
        return [], HISTORY_RATE_LIMITED

    monkeypatch.setattr(module, "_etherscan_page", fake_page)
    result = module.fetch_etherscan_history("0xabc", 2, api_key="key", page_size=1)
    assert result.status == HISTORY_RATE_LIMITED
    # The rows read before the refusal are dropped: half a wallet scored as a
    # whole one is the failure this module exists to avoid.
    assert result.rows == []


def test_the_chain_id_and_key_travel_in_the_query(monkeypatch) -> None:
    from app.services import wallet_history as module

    seen: list[dict] = []

    def fake_page(params, *, base_url, timeout):
        seen.append(dict(params, _base=base_url))
        return [], HISTORY_COMPLETE

    monkeypatch.setattr(module, "_etherscan_page", fake_page)
    module.fetch_etherscan_history("0xabc", 1, api_key="secret-key", chain_id=1)
    assert seen[0]["chainid"] == "1"
    assert seen[0]["module"] == "account"
    assert seen[0]["action"] == "tokentx"
    assert seen[0]["apikey"] == "secret-key"
    assert seen[0]["_base"] == module.ETHERSCAN_HISTORY_BASE


def test_the_provider_falls_through_to_etherscan_and_says_so(tmp_path: Path) -> None:
    asked: list[str] = []

    def etherscan(address: str, pages: int, *, api_key: str, base_url: str, chain_id: int, timeout: float):
        asked.append(address)
        return HistoryFetch(rows=[blockscout_row("e")], source=ETHERSCAN_SOURCE)

    provider = WalletHistoryProvider(
        WalletHistoryCache(tmp_path / "history.db"),
        budget=HistoryBudget(pages=2),
        fetcher=lambda address, pages, base_url=None: HistoryFetch(
            rows=[], source=BLOCKSCOUT_SOURCE, status=HISTORY_READ_ERROR
        ),
        alchemy_rpc_url=ALCHEMY_URL,
        alchemy_fetcher=lambda address, pages, *, rpc_url, timeout=20.0: HistoryFetch(
            rows=[], source=ALCHEMY_SOURCE, status=HISTORY_READ_ERROR
        ),
        etherscan_api_key="key",
        etherscan_fetcher=etherscan,
    )
    history = provider.history_with_source("0xabc")
    assert history.source == ETHERSCAN_SOURCE
    assert history.fallback_from == BLOCKSCOUT_SOURCE
    assert len(history.events) == 1
    assert asked == ["0xabc"]
    # The stand-in is cached under the source that answered it, so a later trace
    # through a different stand-in cannot be served these rows.
    assert provider.cache.get("0xabc", "ethereum", 2, BLOCKSCOUT_SOURCE) is None
    assert (
        provider.cache.get("0xabc", "ethereum", 2, f"{BLOCKSCOUT_SOURCE}+fallback:{ETHERSCAN_SOURCE}")
        is not None
    )


def test_alchemy_answering_means_etherscan_is_never_asked(tmp_path: Path) -> None:
    asked: list[str] = []

    def etherscan(address: str, pages: int, *, api_key: str, base_url: str, chain_id: int, timeout: float):
        asked.append(address)
        return HistoryFetch(rows=[], source=ETHERSCAN_SOURCE)

    provider = WalletHistoryProvider(
        WalletHistoryCache(tmp_path / "history.db"),
        budget=HistoryBudget(pages=2),
        fetcher=lambda address, pages, base_url=None: HistoryFetch(
            rows=[], source=BLOCKSCOUT_SOURCE, status=HISTORY_READ_ERROR
        ),
        alchemy_rpc_url=ALCHEMY_URL,
        alchemy_fetcher=lambda address, pages, *, rpc_url, timeout=20.0: HistoryFetch(
            rows=[blockscout_row("a")], source=ALCHEMY_SOURCE
        ),
        etherscan_api_key="key",
        etherscan_fetcher=etherscan,
    )
    history = provider.history_with_source("0xabc")
    assert history.source == ALCHEMY_SOURCE
    assert asked == [], "etherscan was asked although alchemy answered"


def test_etherscan_is_asked_when_alchemy_is_not_configured(tmp_path: Path) -> None:
    provider = WalletHistoryProvider(
        WalletHistoryCache(tmp_path / "history.db"),
        budget=HistoryBudget(pages=2),
        fetcher=lambda address, pages, base_url=None: HistoryFetch(
            rows=[], source=BLOCKSCOUT_SOURCE, status=HISTORY_READ_ERROR
        ),
        alchemy_rpc_url="http://localhost:8545",
        etherscan_api_key="key",
        etherscan_fetcher=lambda address, pages, *, api_key, base_url, chain_id, timeout: HistoryFetch(
            rows=[blockscout_row("e")], source=ETHERSCAN_SOURCE
        ),
    )
    history = provider.history_with_source("0xabc")
    assert history.source == ETHERSCAN_SOURCE
    assert history.fallback_from == BLOCKSCOUT_SOURCE


def test_a_healthy_blockscout_read_never_reaches_etherscan(tmp_path: Path) -> None:
    asked: list[str] = []

    def etherscan(address: str, pages: int, *, api_key: str, base_url: str, chain_id: int, timeout: float):
        asked.append(address)
        return HistoryFetch(rows=[], source=ETHERSCAN_SOURCE)

    provider = WalletHistoryProvider(
        WalletHistoryCache(tmp_path / "history.db"),
        budget=HistoryBudget(pages=2),
        fetcher=lambda address, pages, base_url=None: [blockscout_row("f")],
        etherscan_api_key="key",
        etherscan_fetcher=etherscan,
    )
    history = provider.history_with_source("0xabc")
    assert history.source == BLOCKSCOUT_SOURCE
    assert history.fallback_from == ""
    assert asked == []


def test_a_deployment_without_a_key_reads_what_it_read_before(tmp_path: Path) -> None:
    provider = WalletHistoryProvider(
        WalletHistoryCache(tmp_path / "history.db"),
        budget=HistoryBudget(pages=2),
        fetcher=lambda address, pages, base_url=None: HistoryFetch(
            rows=[], source=BLOCKSCOUT_SOURCE, status=HISTORY_READ_ERROR
        ),
        alchemy_rpc_url=ALCHEMY_URL,
        alchemy_fetcher=lambda address, pages, *, rpc_url, timeout=20.0: HistoryFetch(
            rows=[], source=ALCHEMY_SOURCE, status=HISTORY_READ_ERROR
        ),
    )
    assert provider.etherscan_ready("ethereum") is False
    history = provider.history_with_source("0xabc")
    assert history.status == HISTORY_READ_ERROR
    assert history.events == []


def test_etherscan_pages_are_bounded(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        WalletHistoryProvider(
            WalletHistoryCache(tmp_path / "history.db"),
            etherscan_pages=0,
        )
