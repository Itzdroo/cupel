from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path

import pytest

from app.models.schemas import DecodedTransferEvent
from app.services.wallet_history import (
    BLOCKSCOUT_SOURCE,
    HistoryBudget,
    WalletHistoryCache,
    WalletHistoryProvider,
)


def event(sender: str, recipient: str, amount: float, block: int) -> DecodedTransferEvent:
    return DecodedTransferEvent(
        contract_address="0x" + "d" * 40,
        event_type="erc20_transfer",
        asset_standard="ERC20",
        from_address=sender,
        to_address=recipient,
        value_raw=int(amount * 10**6),
        amount=amount,
        token_symbol="USDT",
        decimals=6,
        block_number=block,
        block_timestamp=1_700_000_000 + block,
        tx_hash=f"0x{block:064x}",
        log_index=0,
    )


def test_budget_is_bounded() -> None:
    assert HistoryBudget(pages=0).enabled is False
    assert HistoryBudget(pages=3).enabled is True
    with pytest.raises(ValueError):
        HistoryBudget(pages=99)


def test_provider_fetches_once_and_caches(tmp_path: Path) -> None:
    calls: list[str] = []

    def fetcher(address: str, pages: int, base_url: str | None = None) -> list[dict]:
        calls.append(address)
        return []

    cache = WalletHistoryCache(tmp_path / "history.db")
    provider = WalletHistoryProvider(cache, budget=HistoryBudget(pages=2), fetcher=fetcher)
    provider.history("0xabc")
    provider.history("0xabc")
    assert calls == ["0xabc"]
    assert cache.count() == 1


def test_disabled_budget_never_fetches(tmp_path: Path) -> None:
    calls: list[str] = []

    def fetcher(address: str, pages: int, base_url: str | None = None) -> list[dict]:
        calls.append(address)
        return []

    provider = WalletHistoryProvider(
        WalletHistoryCache(tmp_path / "history.db"), budget=HistoryBudget(pages=0), fetcher=fetcher
    )
    assert provider.history("0xabc") == []
    assert calls == []


def test_rows_convert_to_events() -> None:
    row = {
        "block_number": 19_000_000,
        "log_index": 3,
        "timestamp": "2024-01-01T00:00:00.000000Z",
        "transaction_hash": "0x" + "a" * 64,
        "from": {"hash": "0x" + "1" * 40},
        "to": {"hash": "0x" + "2" * 40},
        "total": {"value": "1500000"},
        "token": {"address_hash": "0x" + "d" * 40, "symbol": "USDT", "decimals": 6},
    }
    from app.services.wallet_history import to_event

    parsed = to_event(row)
    assert parsed is not None
    assert parsed.amount == pytest.approx(1.5)
    assert parsed.block_number == 19_000_000
    assert parsed.block_timestamp == 1_704_067_200


class StubProvider:
    """Stands in for the fetch layer: a fixed history per address."""

    def __init__(
        self,
        extra: dict[str, list[DecodedTransferEvent]],
        *,
        chains: tuple[str, ...] = ("ethereum",),
    ) -> None:
        self.extra = extra
        self.asked: list[str] = []
        self.chains = chains
        self.asked_chains: list[str] = []

    def supports(self, chain: str) -> bool:
        return chain.lower() in self.chains

    def history(self, address: str, chain: str = "ethereum") -> list[DecodedTransferEvent]:
        self.asked.append(address)
        self.asked_chains.append(chain)
        return self.extra.get(address.lower(), [])


VICTIM = "0x" + "1" * 40
HOP = "0x" + "2" * 40
LEAF = "0x" + "3" * 40


def _peeling_case() -> list[DecodedTransferEvent]:
    return [event(VICTIM, HOP, 100.0, 100), event(HOP, LEAF, 95.0, 101)]


def test_engine_scores_the_widened_profile_when_history_is_available() -> None:
    from app.services.graph_builder import GraphConstructionFactory
    from app.services.ml.engine import MlRiskEngine

    case = _peeling_case()
    graph = GraphConstructionFactory().build(case, max_depth=1)
    engine = MlRiskEngine()
    narrow = engine.assess(graph, case, [], target=VICTIM, profile="defi_audit")
    assert narrow is not None

    history = [event(LEAF, "0x" + f"{i:040x}", 1.0, 50 + i) for i in range(1, 9)]
    widened = engine.assess(
        graph, case, [], target=VICTIM, profile="defi_audit",
        history_provider=StubProvider({LEAF: history}),
    )
    assert widened is not None

    # Without history the leaf is a bare receipt, so it is listed but not scored.
    # Fetching its history is exactly what turns it into a ranked wallet.
    before = {row.address: row for row in narrow.ranking}
    assert LEAF.lower() not in before
    assert LEAF.lower() in {row.address for row in narrow.recipients}
    after = {row.address: row for row in widened.ranking}
    assert LEAF.lower() in after
    assert LEAF.lower() not in {row.address for row in widened.recipients}


def test_engine_asks_for_history_only_for_wallets_it_can_rank() -> None:
    from app.services.graph_builder import GraphConstructionFactory
    from app.services.ml.engine import MlRiskEngine

    case = _peeling_case()
    provider = StubProvider({})
    MlRiskEngine().assess(
        GraphConstructionFactory().build(case, max_depth=1),
        case,
        [],
        target=VICTIM,
        profile="defi_audit",
        history_provider=provider,
    )
    # The exit hop is reported at the top of the assessment, never ranked, so it is not worth a fetch.
    # In an audit profile the root is ranked and therefore is worth one.
    assert HOP.lower() not in provider.asked
    assert sorted(provider.asked) == sorted([VICTIM.lower(), LEAF.lower()])


def test_overlapping_history_is_not_counted_twice() -> None:
    """A wallet's fetched history overlaps the case window, and the overlap is one transfer.

    The provider returns the wallet's recent transfers, so some of them are the
    transfers the case already has. Feeding both in without dedupe counts them
    twice, which inflates the activity features and moves the score, so a
    provider that returns exactly the case transfers must leave every score
    unchanged.
    """

    from app.services.graph_builder import GraphConstructionFactory
    from app.services.ml.engine import MlRiskEngine

    case = _peeling_case()
    graph = GraphConstructionFactory().build(case, max_depth=1)
    engine = MlRiskEngine()
    baseline = engine.assess(graph, case, [], target=VICTIM, profile="defi_audit")
    assert baseline is not None

    overlapping = {LEAF: [case[1]], VICTIM: [case[0]]}
    widened = engine.assess(
        graph,
        case,
        [],
        target=VICTIM,
        profile="defi_audit",
        history_provider=StubProvider(overlapping),
    )
    assert widened is not None

    before = {row.address: row.score for row in baseline.ranking}
    after = {row.address: row.score for row in widened.ranking}
    assert after == before


def test_provider_refuses_a_chain_it_cannot_read(tmp_path: Path) -> None:
    calls: list[str] = []

    def fetcher(address: str, pages: int, base_url: str | None = None) -> list[dict]:
        calls.append(address)
        return []

    provider = WalletHistoryProvider(WalletHistoryCache(tmp_path / "history.db"), fetcher=fetcher)
    assert provider.supports("ethereum") is True
    assert provider.supports("tron") is False
    assert provider.history("TXyz", "tron") == []
    assert calls == [], "a chain with no endpoint must not spend a request"


def test_disabled_budget_supports_nothing(tmp_path: Path) -> None:
    provider = WalletHistoryProvider(
        WalletHistoryCache(tmp_path / "history.db"), budget=HistoryBudget(pages=0)
    )
    assert provider.supports("ethereum") is False


def test_engine_does_not_fetch_or_rank_on_a_chain_the_model_was_not_fitted_on() -> None:
    from app.services.graph_builder import GraphConstructionFactory
    from app.services.ml.engine import MlRiskEngine

    case = _peeling_case()
    provider = StubProvider({}, chains=("ethereum",))
    assessment = MlRiskEngine().assess(
        GraphConstructionFactory().build(case, max_depth=1),
        case,
        [],
        target=VICTIM,
        profile="defi_audit",
        chain="tron",
        history_provider=provider,
    )
    assert assessment is not None
    assert provider.asked == [], "an unsupported chain must not be fetched at all"
    # A case on a chain the model was not fitted on gets no ranking at all, so
    # there is no ranking for a window-only caveat to sit above. The note says
    # why the ranking is missing, which is the thing a reader needs first.
    assert assessment.ranking == []
    assert assessment.window_only_note is None
    assert "No wallet is ranked on TRON" in assessment.note
    assert "available on Ethereum only" not in assessment.note


def test_engine_spends_the_widening_budget_on_the_wallets_it_would_rank() -> None:
    from app.services.graph_builder import GraphConstructionFactory
    from app.services.ml.engine import MlRiskEngine

    # A root paying eight leaves: nine wallets are eligible in an audit profile.
    leaves = ["0x" + f"{index:040x}" for index in range(10, 18)]
    case = [event(VICTIM, leaf, 10.0, 200 + index) for index, leaf in enumerate(leaves)]
    graph = GraphConstructionFactory().build(case, max_depth=1)
    provider = StubProvider({})
    MlRiskEngine().assess(
        graph, case, [], target=VICTIM, profile="defi_audit", history_provider=provider, widen_limit=3
    )
    assert len(provider.asked) == 3
    assert len(set(provider.asked)) == 3


def test_engine_widening_is_off_at_zero() -> None:
    from app.services.graph_builder import GraphConstructionFactory
    from app.services.ml.engine import MlRiskEngine

    case = _peeling_case()
    provider = StubProvider({LEAF: [event(LEAF, "0x" + "9" * 40, 1.0, 60)]})
    MlRiskEngine().assess(
        GraphConstructionFactory().build(case, max_depth=1),
        case,
        [],
        target=VICTIM,
        profile="defi_audit",
        history_provider=provider,
        widen_limit=0,
    )
    assert provider.asked == []


# --- Alchemy as the first history provider ---------------------------------

ALCHEMY_URL = "https://eth-mainnet.g.alchemy.com/v2/not-a-real-key"


def alchemy_transfer(**overrides) -> dict:
    row = {
        "blockNum": "0x" + format(19_000_000, "x"),
        "uniqueId": "0x" + "a" * 64 + ":7",
        "hash": "0x" + "a" * 64,
        "from": "0x" + "1" * 40,
        "to": "0x" + "2" * 40,
        "value": 1.5,
        "asset": "USDT",
        "category": "erc20",
        "rawContract": {"value": "0x16e360", "address": "0x" + "d" * 40, "decimal": "0x6"},
        "metadata": {"blockTimestamp": "2024-01-01T00:00:00.000Z"},
    }
    row.update(overrides)
    return row


def test_alchemy_row_keeps_the_log_index_and_the_raw_value() -> None:
    from app.services.wallet_history import _alchemy_row, to_event

    mapped = _alchemy_row(alchemy_transfer())
    assert mapped is not None
    assert mapped["log_index"] == 7
    assert mapped["total"]["value"] == str(1_500_000)
    assert mapped["token"]["decimals"] == 6
    event_row = to_event(mapped)
    assert event_row is not None
    assert event_row.tx_hash == "0x" + "a" * 64
    assert event_row.value_raw == 1_500_000
    assert event_row.amount == 1.5
    assert event_row.token_symbol == "USDT"
    assert event_row.block_number == 19_000_000
    assert event_row.block_timestamp == 1_704_067_200


def test_a_transfer_without_a_numeric_index_still_gets_a_stable_one() -> None:
    from app.services.wallet_history import _alchemy_row

    first = _alchemy_row(alchemy_transfer(uniqueId="0x" + "a" * 64 + ":external"))
    second = _alchemy_row(alchemy_transfer(uniqueId="0x" + "a" * 64 + ":external"))
    assert first is not None and second is not None
    assert first["log_index"] == second["log_index"]
    # Two transfers in one transaction must not share an index.
    other = _alchemy_row(
        alchemy_transfer(uniqueId="0x" + "a" * 64 + ":external", rawContract={"value": "0x1", "address": "0x" + "d" * 40, "decimal": "0x6"})
    )
    assert other is not None and other["log_index"] != first["log_index"]


def test_blockscout_is_tried_first_and_alchemy_is_not_asked(tmp_path: Path) -> None:
    """On a healthy day the shipped path is the one every number was measured on."""

    from app.services.wallet_history import ALCHEMY_SOURCE, BLOCKSCOUT_SOURCE, HistoryFetch

    asked: list[str] = []

    def alchemy(address: str, pages: int, *, rpc_url: str, timeout: float = 20.0) -> HistoryFetch:
        asked.append(address)
        return HistoryFetch(rows=[], source=ALCHEMY_SOURCE)

    provider = WalletHistoryProvider(
        WalletHistoryCache(tmp_path / "history.db"),
        budget=HistoryBudget(pages=2),
        fetcher=lambda address, pages, base_url=None: [blockscout_row("f")],
        alchemy_rpc_url=ALCHEMY_URL,
        alchemy_fetcher=alchemy,
    )
    history = provider.history_with_source("0xabc")
    assert history.source == BLOCKSCOUT_SOURCE
    assert history.fallback_from == ""
    assert len(history.events) == 1
    assert asked == [], "alchemy was asked when blockscout answered"


def test_a_wallet_blockscout_refuses_is_read_from_alchemy_and_says_so(tmp_path: Path) -> None:
    """A refused read is not a quiet wallet: it is read elsewhere and labelled."""

    from app.services.wallet_history import (
        ALCHEMY_SOURCE,
        BLOCKSCOUT_SOURCE,
        HISTORY_READ_ERROR,
        HistoryFetch,
    )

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
    )
    history = provider.history_with_source("0xabc")
    assert history.source == ALCHEMY_SOURCE
    assert history.fallback_from == BLOCKSCOUT_SOURCE
    assert len(history.events) == 1
    # The stand-in is not cached as if it were the source: the next trace after
    # the outage asks Blockscout again rather than serving the fallback all day.
    assert provider.cache.get("0xabc", "ethereum", 2, BLOCKSCOUT_SOURCE) is None
    assert provider.cache.get("0xabc", "ethereum", 2, f"{BLOCKSCOUT_SOURCE}+fallback:{ALCHEMY_SOURCE}") is not None


def test_both_providers_refusing_keeps_the_refusal(tmp_path: Path) -> None:
    from app.services.wallet_history import (
        ALCHEMY_SOURCE,
        BLOCKSCOUT_SOURCE,
        HISTORY_READ_ERROR,
        HistoryFetch,
    )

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
    history = provider.history_with_source("0xabc")
    assert history.status == HISTORY_READ_ERROR
    assert history.events == []


def test_a_non_alchemy_rpc_url_is_never_asked_for_history(tmp_path: Path) -> None:
    from app.services.wallet_history import BLOCKSCOUT_SOURCE, HistoryFetch

    asked: list[str] = []

    def alchemy(address: str, pages: int, *, rpc_url: str, timeout: float = 20.0) -> HistoryFetch:
        asked.append(address)
        return HistoryFetch(rows=[], source="alchemy:eth")

    provider = WalletHistoryProvider(
        WalletHistoryCache(tmp_path / "history.db"),
        budget=HistoryBudget(pages=2),
        fetcher=lambda address, pages, base_url=None: [],
        alchemy_rpc_url="http://localhost:8545",
        alchemy_fetcher=alchemy,
    )
    history = provider.history_with_source("0xabc")
    assert history.source == BLOCKSCOUT_SOURCE
    assert asked == []


def test_alchemy_pages_until_the_page_key_runs_out(tmp_path: Path, monkeypatch) -> None:
    from app.services import wallet_history as module

    pages_seen: list[dict] = []

    def fake_call(rpc_url: str, payload: dict, timeout: float) -> dict:
        call = payload["params"][0]
        pages_seen.append(call)
        if "pageKey" in call:
            return {"result": {"transfers": [alchemy_transfer(uniqueId="0x" + "c" * 64 + ":2")]}}
        return {
            "result": {
                "transfers": [alchemy_transfer()],
                "pageKey": "next",
            }
        }

    monkeypatch.setattr(module, "_rpc_call", fake_call)
    result = module.fetch_alchemy_history("0xabc", 3, rpc_url=ALCHEMY_URL)
    assert result.status == "complete"
    # Two directions, two pages each: sent and received.
    assert len(pages_seen) == 4
    assert len(result.rows) == 4
    assert {row["log_index"] for row in result.rows} == {7, 2}


def test_alchemy_reports_a_page_cap_rather_than_pretending_it_finished(tmp_path: Path, monkeypatch) -> None:
    from app.services import wallet_history as module

    monkeypatch.setattr(
        module,
        "_rpc_call",
        lambda rpc_url, payload, timeout: {"result": {"transfers": [alchemy_transfer()], "pageKey": "more"}},
    )
    result = module.fetch_alchemy_history("0xabc", 2, rpc_url=ALCHEMY_URL)
    assert result.status == "page_cap"
    assert len(result.rows) == 4


def test_a_cache_written_before_providers_had_a_name_still_reads(tmp_path: Path) -> None:
    import sqlite3

    from app.services.wallet_history import BLOCKSCOUT_SOURCE

    db = tmp_path / "history.db"
    connection = sqlite3.connect(db)
    connection.execute(
        "create table wallet_history (address text not null, chain text not null, pages integer not null, "
        "events_json text not null, fetched_at integer not null, primary key (address, chain, pages))"
    )
    connection.execute(
        "insert into wallet_history values (?, ?, ?, ?, ?)",
        ("0xabc", "ethereum", 2, "[]", 2_000_000_000),
    )
    connection.commit()
    connection.close()
    cache = WalletHistoryCache(db)
    cached = cache.get("0xabc", "ethereum", 2)
    assert cached is not None
    rows, source, status, retried = cached
    assert rows == []
    assert source == BLOCKSCOUT_SOURCE
    # A row cached before the retry existed was read once, so zero is its count.
    assert retried == 0
    assert status == "complete"


# --- the Alchemy page budget and the provider-keyed cache -------------------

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


def test_alchemy_has_its_own_page_depth(tmp_path: Path) -> None:
    from app.services.wallet_history import (
        ALCHEMY_SOURCE,
        BLOCKSCOUT_SOURCE,
        HISTORY_READ_ERROR,
        HistoryFetch,
    )

    seen: list[int] = []

    def alchemy(address: str, pages: int, *, rpc_url: str, timeout: float = 20.0) -> HistoryFetch:
        seen.append(pages)
        return HistoryFetch(rows=[], source=ALCHEMY_SOURCE)

    provider = WalletHistoryProvider(
        WalletHistoryCache(tmp_path / "history.db"),
        budget=HistoryBudget(pages=2),
        fetcher=lambda address, pages, base_url=None: HistoryFetch(
            rows=[], source=BLOCKSCOUT_SOURCE, status=HISTORY_READ_ERROR
        ),
        alchemy_rpc_url=ALCHEMY_URL,
        alchemy_fetcher=alchemy,
        alchemy_pages=5,
    )
    provider.history_with_source("0xabc")
    assert seen == [5]
    assert provider.alchemy_depth() == 5
    # Blockscout's own depth is untouched.
    assert provider.budget.pages == 2


def test_alchemy_pages_are_bounded(tmp_path: Path) -> None:
    from app.services.wallet_history import MAX_ALCHEMY_PAGES

    for bad in (0, MAX_ALCHEMY_PAGES + 1):
        with pytest.raises(ValueError):
            WalletHistoryProvider(
                WalletHistoryCache(tmp_path / f"history{bad}.db"),
                budget=HistoryBudget(pages=2),
                alchemy_pages=bad,
            )


def test_the_raw_rows_can_be_read_without_building_events(tmp_path: Path) -> None:
    """A dump carries rows, so the provider has to hand them over unbuilt."""

    from app.services.wallet_history import BLOCKSCOUT_SOURCE

    provider = WalletHistoryProvider(
        WalletHistoryCache(tmp_path / "history.db"),
        budget=HistoryBudget(pages=2),
        fetcher=lambda address, pages, base_url=None: [blockscout_row("e")],
    )
    result = provider.history_rows_with_source("0xabc")
    assert result.status == "complete"
    assert result.source == BLOCKSCOUT_SOURCE
    assert len(result.rows) == 1
    assert "total" in result.rows[0] and "token" in result.rows[0]
    # Same wallet, same cache: the event path does not fetch again.
    provider.history_with_source("0xabc")
    assert provider.cache.count() == 1


def test_a_transfer_without_decimals_does_not_become_zero_decimals() -> None:
    """A missing decimal count must not multiply the amount by a trillion.

    The value features sum event amounts, so one row at zero decimals is not a
    small error: it is a different number under the same name. The ERC-20
    default of 18 is used and the row says it leaned on the default.
    """

    from app.services.wallet_history import _alchemy_row, to_event

    row = alchemy_transfer(rawContract={"value": "0xde0b6b3a7640000", "address": "0x" + "d" * 40, "decimal": None})
    mapped = _alchemy_row(row)
    assert mapped is not None
    assert mapped["token"]["decimals"] == 18
    assert mapped["token"]["decimals_assumed"] is True
    event_row = to_event(mapped)
    assert event_row is not None
    assert event_row.decimals == 18
    # One whole token, not a quintillion of them.
    assert event_row.amount == 1.0

    # A token that does say gets its own number, and is not marked.
    stated = _alchemy_row(alchemy_transfer())
    assert stated is not None
    assert stated["token"]["decimals"] == 6
    assert stated["token"]["decimals_assumed"] is False


def test_the_blockscout_read_reports_a_failure_instead_of_an_empty_history(monkeypatch) -> None:
    """A 500 from the endpoint is not a wallet with no activity."""

    import urllib.error

    from app.services import wallet_history as module

    def boom(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 500, "Internal server error", {}, None)

    monkeypatch.setattr(module.urllib.request, "urlopen", boom)
    result = module.fetch_evm_history_status("0xabc", 2)
    assert result.status == "read_error"
    assert result.rows == []
    assert result.source == "blockscout:eth"


def test_the_diff_compares_token_identity_not_token_formatting() -> None:
    from scripts.ml.provider_row_diff import compare, summarise

    checksummed = {
        "token": {"address_hash": "0xdAC17F958D2ee523a2206206994597C13D831ec7", "decimals": "6"},
        "total": {"value": "1"},
        "from": {"hash": "0xAAA"},
        "to": {"hash": "0xBBB"},
    }
    lowercase = {
        "token": {"address_hash": "0xdac17f958d2ee523a2206206994597c13d831ec7", "decimals": 6},
        "total": {"value": "1"},
        "from": {"hash": "0xaaa"},
        "to": {"hash": "0xbbb"},
    }
    diff = compare(summarise([checksummed]), summarise([lowercase]))
    assert diff["tokens_only_in_a"] == []
    assert diff["tokens_only_in_b"] == []
    assert diff["decimals_seen"]["a"] == {6: 1}
    assert diff["decimals_seen"]["b"] == {6: 1}


def test_a_fallback_read_is_labelled_in_the_payload(tmp_path: Path) -> None:
    """A ranking assembled from two sources says so, rather than passing as one."""

    from app.services.graph_builder import GraphConstructionFactory
    from app.services.ml.engine import MlRiskEngine
    from app.services.wallet_history import (
        ALCHEMY_SOURCE,
        BLOCKSCOUT_SOURCE,
        HISTORY_READ_ERROR,
        HistoryFetch,
    )

    case = _peeling_case()
    provider = WalletHistoryProvider(
        WalletHistoryCache(tmp_path / "history.db"),
        budget=HistoryBudget(pages=2),
        fetcher=lambda address, pages, base_url=None: HistoryFetch(
            rows=[], source=BLOCKSCOUT_SOURCE, status=HISTORY_READ_ERROR
        ),
        alchemy_rpc_url=ALCHEMY_URL,
        alchemy_fetcher=lambda address, pages, *, rpc_url, timeout=20.0: HistoryFetch(
            rows=[], source=ALCHEMY_SOURCE
        ),
    )
    assessment = MlRiskEngine().assess(
        GraphConstructionFactory().build(case, max_depth=1),
        case,
        [],
        target=VICTIM,
        profile="defi_audit",
        history_provider=provider,
        widen_limit=5,
    )
    # Nothing was widened here, because the stand-in returned no rows, so no
    # claim is made; the field exists and stays empty rather than inventing one.
    assert assessment.history_fallback_note is None



def test_a_refusal_that_answers_on_the_second_ask_is_complete_and_counted(monkeypatch) -> None:
    """One retry on a refusal: the rows arrive, and the read says it took two asks."""

    import io

    from app.services import wallet_history as wh

    calls: list[str] = []

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout=None):
        calls.append(request.full_url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(request.full_url, 500, "Server Error", {}, None)
        return Response(json.dumps({"items": [{"id": 1}], "next_page_params": None}).encode())

    monkeypatch.setattr(wh.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(wh, "FETCH_BACKOFF_SECONDS", 0)

    got = wh.fetch_evm_history_status("0xabc", 1)

    assert got.status == wh.HISTORY_COMPLETE
    assert got.retried == 1
    assert got.rows == [{"id": 1}]
    assert len(calls) == 2


def test_a_refusal_that_survives_the_retry_is_still_a_read_error(monkeypatch) -> None:
    """The retry is one more ask, not a way to make a refusal disappear."""

    from app.services import wallet_history as wh

    calls: list[str] = []

    def fake_urlopen(request, timeout=None):
        calls.append(request.full_url)
        raise urllib.error.HTTPError(request.full_url, 500, "Server Error", {}, None)

    monkeypatch.setattr(wh.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(wh, "FETCH_BACKOFF_SECONDS", 0)

    got = wh.fetch_evm_history_status("0xabc", 1)

    assert got.status == wh.HISTORY_READ_ERROR
    assert got.retried == 1
    assert got.rows == []
    assert len(calls) == 2


def test_a_read_that_answers_first_time_is_asked_once(monkeypatch) -> None:
    """No retry unless something was refused: the cost stays where it is earned."""

    import io

    from app.services import wallet_history as wh

    calls: list[str] = []

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout=None):
        calls.append(request.full_url)
        return Response(json.dumps({"items": [], "next_page_params": None}).encode())

    monkeypatch.setattr(wh.urllib.request, "urlopen", fake_urlopen)
    got = wh.fetch_evm_history_status("0xabc", 1)

    assert got.status == wh.HISTORY_COMPLETE
    assert got.retried == 0
    assert len(calls) == 1


def test_the_provider_keeps_the_retry_count_through_the_cache(tmp_path: Path) -> None:
    """A cached replay of a retried read still says the read took two asks."""

    from app.services.wallet_history import HISTORY_COMPLETE, HistoryFetch

    provider = WalletHistoryProvider(
        WalletHistoryCache(tmp_path / "history.db"),
        budget=HistoryBudget(pages=1),
        fetcher=lambda address, pages, base_url=None: HistoryFetch(
            rows=[], source=BLOCKSCOUT_SOURCE, status=HISTORY_COMPLETE, retried=1
        ),
    )

    first = provider.history_with_source("0xabc", "ethereum")
    second = provider.history_with_source("0xabc", "ethereum")

    assert first.retried == 1
    assert second.retried == 1, "a cached read dropped the fact that the first ask was refused"


def test_a_retried_read_is_labelled_in_the_payload() -> None:
    """A ranking assembled with retries says so, in the payload and not only in a log."""

    from app.services.graph_builder import GraphConstructionFactory
    from app.services.ml.engine import MlRiskEngine
    from app.services.wallet_history import WalletHistory

    class RetriedProvider(StubProvider):
        """Answers with a fixed history, and says its first ask was refused."""

        def history_with_source(self, address: str, chain: str = "ethereum") -> WalletHistory:
            self.asked.append(address.lower())
            return WalletHistory(
                events=self.extra.get(address.lower(), []),
                source=BLOCKSCOUT_SOURCE,
                retried=1,
            )

    case = _peeling_case()
    history = [event(LEAF, "0x" + f"{i:040x}", 1.0, 50 + i) for i in range(1, 9)]
    assessment = MlRiskEngine().assess(
        GraphConstructionFactory().build(case, max_depth=1),
        case,
        [],
        target=VICTIM,
        profile="defi_audit",
        history_provider=RetriedProvider({LEAF: history}),
    )

    assert assessment.history_fallback_note is None
    assert assessment.history_retry_note is not None
    assert "answered only on a second attempt" in assessment.history_retry_note
    assert "complete" in assessment.history_retry_note


def test_a_wallet_read_from_the_fallback_is_not_counted_as_a_retry() -> None:
    """Two notes for one wallet would credit the retry with the fallback's work.

    Seen on the live page on 20 December 2026: the primary refused every read, so
    every wallet was retried, refused again, and then read from the second
    provider. Both notes fired, and the retry sentence said the history was
    complete after two asks when the retry had answered nothing.
    """

    from app.services.graph_builder import GraphConstructionFactory
    from app.services.ml.engine import MlRiskEngine
    from app.services.wallet_history import ALCHEMY_SOURCE, WalletHistory

    class FallbackProvider(StubProvider):
        def history_with_source(self, address: str, chain: str = "ethereum") -> WalletHistory:
            self.asked.append(address.lower())
            return WalletHistory(
                events=self.extra.get(address.lower(), []),
                source=ALCHEMY_SOURCE,
                fallback_from=BLOCKSCOUT_SOURCE,
                retried=1,
            )

    case = _peeling_case()
    history = [event(LEAF, "0x" + f"{i:040x}", 1.0, 50 + i) for i in range(1, 9)]
    assessment = MlRiskEngine().assess(
        GraphConstructionFactory().build(case, max_depth=1),
        case,
        [],
        target=VICTIM,
        profile="defi_audit",
        history_provider=FallbackProvider({LEAF: history}),
    )

    assert assessment.history_fallback_note is not None
    assert assessment.history_retry_note is None


def test_the_fallback_note_names_the_wallets_and_the_payload_carries_their_source() -> None:
    """Counting the second-source rows is not something a reader can act on."""

    from app.services.graph_builder import GraphConstructionFactory
    from app.services.ml.engine import MlRiskEngine
    from app.services.wallet_history import ALCHEMY_SOURCE, WalletHistory

    class FallbackProvider(StubProvider):
        def history_with_source(self, address: str, chain: str = "ethereum") -> WalletHistory:
            self.asked.append(address.lower())
            return WalletHistory(
                events=self.extra.get(address.lower(), []),
                source=ALCHEMY_SOURCE,
                fallback_from=BLOCKSCOUT_SOURCE,
            )

    case = _peeling_case()
    history = [event(LEAF, "0x" + f"{i:040x}", 1.0, 50 + i) for i in range(1, 9)]
    assessment = MlRiskEngine().assess(
        GraphConstructionFactory().build(case, max_depth=1),
        case,
        [],
        target=VICTIM,
        profile="defi_audit",
        history_provider=FallbackProvider({LEAF: history}),
    )

    note = assessment.history_fallback_note
    assert note is not None
    assert LEAF.lower() in note.lower()
    assert ALCHEMY_SOURCE in note
    sources = {row.address.lower(): row.history_source for row in assessment.ranking}
    assert sources[LEAF.lower()] == ALCHEMY_SOURCE


def test_a_retried_read_that_was_cut_at_the_cap_says_partial_not_complete() -> None:
    """The retry sentence reads the status, not the retry count."""

    from app.services.graph_builder import GraphConstructionFactory
    from app.services.ml.engine import MlRiskEngine
    from app.services.wallet_history import HISTORY_PAGE_CAP, WalletHistory

    class CappedRetryProvider(StubProvider):
        def history_with_source(self, address: str, chain: str = "ethereum") -> WalletHistory:
            self.asked.append(address.lower())
            return WalletHistory(
                events=self.extra.get(address.lower(), []),
                source=BLOCKSCOUT_SOURCE,
                status=HISTORY_PAGE_CAP,
                retried=1,
            )

    case = _peeling_case()
    history = [event(LEAF, "0x" + f"{i:040x}", 1.0, 50 + i) for i in range(1, 9)]
    assessment = MlRiskEngine().assess(
        GraphConstructionFactory().build(case, max_depth=1),
        case,
        [],
        target=VICTIM,
        profile="defi_audit",
        history_provider=CappedRetryProvider({LEAF: history}),
    )

    note = assessment.history_retry_note
    assert note is not None
    assert "partial" in note and "truncated" in note
    assert "complete" not in note
