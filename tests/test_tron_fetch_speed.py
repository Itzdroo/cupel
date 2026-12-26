"""TRON reads the trace does not need twice, and reads that can run together.

Two speed changes, both of which have to leave the trace exactly as it was:

* a participant read is one credit-metered call, and a level of them used to run
  one after another, spending more time on latency than on the rate limit the
  client enforces;
* the same window on the same address is read again by every analysis of that
  case, and the answer cannot change between them, so it is kept.
"""

from __future__ import annotations

import threading
import time

from app.core.config import Settings
from app.services.ingestion import IngestionEngine, MAX_PARALLEL_FETCHES
from app.services.tron_client import MAX_TRANSFER_CACHE_ENTRIES, TronClient


class _Response:
    def __init__(self, payload: dict) -> None:
        self.status_code = 200
        self._payload = payload
        self.text = ""

    def json(self) -> dict:
        return self._payload


class _CountingSession:
    """Answers the two header reads and one transfer page, and counts calls."""

    def __init__(self, transfer_rows: list[dict]) -> None:
        self.calls: list[str] = []
        self._rows = transfer_rows
        self._lock = threading.Lock()

    def request(self, method, url, params=None, json=None, headers=None, timeout=None):
        with self._lock:
            self.calls.append(url)
        if "getnowblock" in url:
            return _Response({"block_header": {"raw_data": {"number": 88957385, "timestamp": 1_797_546_691_000}}})
        if "getblockbynum" in url:
            number = int((json or {}).get("num") or 0)
            return _Response(
                {"block_header": {"raw_data": {"number": number, "timestamp": (number + 510_224_926) * 3000}}}
            )
        if "/transactions/trc20" in url:
            return _Response({"data": self._rows, "meta": {}})
        return _Response({})


def _client(session) -> TronClient:
    # The limiters are not what these tests are about, and the default credit
    # ceiling would spend minutes sleeping between the reads they make.
    settings = Settings(tron_calls_per_second=50, tron_credits_per_second=100_000)
    return TronClient(settings, api_url="https://api.trongrid.io", session=session)


ROW = {
    "transaction_id": "a" * 64,
    "block_timestamp": 1_797_546_843_000,
    "from": "TVvKwC3N8WVenMRjg7Wnx72rVaxsAkFXCe",
    "to": "TQwTswa4rQ4noJQtEdxCrZAAxKHFvBw5Bi",
    "value": "1500000",
    "token_info": {"address": "TR7NHqjeKQxGTCi8q8ZY4pL8otSzgjLj6t", "symbol": "USDT", "decimals": 6},
    "type": "Transfer",
}


def test_a_repeated_window_is_read_from_memory_not_the_api() -> None:
    session = _CountingSession([ROW])
    client = _client(session)
    first = client._transfers_in_window(ROW["from"], 88957355, 88957385)
    calls_after_first = len(session.calls)
    second = client._transfers_in_window(ROW["from"], 88957355, 88957385)

    assert first == second, "the cached read has to be the same trace"
    assert len(session.calls) == calls_after_first, (
        "a repeat of the same window went back to TronGrid, which is the cost this cache exists to remove"
    )


def test_the_cached_rows_cannot_be_poisoned_by_the_caller() -> None:
    """The ingestion engine stamps every row with its analysis depth in place."""

    session = _CountingSession([ROW])
    client = _client(session)
    first = client._transfers_in_window(ROW["from"], 88957355, 88957385)
    first[0]["analysisDepth"] = 2
    second = client._transfers_in_window(ROW["from"], 88957355, 88957385)
    assert "analysisDepth" not in second[0], "the cache handed out its own row and the caller's stamp stuck"


def test_the_cache_is_bounded(monkeypatch) -> None:
    import app.services.tron_client as module

    monkeypatch.setattr(module, "MAX_TRANSFER_CACHE_ENTRIES", 3)
    session = _CountingSession([ROW])
    client = _client(session)
    for block in range(88957355, 88957358):
        client._transfers_in_window(ROW["from"], block, block + 30)
    assert len(client._transfer_cache) == 3


class _FakeClient:
    """A client whose participant reads are slow enough to overlap if allowed."""

    def __init__(self, workers: int) -> None:
        self.parallel_fetch_workers = workers
        self.max_block_range = 50_000
        self.max_trace_addresses = 30
        self.max_logs = 5_000
        self.settings = Settings()
        self.in_flight = 0
        self.peak = 0
        self._lock = threading.Lock()

    def normalize_address(self, address: str) -> str:
        return address.lower()

    def log_tx_hash(self, log: dict) -> str:
        return str(log.get("transactionHash") or "")

    def resolve_block_range(self, from_block, to_block):
        return from_block, from_block + 4

    def get_transfer_logs_for_contract(self, address, from_block, to_block):
        return []

    ROOT = "0x" + "a" * 40

    def get_transfer_logs_for_participant(self, address, from_block, to_block):
        with self._lock:
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
        time.sleep(0.05)
        with self._lock:
            self.in_flight -= 1
        if address == self.ROOT:
            return [
                {
                    "blockNumber": 1,
                    "logIndex": index,
                    "transactionHash": f"0x{index:064x}",
                    "topics": [
                        "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef",
                        "0x" + "0" * 24 + self.ROOT[2:],
                        "0x" + "0" * 24 + f"{index:040x}",
                    ],
                    "data": "0x" + f"{1:064x}",
                }
                for index in range(6)
            ]
        return []


def _request():
    from app.models.schemas import AnalyzeRequest

    return AnalyzeRequest(target=_FakeClient.ROOT, chain="ethereum", from_block=1, to_block=5, max_depth=2)


def test_a_level_of_participant_reads_can_run_together() -> None:
    sequential = _FakeClient(workers=1)
    IngestionEngine().fetch(_request(), sequential)
    assert sequential.peak == 1, "the sequential client must not overlap its own reads"

    parallel = _FakeClient(workers=MAX_PARALLEL_FETCHES)
    result = IngestionEngine().fetch(_request(), parallel)
    assert parallel.peak > 1, "the level ran one read at a time, which is the latency this change removes"
    assert len(result.raw_logs) == 6, "the trace itself must not change with the fetch order"
