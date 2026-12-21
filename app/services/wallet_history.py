"""Wider history for the wallets a case is about to rank.

A case traces a handful of blocks, and production clamps the trace to
``MAX_BLOCK_RANGE`` blocks (5 by default), so the model used to see a five-block
slice of every wallet it scored. Scored at that width the shipped artifact is
close to chance: 0.554 ROC AUC on a 147-wallet holdout, against 0.947 when the
same artifact sees the wallet's wider fetched history, and the high band fires on
17.9% of ordinary wallets against 1.3% widened. This module fetches more of each
ranked wallet's own transfers so the model scores the wallet rather than the
slice.

It is bounded on purpose, because every page is an API call:

* only wallets that can appear in the ranking are widened (the engine decides);
* the depth is configuration, so a deployment can trade cost against accuracy;
* everything fetched is cached, so a second trace of the same case is cheap;
* a wallet whose history cannot be fetched keeps its case-window features rather
  than being dropped or scored on nothing.
"""

from __future__ import annotations

import json
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.models.schemas import DecodedTransferEvent

# One Blockscout endpoint per chain, and only the chains that have one. The
# provider refuses a chain it has no endpoint for rather than reading another
# chain's history for the same address.
BLOCKSCOUT_BASES: dict[str, str] = {
    "ethereum": "https://eth.blockscout.com/api/v2",
}
BLOCKSCOUT_BASE = BLOCKSCOUT_BASES["ethereum"]
DEFAULT_HISTORY_TTL_SECONDS = 24 * 3600
DEFAULT_HISTORY_PAGES = 2
MAX_HISTORY_PAGES = 10

# Alchemy reads history through the same JSON-RPC URL the app already holds, so
# a deployment that traces through Alchemy can widen through it too. Each row
# records which provider produced it, because a case widened through both is a
# mixed set and has to say so.
ALCHEMY_SOURCE = "alchemy:eth"
BLOCKSCOUT_SOURCE = "blockscout:eth"
ALCHEMY_PAGE_SIZE = 1000
ALCHEMY_MAX_PAGE_SIZE = 1000
# A page is 1,000 rows here against 50 on Blockscout, so the depth a deployment
# wants is a different number per provider and the ceiling has to allow it.
MAX_ALCHEMY_PAGES = 20
ALCHEMY_TRANSFER_CATEGORY = ("erc20",)
# Etherscan is the second keyed source. A free key reads the same ERC-20
# transfers through its account API, so a refusal from both the public endpoint
# and Alchemy no longer ends the read. Its page is 100 rows, so its depth is its
# own number the way Alchemy's is, and the v2 endpoint carries the chain id in
# the query rather than in the host.
ETHERSCAN_SOURCE = "etherscan:eth"
ETHERSCAN_CHAIN_IDS: dict[str, int] = {"ethereum": 1}
ETHERSCAN_HISTORY_BASE = "https://api.etherscan.io/v2/api"
ETHERSCAN_PAGE_SIZE = 100
ETHERSCAN_MAX_PAGE_SIZE = 100
MAX_ETHERSCAN_PAGES = 40
FETCH_ATTEMPTS = 4
FETCH_BACKOFF_SECONDS = 0.4
# The public endpoint refuses in bursts rather than one request at a time, so a
# retry that waits less than a second tends to land inside the same burst and be
# refused with it. Measured on 20 December 2026: at 0.4s the retry rescued 7 of
# 342 reads and left 4 wallets failing twice; the same wallets answered two
# minutes later.
RETRY_BACKOFF_SECONDS = 2.0
RATE_LIMIT_CODES = frozenset({-32005, 429})
HISTORY_COMPLETE = "complete"
HISTORY_PAGE_CAP = "page_cap"
HISTORY_RATE_LIMITED = "rate_limited"
HISTORY_READ_ERROR = "read_error"
HISTORY_DISABLED = "disabled"


@dataclass(frozen=True)
class HistoryBudget:
    """How much widening a deployment is willing to pay for."""

    pages: int = DEFAULT_HISTORY_PAGES

    def __post_init__(self) -> None:
        if self.pages < 0 or self.pages > MAX_HISTORY_PAGES:
            raise ValueError(f"history pages must be between 0 and {MAX_HISTORY_PAGES}, got {self.pages}")

    @property
    def enabled(self) -> bool:
        return self.pages > 0


@dataclass(frozen=True)
class HistoryFetch:
    """What one provider returned, which provider it was, and how it ended.

    ``fallback_from`` names the provider that was asked first and could not
    answer. A history assembled after a refusal is a different claim from one
    read straight through, and it has to say so rather than pass as normal.
    """

    rows: list[dict]
    source: str = ""
    status: str = HISTORY_COMPLETE
    fallback_from: str = ""
    # How many reads had to be asked for twice. The public endpoint answers a
    # share of single requests with a 500 while it is otherwise healthy, so a
    # wallet that came back complete on the second ask carries the same rows as
    # one that came back first time and a different story about how they were
    # obtained. The count is kept so the story can be told.
    retried: int = 0


@dataclass(frozen=True)
class WalletHistory:
    """A wallet's widened history, with the provider that produced it.

    ``source`` names the provider that actually answered, so a wallet Alchemy
    could not read is marked as a Blockscout wallet rather than passed off as an
    Alchemy one. ``status`` says why a fetch ended early: the page budget ran
    out, the provider rate-limited, or the read failed.
    """

    events: list[DecodedTransferEvent]
    source: str = ""
    status: str = HISTORY_COMPLETE
    fallback_from: str = ""
    retried: int = 0


class WalletHistoryCache:
    """One row per (address, chain, pages): the fetched events, with a TTL."""

    def __init__(self, db_path: Path, *, ttl_seconds: int = DEFAULT_HISTORY_TTL_SECONDS) -> None:
        self.db_path = Path(db_path)
        self.ttl_seconds = ttl_seconds
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.execute("pragma journal_mode=wal")
        return connection

    CREATE = """
        create table if not exists wallet_history (
            address text not null,
            chain text not null,
            provider text not null default '',
            pages integer not null,
            events_json text not null,
            fetched_at integer not null,
            source text not null default '',
            status text not null default '',
            retried integer not null default 0,
            primary key (address, chain, provider, pages)
        )
        """

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(self.CREATE)
            columns = {row[1] for row in connection.execute("pragma table_info(wallet_history)")}
            # A cache written before providers had a name keeps working: the
            # older rows are Blockscout rows, which is what they were.
            if "source" not in columns:
                connection.execute("alter table wallet_history add column source text not null default ''")
            if "status" not in columns:
                connection.execute("alter table wallet_history add column status text not null default ''")
            if "retried" not in columns:
                # A row cached before the retry existed was read once. Zero is
                # the true count for it, not a missing value.
                connection.execute("alter table wallet_history add column retried integer not null default 0")
            if "provider" not in columns:
                # The provider is part of the key. Without it, flipping the
                # provider would serve the other provider's cached history for
                # the whole TTL and a comparison would measure one source twice.
                connection.execute("alter table wallet_history rename to wallet_history_unkeyed")
                connection.execute(self.CREATE)
                connection.execute(
                    "insert into wallet_history "
                    "(address, chain, provider, pages, events_json, fetched_at, source, status) "
                    "select address, chain, coalesce(nullif(source, ''), ?), pages, events_json, fetched_at, "
                    "coalesce(nullif(source, ''), ?), coalesce(nullif(status, ''), ?) "
                    "from wallet_history_unkeyed",
                    (BLOCKSCOUT_SOURCE, BLOCKSCOUT_SOURCE, HISTORY_COMPLETE),
                )
                connection.execute("drop table wallet_history_unkeyed")

    def get(
        self, address: str, chain: str, pages: int, provider: str = BLOCKSCOUT_SOURCE
    ) -> tuple[list[dict], str, str, int] | None:
        """``(events, source, status, retried)``, or None when nothing usable is cached."""

        with self._connect() as connection:
            row = connection.execute(
                "select events_json, fetched_at, source, status, retried from wallet_history "
                "where address = ? and chain = ? and provider = ? and pages = ?",
                (address.lower(), chain, provider, pages),
            ).fetchone()
        if row is None:
            return None
        events_json, fetched_at, source, status, retried = row
        if self.ttl_seconds and int(time.time()) - int(fetched_at) > self.ttl_seconds:
            return None
        return (
            json.loads(events_json),
            source or BLOCKSCOUT_SOURCE,
            status or HISTORY_COMPLETE,
            int(retried or 0),
        )

    def put(
        self,
        address: str,
        chain: str,
        pages: int,
        events: list[dict],
        source: str = BLOCKSCOUT_SOURCE,
        status: str = HISTORY_COMPLETE,
        provider: str | None = None,
        retried: int = 0,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                "insert or replace into wallet_history "
                "(address, chain, provider, pages, events_json, fetched_at, source, status, retried) "
                "values (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    address.lower(),
                    chain,
                    provider or source or BLOCKSCOUT_SOURCE,
                    pages,
                    json.dumps(events),
                    int(time.time()),
                    source,
                    status,
                    int(retried),
                ),
            )

    def count(self) -> int:
        with self._connect() as connection:
            return int(connection.execute("select count(*) from wallet_history").fetchone()[0])


def fetch_evm_history(
    address: str, pages: int, *, timeout: float = 20.0, base_url: str = BLOCKSCOUT_BASE
) -> list[dict]:
    """ERC-20 transfers for one address, newest first, up to ``pages`` pages."""

    items: list[dict] = []
    params: dict | None = {"type": "ERC-20"}
    for _ in range(pages):
        query = "&".join(f"{key}={value}" for key, value in (params or {}).items())
        url = f"{base_url}/addresses/{address}/token-transfers" + (f"?{query}" if query else "")
        request = urllib.request.Request(
            url, headers={"accept": "application/json", "user-agent": "cupel-wallet-history/1"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            break
        items.extend(payload.get("items") or [])
        params = payload.get("next_page_params")
        if not params:
            break
    return items


def _rpc_call(rpc_url: str, payload: dict, timeout: float) -> dict:
    """One JSON-RPC POST, with the URL never echoed into an error."""

    request = urllib.request.Request(
        rpc_url,
        data=json.dumps(payload).encode(),
        headers={
            "content-type": "application/json",
            "accept": "application/json",
            "user-agent": "cupel-wallet-history/1",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _alchemy_page(
    direction: dict,
    page_key: str | None,
    *,
    rpc_url: str,
    timeout: float,
    page_size: int,
) -> tuple[list[dict], str | None, str]:
    """One page of one direction. Returns ``(transfers, next page key, status)``."""

    call: dict = {
        "fromBlock": "0x0",
        "toBlock": "latest",
        "category": list(ALCHEMY_TRANSFER_CATEGORY),
        "maxCount": hex(page_size),
        "withMetadata": True,
        "excludeZeroValue": False,
        "order": "desc",
        **direction,
    }
    if page_key:
        call["pageKey"] = page_key
    payload = {"jsonrpc": "2.0", "id": 1, "method": "alchemy_getAssetTransfers", "params": [call]}
    for attempt in range(FETCH_ATTEMPTS):
        last_attempt = attempt + 1 >= FETCH_ATTEMPTS
        try:
            body = _rpc_call(rpc_url, payload, timeout)
        except urllib.error.HTTPError as exc:
            rate_limited = exc.code in RATE_LIMIT_CODES
            if rate_limited and not last_attempt:
                time.sleep(FETCH_BACKOFF_SECONDS * (2**attempt))
                continue
            return [], None, HISTORY_RATE_LIMITED if rate_limited else HISTORY_READ_ERROR
        except (OSError, ValueError):
            if not last_attempt:
                time.sleep(FETCH_BACKOFF_SECONDS * (2**attempt))
                continue
            return [], None, HISTORY_READ_ERROR
        error = body.get("error") or {}
        if error:
            code = int(error.get("code") or 0)
            rate_limited = code in RATE_LIMIT_CODES
            if rate_limited and not last_attempt:
                time.sleep(FETCH_BACKOFF_SECONDS * (2**attempt))
                continue
            return [], None, HISTORY_RATE_LIMITED if rate_limited else HISTORY_READ_ERROR
        result = body.get("result") or {}
        return result.get("transfers") or [], result.get("pageKey") or None, HISTORY_COMPLETE
    return [], None, HISTORY_RATE_LIMITED


def _alchemy_log_index(item: dict, tx_hash: str, sender: str, recipient: str, value: int) -> int:
    """The transfer's index inside its transaction.

    Alchemy's ``uniqueId`` is ``<hash>:<index>`` for a log-based transfer and
    ``<hash>:external`` for a native one, so the index is read from it when it
    is there. Without one it is derived from the transfer itself, the same way
    the TRON client derives it, so de-duplication against the case window still
    lines up instead of collapsing a wallet's transfers in one transaction.
    """

    _, _, suffix = str(item.get("uniqueId") or "").partition(":")
    if suffix.isdigit():
        return int(suffix)
    from app.services.tron_client import stable_log_index

    return stable_log_index(tx_hash, sender, recipient, value)


def _alchemy_row(item: dict) -> dict | None:
    """An Alchemy transfer in the row shape the rest of this module reads."""

    contract = item.get("rawContract") or {}
    sender = item.get("from")
    recipient = item.get("to")
    raw_value = contract.get("value")
    if not (sender and recipient and raw_value):
        return None
    try:
        value = int(str(raw_value), 16)
    except ValueError:
        return None
    # ERC-20's own default is 18 when a token does not say, and zero is not a
    # neutral fallback: a value at zero decimals is a trillion times the real
    # one, and the value features sum amounts, so one such row dominates a
    # wallet's ratio. A row that leans on the default is marked, so a dump says
    # which rows those were rather than hiding the assumption.
    raw_decimals = contract.get("decimal")
    assumed_decimals = raw_decimals in (None, "", "0x")
    try:
        decimals = int(str(raw_decimals), 16) if not assumed_decimals else 18
    except ValueError:
        decimals = 18
        assumed_decimals = True
    try:
        block_number = int(str(item.get("blockNum") or "0x0"), 16)
    except ValueError:
        block_number = 0
    tx_hash = str(item.get("hash") or "")
    metadata = item.get("metadata") or {}
    return {
        "block_number": block_number,
        "log_index": _alchemy_log_index(item, tx_hash, sender, recipient, value),
        "timestamp": metadata.get("blockTimestamp") or "",
        "transaction_hash": tx_hash,
        "from": {"hash": sender},
        "to": {"hash": recipient},
        "total": {"value": str(value)},
        "token": {
            "address_hash": contract.get("address") or "0x" + "0" * 40,
            "symbol": item.get("asset") or "UNKNOWN",
            "decimals": decimals,
            "decimals_assumed": assumed_decimals,
        },
    }


def fetch_alchemy_history(
    address: str,
    pages: int,
    *,
    rpc_url: str,
    timeout: float = 20.0,
    page_size: int = ALCHEMY_PAGE_SIZE,
) -> HistoryFetch:
    """ERC-20 transfers for one address through Alchemy, in Blockscout's row shape.

    A wallet's transfers sit on both sides of it and Alchemy filters by one side
    at a time, so every page is one call for what the wallet sent and one for
    what it received. The page budget is per direction, the way it is per wallet
    on the Blockscout path.
    """

    size = max(1, min(int(page_size), ALCHEMY_MAX_PAGE_SIZE))
    depth = max(1, int(pages))
    rows: list[dict] = []
    status = HISTORY_COMPLETE
    for direction in ({"fromAddress": address}, {"toAddress": address}):
        page_key: str | None = None
        for _ in range(depth):
            transfers, page_key, page_status = _alchemy_page(
                direction, page_key, rpc_url=rpc_url, timeout=timeout, page_size=size
            )
            if page_status != HISTORY_COMPLETE:
                # A partial read is not a history: the caller falls back to the
                # other provider rather than widening on half a wallet.
                return HistoryFetch(rows=[], source=ALCHEMY_SOURCE, status=page_status)
            rows.extend(row for row in (_alchemy_row(item) for item in transfers) if row is not None)
            if not page_key:
                break
        else:
            if page_key:
                status = HISTORY_PAGE_CAP
    return HistoryFetch(rows=rows, source=ALCHEMY_SOURCE, status=status)


def _etherscan_row(item: dict) -> dict | None:
    """An Etherscan ``tokentx`` row in the shape the rest of this module reads.

    Etherscan returns the same transfer fields as the other two providers under
    different names, so the mapping is the whole job: a row that cannot be read
    as a transfer is dropped rather than guessed at, and a row that leans on the
    18-decimal default is marked, exactly as the Alchemy rows are.
    """

    sender = item.get("from")
    recipient = item.get("to")
    raw_value = item.get("value")
    if not (sender and recipient and raw_value not in (None, "")):
        return None
    try:
        value = int(str(raw_value))
    except ValueError:
        return None
    raw_decimals = item.get("tokenDecimal")
    assumed_decimals = raw_decimals in (None, "")
    try:
        decimals = 18 if assumed_decimals else int(str(raw_decimals))
    except ValueError:
        decimals = 18
        assumed_decimals = True
    try:
        block_number = int(str(item.get("blockNumber") or "0"))
    except ValueError:
        block_number = 0
    try:
        stamp = int(str(item.get("timeStamp") or "0"))
    except ValueError:
        stamp = 0
    tx_hash = str(item.get("hash") or "")
    raw_index = item.get("logIndex")
    try:
        log_index = None if raw_index in (None, "") else int(str(raw_index))
    except ValueError:
        log_index = None
    if log_index is None:
        from app.services.tron_client import stable_log_index

        log_index = stable_log_index(tx_hash, sender, recipient, value)
    timestamp = (
        datetime.fromtimestamp(stamp, tz=timezone.utc).isoformat().replace("+00:00", "Z") if stamp else ""
    )
    return {
        "block_number": block_number,
        "log_index": log_index,
        "timestamp": timestamp,
        "transaction_hash": tx_hash,
        "from": {"hash": sender},
        "to": {"hash": recipient},
        "total": {"value": str(value)},
        "token": {
            "address_hash": str(item.get("contractAddress") or "0x" + "0" * 40),
            "symbol": str(item.get("tokenSymbol") or "UNKNOWN"),
            "decimals": decimals,
            "decimals_assumed": assumed_decimals,
        },
    }


def _etherscan_page(params: dict[str, str], *, base_url: str, timeout: float) -> tuple[list[dict], str]:
    """One page of ``tokentx``, or the reason the page could not be read."""

    url = f"{base_url}?{urllib.parse.urlencode(params)}"
    payload: dict | None = None
    for attempt in range(2):
        request = urllib.request.Request(
            url, headers={"accept": "application/json", "user-agent": "skelf-wallet-history/1"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and not attempt:
                time.sleep(RETRY_BACKOFF_SECONDS)
                continue
            return [], HISTORY_RATE_LIMITED if exc.code == 429 else HISTORY_READ_ERROR
        except (OSError, ValueError):
            if not attempt:
                time.sleep(RETRY_BACKOFF_SECONDS)
                continue
            return [], HISTORY_READ_ERROR
    if payload is None:
        return [], HISTORY_READ_ERROR
    status = str(payload.get("status", ""))
    message = str(payload.get("message", ""))
    result = payload.get("result")
    if status == "1" and isinstance(result, list):
        return result, HISTORY_COMPLETE
    combined = f"{message} {result}".lower()
    if status == "0" and ("no transactions found" in combined or "no records found" in combined):
        # An address with no ERC-20 transfers is a read that finished, not one
        # that failed: the two used to be the same value here and they are not
        # the same fact.
        return [], HISTORY_COMPLETE
    if "rate limit" in combined or "too many" in combined:
        return [], HISTORY_RATE_LIMITED
    return [], HISTORY_READ_ERROR


def fetch_etherscan_history(
    address: str,
    pages: int,
    *,
    api_key: str | None,
    base_url: str = ETHERSCAN_HISTORY_BASE,
    chain_id: int = 1,
    timeout: float = 20.0,
    page_size: int = ETHERSCAN_PAGE_SIZE,
) -> HistoryFetch:
    """ERC-20 transfers for one address through Etherscan, in Blockscout's row shape.

    A page holds 100 rows, so the depth a deployment wants is its own number and
    not Blockscout's. A page that cannot be read ends the read rather than
    returning the rows collected so far: half a wallet scored as a whole one is
    the failure this module exists to avoid, so a partial read reports its
    failure and the caller keeps the first provider's refusal.
    """

    if not api_key:
        return HistoryFetch(rows=[], source=ETHERSCAN_SOURCE, status=HISTORY_DISABLED)
    size = max(1, min(int(page_size), ETHERSCAN_MAX_PAGE_SIZE))
    depth = max(1, int(pages))
    rows: list[dict] = []
    for page in range(1, depth + 1):
        items, page_status = _etherscan_page(
            {
                "chainid": str(chain_id),
                "module": "account",
                "action": "tokentx",
                "address": address,
                "page": str(page),
                "offset": str(size),
                "sort": "desc",
                "apikey": api_key,
            },
            base_url=base_url,
            timeout=timeout,
        )
        if page_status != HISTORY_COMPLETE:
            return HistoryFetch(rows=[], source=ETHERSCAN_SOURCE, status=page_status)
        rows.extend(row for row in (_etherscan_row(item) for item in items) if row is not None)
        if len(items) < size:
            return HistoryFetch(rows=rows, source=ETHERSCAN_SOURCE, status=HISTORY_COMPLETE)
    return HistoryFetch(rows=rows, source=ETHERSCAN_SOURCE, status=HISTORY_PAGE_CAP)


def fetch_evm_history_status(
    address: str, pages: int, *, timeout: float = 20.0, base_url: str = BLOCKSCOUT_BASE
) -> "HistoryFetch":
    """Blockscout rows, with a failed call visible as a failure.

    The list-returning fetch treats an error and an empty history the same way,
    and they are not the same fact: the public endpoint answers a share of
    addresses with a 500, and a wallet that was refused is not a wallet with no
    activity. Rows read before the failure are kept, and the status says the
    read did not finish.
    """

    items: list[dict] = []
    params: dict | None = {"type": "ERC-20"}
    retried = 0
    for _ in range(max(1, int(pages))):
        query = "&".join(f"{key}={value}" for key, value in (params or {}).items())
        url = f"{base_url}/addresses/{address}/token-transfers" + (f"?{query}" if query else "")
        payload: dict | None = None
        for attempt in range(2):
            request = urllib.request.Request(
                url, headers={"accept": "application/json", "user-agent": "cupel-wallet-history/1"}
            )
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    payload = json.load(response)
                break
            except (OSError, ValueError):
                payload = None
                if attempt:
                    # Asked twice and refused twice: the read did not finish.
                    return HistoryFetch(
                        rows=items,
                        source=BLOCKSCOUT_SOURCE,
                        status=HISTORY_READ_ERROR,
                        retried=retried,
                    )
                # One retry, and only on a refusal. Measured on 20 December
                # 2026: a single-page read of this endpoint comes back 500 about
                # one time in fifteen while the endpoint is up and neighbouring
                # reads are succeeding, so a refusal is a coin toss worth tossing
                # again rather than a fact about the wallet. The count travels
                # with the rows, so a read that took two asks says so.
                retried += 1
                time.sleep(RETRY_BACKOFF_SECONDS)
        if payload is None:
            return HistoryFetch(
                rows=items, source=BLOCKSCOUT_SOURCE, status=HISTORY_READ_ERROR, retried=retried
            )
        items.extend(payload.get("items") or [])
        params = payload.get("next_page_params")
        if not params:
            break
    return HistoryFetch(rows=items, source=BLOCKSCOUT_SOURCE, status=HISTORY_COMPLETE, retried=retried)


def to_event(item: dict) -> DecodedTransferEvent | None:
    """Blockscout transfer row to the app's event model."""

    token = item.get("token") or {}
    total = item.get("total") or {}
    sender = (item.get("from") or {}).get("hash")
    recipient = (item.get("to") or {}).get("hash")
    if not (sender and recipient and total.get("value") is not None):
        return None
    decimals = int(token.get("decimals") or 0)
    raw_value = int(total["value"])
    timestamp = item.get("timestamp") or ""
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00")) if timestamp else None
    except ValueError:
        parsed = None
    return DecodedTransferEvent(
        contract_address=str(token.get("address_hash") or "0x" + "0" * 40),
        event_type="erc20_transfer",
        asset_standard="ERC20",
        from_address=sender,
        to_address=recipient,
        value_raw=max(raw_value, 0),
        amount=raw_value / (10**decimals) if decimals else float(raw_value),
        token_symbol=str(token.get("symbol") or "UNKNOWN"),
        decimals=decimals,
        block_number=int(item.get("block_number") or 0),
        block_timestamp=int(parsed.timestamp()) if parsed else 0,
        tx_hash=str(item.get("transaction_hash") or ""),
        log_index=int(item.get("log_index") or 0),
    )


class WalletHistoryProvider:
    """Cache in front of the history fetch: Blockscout, then Alchemy, then Etherscan.

    Alchemy is tried first for a chain it can serve, because it pages 1,000
    transfers at a time against Blockscout's 50 and one page therefore covers
    wallets the public endpoint cannot page at all. A wallet Alchemy cannot
    read - rate-limited, failed, or no key in the environment - falls through to
    Etherscan when this deployment holds a key for it, and only a wallet that
    every configured source refused is marked with the first source's refusal.
    A wallet read from a stand-in carries that source, so the case still scores
    the wallet and the set says where each row came from.
    """

    def __init__(
        self,
        cache: WalletHistoryCache,
        *,
        budget: HistoryBudget | None = None,
        fetcher=fetch_evm_history_status,
        bases: dict[str, str] | None = None,
        alchemy_rpc_url: str | None = None,
        alchemy_fetcher=fetch_alchemy_history,
        alchemy_pages: int | None = None,
        etherscan_api_key: str | None = None,
        etherscan_base_url: str = ETHERSCAN_HISTORY_BASE,
        etherscan_fetcher=fetch_etherscan_history,
        etherscan_pages: int | None = None,
        etherscan_chain_id: int = 1,
        timeout: float = 20.0,
    ) -> None:
        self.cache = cache
        self.budget = budget or HistoryBudget()
        self.fetcher = fetcher
        self.bases = dict(bases if bases is not None else BLOCKSCOUT_BASES)
        self.alchemy_rpc_url = alchemy_rpc_url
        self.alchemy_fetcher = alchemy_fetcher
        self.etherscan_api_key = etherscan_api_key
        self.etherscan_base_url = etherscan_base_url
        self.etherscan_fetcher = etherscan_fetcher
        self.etherscan_chain_id = etherscan_chain_id
        self.timeout = timeout
        # Alchemy's depth is its own number: a page there is 1,000 transfers
        # against Blockscout's 50, so the depth Blockscout needs to reach a
        # wallet's history is twenty times too shallow here.
        if alchemy_pages is not None and not 1 <= alchemy_pages <= MAX_ALCHEMY_PAGES:
            raise ValueError(f"alchemy pages must be between 1 and {MAX_ALCHEMY_PAGES}, got {alchemy_pages}")
        self.alchemy_pages = alchemy_pages
        # Etherscan's page is 100 rows, so its depth is its own number too.
        if etherscan_pages is not None and not 1 <= etherscan_pages <= MAX_ETHERSCAN_PAGES:
            raise ValueError(
                f"etherscan pages must be between 1 and {MAX_ETHERSCAN_PAGES}, got {etherscan_pages}"
            )
        self.etherscan_pages = etherscan_pages

    def supports(self, chain: str) -> bool:
        """Whether this deployment can read history for a chain at all."""

        return self.budget.enabled and chain.lower() in self.bases

    def alchemy_ready(self, chain: str) -> bool:
        """Whether Alchemy can serve this chain's history here.

        The URL has to name Alchemy: the same variable carries whatever RPC the
        deployment traces through, and a plain node answers no transfer API.
        """

        return chain.lower() == "ethereum" and "alchemy" in (self.alchemy_rpc_url or "").lower()

    def alchemy_depth(self) -> int:
        """Pages per direction when Alchemy is the one being asked."""

        return self.alchemy_pages if self.alchemy_pages is not None else self.budget.pages

    def etherscan_ready(self, chain: str) -> bool:
        """Whether Etherscan can serve this chain's history here.

        It needs a key: the API answers an unkeyed read with a rate-limit error,
        so a deployment without one is not a deployment that can ask it.
        """

        return chain.lower() in ETHERSCAN_CHAIN_IDS and bool(self.etherscan_api_key)

    def etherscan_depth(self) -> int:
        """Pages per wallet when Etherscan is the one being asked."""

        return self.etherscan_pages if self.etherscan_pages is not None else self.budget.pages

    def _fetch(self, address: str, chain_key: str) -> HistoryFetch:
        """Blockscout first, then Alchemy, then Etherscan.

        The measured numbers are Blockscout's, so on a healthy day this reads
        exactly what every published figure was computed from and neither
        fallback runs. When Blockscout refuses a read, the wallet used to be
        scored as a quiet one; now it is read somewhere else and the row says
        it was, and a refusal from both keyed sources is still a refusal rather
        than an empty wallet.
        """

        primary = self._blockscout_fetch(address, chain_key, status_if_ok=HISTORY_COMPLETE)
        if primary.status != HISTORY_READ_ERROR:
            return primary
        if self.alchemy_ready(chain_key):
            fallback = self.alchemy_fetcher(
                address, self.alchemy_depth(), rpc_url=self.alchemy_rpc_url, timeout=self.timeout
            )
            if fallback.status in (HISTORY_COMPLETE, HISTORY_PAGE_CAP):
                return HistoryFetch(
                    rows=fallback.rows,
                    source=ALCHEMY_SOURCE,
                    status=fallback.status,
                    fallback_from=BLOCKSCOUT_SOURCE,
                    retried=primary.retried,
                )
        if self.etherscan_ready(chain_key):
            second = self.etherscan_fetcher(
                address,
                self.etherscan_depth(),
                api_key=self.etherscan_api_key,
                base_url=self.etherscan_base_url,
                chain_id=self.etherscan_chain_id,
                timeout=self.timeout,
            )
            if second.status in (HISTORY_COMPLETE, HISTORY_PAGE_CAP):
                return HistoryFetch(
                    rows=second.rows,
                    source=ETHERSCAN_SOURCE,
                    status=second.status,
                    fallback_from=BLOCKSCOUT_SOURCE,
                    retried=primary.retried,
                )
        # Every configured source refused: keep the first refusal rather than an
        # empty read, so the case says the wallet was not read.
        return primary

    def _blockscout_fetch(self, address: str, chain_key: str, *, status_if_ok: str) -> HistoryFetch:
        """A Blockscout read, with its own failure kept rather than flattened."""

        result = self.fetcher(address, self.budget.pages, base_url=self.bases[chain_key])
        if isinstance(result, HistoryFetch):
            # The fallback is marked by its source, and keeps Alchemy's reason
            # when Alchemy is what sent us here.
            status = result.status if result.status != HISTORY_COMPLETE else status_if_ok
            return HistoryFetch(
                rows=result.rows, source=BLOCKSCOUT_SOURCE, status=status, retried=result.retried
            )
        return HistoryFetch(rows=result, source=BLOCKSCOUT_SOURCE, status=status_if_ok)

    def _cached_fetch(self, address: str, chain_key: str) -> HistoryFetch:
        # Key the cache on the provider that was asked, not the one that
        # answered: a wallet widened through the fallback is still a wallet the
        # Alchemy path has read, and re-reading it would spend the same calls.
        requested = BLOCKSCOUT_SOURCE
        depth = self.budget.pages
        cached = self.cache.get(address, chain_key, depth, requested)
        if cached is None:
            fetched = self._fetch(address, chain_key)
            # A fallback read is cached under its own key, so the next trace
            # after the outage re-reads the source instead of serving the
            # stand-in for the whole TTL. The key names the source that answered:
            # two stand-ins are not interchangeable, and a wallet read through
            # Etherscan must not be served back as an Alchemy read.
            key = f"{requested}+fallback:{fetched.source}" if fetched.fallback_from else requested
            self.cache.put(
                address,
                chain_key,
                depth,
                fetched.rows,
                fetched.source,
                fetched.status,
                provider=key,
                retried=fetched.retried,
            )
            return fetched
        rows, source, status, retried = cached
        return HistoryFetch(rows=rows, source=source, status=status, retried=retried)

    def history_rows_with_source(self, address: str, chain: str = "ethereum") -> HistoryFetch:
        """The raw rows behind a read, for a dump.

        A dump carries facts, not features: the rows are what the provider said,
        and the scoring happens wherever they are read, so a change in either
        the provider or the feature code stays visible as itself.
        """

        if not self.supports(chain):
            return HistoryFetch(rows=[], source="", status=HISTORY_DISABLED)
        return self._cached_fetch(address, chain.lower())

    def history_with_source(self, address: str, chain: str = "ethereum") -> WalletHistory:
        if not self.supports(chain):
            return WalletHistory(events=[], source="", status=HISTORY_DISABLED)
        fetched = self._cached_fetch(address, chain.lower())
        events = [event for event in (to_event(row) for row in fetched.rows) if event is not None]
        return WalletHistory(
            events=events,
            source=fetched.source,
            status=fetched.status,
            fallback_from=fetched.fallback_from,
            retried=fetched.retried,
        )

    def history(self, address: str, chain: str = "ethereum") -> list[DecodedTransferEvent]:
        return self.history_with_source(address, chain).events

    def history_for(self, addresses: list[str], chain: str = "ethereum") -> dict[str, list[DecodedTransferEvent]]:
        return {address.lower(): self.history(address, chain) for address in addresses}
