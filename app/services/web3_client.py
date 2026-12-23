from __future__ import annotations

from collections.abc import Iterable
import logging
import time
from typing import Any

from web3 import Web3

from app.core.addressing import EVM_CODEC
from app.core.config import Settings
from app.core.exceptions import RpcConnectionError, RpcQueryError
from app.models.schemas import TokenMetadata
from app.services.backoff import is_retryable_message, retry_with_backoff


TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"

# Provider error fragments that mean "narrow the block range and try again"
# (Alchemy log-response caps, Infura 10k result limits, Ankr range limits, ...).
LOG_LIMIT_ERROR_MARKERS = (
    "more than",
    "response size",
    "query returned more",
    "range too large",
    "block range is too",
    "too many results",
    "limit exceeded",
    "exceed",
)
ERC721_TRANSFER_TOPIC = TRANSFER_TOPIC

# A provider's name, for logs and for the note in a payload. An endpoint URL
# carries the key, so the label is the only part of one that is ever written
# down. The order matters only where one name contains another.
PROVIDER_MARKERS = (
    ("alchemy", "Alchemy"),
    ("ankr", "Ankr"),
    ("infura", "Infura"),
    ("quicknode", "QuickNode"),
    ("blockscout", "Blockscout"),
)

# How long the backup is asked first after the primary refuses a call. A
# provider that is down would otherwise cost its full retry backoff on every
# call of a trace; a minute is long enough to finish one trace and short enough
# that the next trace asks the primary again.
PRIMARY_REFUSAL_WINDOW_SECONDS = 60.0


def provider_label(url: str | None) -> str:
    """A name for the provider an endpoint belongs to, safe to log."""

    text = (url or "").lower()
    for marker, label in PROVIDER_MARKERS:
        if marker in text:
            return label
    return "custom" if text else "none"

ERC20_STRING_ABI: list[dict[str, Any]] = [
    {
        "constant": True,
        "inputs": [],
        "name": "symbol",
        "outputs": [{"name": "", "type": "string"}],
        "payable": False,
        "stateMutability": "view",
        "type": "function",
    },
    {
        "constant": True,
        "inputs": [],
        "name": "decimals",
        "outputs": [{"name": "", "type": "uint8"}],
        "payable": False,
        "stateMutability": "view",
        "type": "function",
    },
]

ERC20_BYTES32_SYMBOL_ABI: list[dict[str, Any]] = [
    {
        "constant": True,
        "inputs": [],
        "name": "symbol",
        "outputs": [{"name": "", "type": "bytes32"}],
        "payable": False,
        "stateMutability": "view",
        "type": "function",
    }
]

ERC721_NAME_ABI: list[dict[str, Any]] = [
    {
        "constant": True,
        "inputs": [],
        "name": "name",
        "outputs": [{"name": "", "type": "string"}],
        "payable": False,
        "stateMutability": "view",
        "type": "function",
    }
]


logger = logging.getLogger(__name__)


class EthereumClient:
    """EVM trace client: eth_getLogs over one chain's RPC endpoint.

    A deployment may name a second endpoint from a different company. It is
    asked only when the first refuses a call, and the ask is per call: a call
    every provider refuses fails the request the way a single provider's
    refusal always has, so a partly-read trace is never returned as a whole
    one.
    """

    address_codec = EVM_CODEC

    @property
    def max_block_range(self) -> int:
        return self.settings.max_block_range

    @property
    def max_trace_addresses(self) -> int:
        return self.settings.max_trace_addresses

    def normalize_address(self, address: str) -> str:
        return self.checksum_address(address)

    def __init__(
        self,
        settings: Settings,
        rpc_url: str | None = None,
        fallback_rpc_url: str | None = None,
    ) -> None:
        self.settings = settings
        self.rpc_url = rpc_url or settings.ethereum_rpc_url
        # A backup that is the same endpoint adds nothing, so it is dropped
        # rather than asked twice.
        self.fallback_rpc_url = (
            fallback_rpc_url if fallback_rpc_url and fallback_rpc_url != self.rpc_url else None
        )
        self._providers: list[tuple[str, Web3]] = [self._build_provider(self.rpc_url)]
        if self.fallback_rpc_url:
            self._providers.append(self._build_provider(self.fallback_rpc_url))
        self._active_provider = 0
        self._prefer_fallback_until = 0.0
        self._warnings: list[str] = []
        self._noted_providers: set[str] = set()
        self._timestamp_cache: dict[int, int] = {}
        self._token_cache: dict[str, TokenMetadata] = {}

    def _build_provider(self, url: str) -> tuple[str, Web3]:
        provider = Web3.HTTPProvider(
            url,
            request_kwargs={"timeout": self.settings.rpc_timeout_seconds},
        )
        return provider_label(url), Web3(provider)

    @property
    def w3(self) -> Web3:
        """The endpoint the call being made now is going to."""

        return self._providers[self._active_provider][1]

    @property
    def provider_names(self) -> list[str]:
        return [label for label, _ in self._providers]

    def ensure_connected(self) -> None:
        last_error: Exception | None = None
        for index, (label, w3) in enumerate(self._providers):
            self._active_provider = index
            try:
                _ = w3.eth.chain_id  # real round-trip RPC call; is_connected() silently returns False on HTTPS
            except Exception as exc:
                last_error = exc
                logger.info(
                    "rpc_provider_unavailable",
                    extra={
                        "event_name": "rpc_failure",
                        "action": "check provider connection",
                        "provider": label,
                        "error_type": type(exc).__name__,
                    },
                )
                continue
            if index > 0:
                self._note_fallback(label)
                self._prefer_fallback_until = time.monotonic() + PRIMARY_REFUSAL_WINDOW_SECONDS
            return
        logger.error(
            "rpc_call_failed",
            extra={
                "event_name": "rpc_failure",
                "action": "check provider connection",
                "error_type": type(last_error).__name__ if last_error else "Unknown",
            },
        )
        raise RpcConnectionError(
            "Could not reach RPC provider",
            details={"providers": self.provider_names, "error": str(last_error)},
        ) from last_error

    def checksum_address(self, address: str) -> str:
        try:
            return Web3.to_checksum_address(address)
        except Exception as exc:
            raise RpcQueryError("Invalid Ethereum address", details={"address": address}) from exc

    def resolve_block_range(self, from_block: int, to_block: int | str) -> tuple[int, int]:
        if to_block == "latest":
            latest = self._rpc_call(lambda: self.w3.eth.block_number, "fetch latest block number")
            end_block = int(latest)
        else:
            end_block = int(to_block)
        if end_block < from_block:
            raise RpcQueryError(
                "to_block must be greater than or equal to from_block",
                details={"from_block": from_block, "to_block": end_block},
            )
        return from_block, end_block

    def get_transfer_logs_for_contract(self, contract_address: str, from_block: int, to_block: int) -> list[dict[str, Any]]:
        return self.get_logs(
            from_block=from_block,
            to_block=to_block,
            filter_address=self.checksum_address(contract_address),
            topics=[TRANSFER_TOPIC],
        )

    def get_transfer_logs_for_participant(self, participant_address: str, from_block: int, to_block: int) -> list[dict[str, Any]]:
        topic_address = address_to_topic(self.checksum_address(participant_address))
        outgoing = self.get_logs(from_block=from_block, to_block=to_block, topics=[TRANSFER_TOPIC, topic_address, None])
        incoming = self.get_logs(from_block=from_block, to_block=to_block, topics=[TRANSFER_TOPIC, None, topic_address])
        merged: dict[tuple[str, int], dict[str, Any]] = {}
        for log in outgoing + incoming:
            key = (self.log_tx_hash(log), int(log.get("logIndex", 0)))
            merged[key] = log
        return sorted(merged.values(), key=lambda item: (int(item.get("blockNumber", 0)), int(item.get("logIndex", 0))))

    def get_transfer_logs_for_transaction(self, tx_hash: str) -> list[dict[str, Any]]:
        receipt = self._rpc_call(lambda: self.w3.eth.get_transaction_receipt(tx_hash), "fetch transaction receipt")
        logs = []
        for log in receipt.get("logs", []):
            topics = [normalize_hex(topic) for topic in log.get("topics", [])]
            if topics and topics[0].lower() == TRANSFER_TOPIC:
                logs.append(normalize_log(log))
        return sorted(logs, key=lambda item: int(item.get("logIndex", 0)))

    def get_logs(
        self,
        *,
        from_block: int,
        to_block: int,
        topics: list[str | None],
        filter_address: str | None = None,
    ) -> list[dict[str, Any]]:
        logs: list[dict[str, Any]] = []
        for start, end in self._block_chunks(from_block, to_block):
            logs.extend(
                self._get_logs_in_range(
                    start_block=start,
                    end_block=end,
                    topics=topics,
                    filter_address=filter_address,
                )
            )
        return logs

    def _get_logs_in_range(
        self,
        *,
        start_block: int,
        end_block: int,
        topics: list[str | None],
        filter_address: str | None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "fromBlock": start_block,
            "toBlock": end_block,
            "topics": topics,
        }
        if filter_address is not None:
            params["address"] = filter_address
        try:
            chunk = self._rpc_call(lambda: self.w3.eth.get_logs(params), "fetch transfer logs")
        except RpcQueryError as exc:
            if start_block < end_block and self._is_log_limit_error(exc):
                midpoint = (start_block + end_block) // 2
                logger.info(
                    "log_range_split",
                    extra={"from_block": start_block, "to_block": end_block, "split_at": midpoint},
                )
                return self._get_logs_in_range(
                    start_block=start_block,
                    end_block=midpoint,
                    topics=topics,
                    filter_address=filter_address,
                ) + self._get_logs_in_range(
                    start_block=midpoint + 1,
                    end_block=end_block,
                    topics=topics,
                    filter_address=filter_address,
                )
            raise RpcQueryError(
                "The RPC provider could not return transfer logs for this block range. "
                "Try a narrower From/To block window and retry.",
                details={"from_block": start_block, "to_block": end_block, "error": str(exc.details.get("error", exc.message))},
            ) from exc
        return [normalize_log(log) for log in chunk]

    @staticmethod
    def _is_log_limit_error(exc: RpcQueryError) -> bool:
        text = f"{exc.message} {exc.details}".lower()
        return any(marker in text for marker in LOG_LIMIT_ERROR_MARKERS)

    def get_block_timestamp(self, block_number: int) -> int:
        if block_number in self._timestamp_cache:
            return self._timestamp_cache[block_number]
        block = self._rpc_call(lambda: self.w3.eth.get_block(block_number), "fetch block timestamp")
        timestamp = int(block.get("timestamp", 0))
        self._timestamp_cache[block_number] = timestamp
        return timestamp

    def get_token_metadata(self, contract_address: str) -> TokenMetadata:
        checksum = self.checksum_address(contract_address)
        cache_key = checksum.lower()
        if cache_key in self._token_cache:
            return self._token_cache[cache_key]

        symbol = self._read_symbol(checksum) or f"TKN-{checksum[2:8]}"
        decimals = self._read_decimals(checksum)
        metadata = TokenMetadata(contract_address=checksum, symbol=symbol, decimals=decimals)
        self._token_cache[cache_key] = metadata
        return metadata

    def _read_symbol(self, contract_address: str) -> str | None:
        # The contract is built inside the call, not before it: a call answered
        # by the backup provider has to read through the backup's endpoint.
        try:
            value = self._rpc_call(
                lambda: self.w3.eth.contract(address=contract_address, abi=ERC20_STRING_ABI)
                .functions.symbol()
                .call(),
                "read token symbol",
            )
        except Exception:
            try:
                value = self._rpc_call(
                    lambda: self.w3.eth.contract(address=contract_address, abi=ERC20_BYTES32_SYMBOL_ABI)
                    .functions.symbol()
                    .call(),
                    "read token bytes32 symbol",
                )
            except Exception:
                return None
        if isinstance(value, bytes):
            return value.rstrip(b"\x00").decode("utf-8", errors="ignore") or None
        return str(value)[:32] if value is not None else None

    def _read_decimals(self, contract_address: str) -> int:
        try:
            value = self._rpc_call(
                lambda: self.w3.eth.contract(address=contract_address, abi=ERC20_STRING_ABI)
                .functions.decimals()
                .call(),
                "read token decimals",
            )
            decimals = int(value)
            return decimals if 0 <= decimals <= 255 else 18
        except Exception:
            return 18

    def _block_chunks(self, from_block: int, to_block: int) -> Iterable[tuple[int, int]]:
        chunk_size = self.settings.block_chunk_size
        start = from_block
        while start <= to_block:
            end = min(to_block, start + chunk_size - 1)
            yield start, end
            start = end + 1

    def _rpc_call(self, operation: Any, action: str) -> Any:
        last_error: Exception | None = None
        for index in self._provider_order():
            label, _w3 = self._providers[index]
            self._active_provider = index
            try:
                result = retry_with_backoff(operation, should_retry=lambda exc: is_retryable_message(str(exc)))
            except Exception as exc:
                last_error = exc
                logger.info(
                    "rpc_provider_refused",
                    extra={
                        "event_name": "rpc_fallback",
                        "action": action,
                        "provider": label,
                        "error_type": type(exc).__name__,
                    },
                )
                continue
            if index != 0:
                self._note_fallback(label)
                self._prefer_fallback_until = time.monotonic() + PRIMARY_REFUSAL_WINDOW_SECONDS
            return result
        # Every configured provider refused this call. A trace is never handed
        # back half-read: the request fails here, as it did with one provider.
        self._prefer_fallback_until = 0.0
        logger.error(
            "rpc_call_failed",
            extra={
                "event_name": "rpc_failure",
                "action": action,
                "error_type": type(last_error).__name__ if last_error else "Unknown",
            },
        )
        raise RpcQueryError(
            f"RPC failed while attempting to {action}",
            details={"providers": self.provider_names, "error": str(last_error)},
        ) from last_error

    def _provider_order(self) -> list[int]:
        """Which endpoint answers this call first, and in what order.

        The primary is first unless it has just refused a call, in which case
        the backup is asked first for one short window so a provider that is
        down does not pay its retry backoff on every call of the same trace.
        Every call still needs an answer from one of them.
        """

        if len(self._providers) < 2:
            return [0]
        if time.monotonic() < self._prefer_fallback_until:
            return list(range(1, len(self._providers))) + [0]
        return list(range(len(self._providers)))

    def _note_fallback(self, label: str) -> None:
        """Say once per trace which provider answered after the primary refused."""

        if label in self._noted_providers:
            return
        self._noted_providers.add(label)
        primary = self._providers[0][0]
        self._warnings.append(
            f"Part of this trace was read through {label}, the backup RPC provider, because "
            f"{primary} refused those calls. Every call was answered by one provider or the other."
        )

    def take_warnings(self) -> list[str]:
        """Warnings collected during a trace, handed to the caller once."""

        collected, self._warnings = self._warnings, []
        self._noted_providers = set()
        return collected

    @staticmethod
    def log_tx_hash(log: dict[str, Any]) -> str:
        return normalize_hex(log.get("transactionHash", "0x"))


def normalize_log(log: Any) -> dict[str, Any]:
    item = dict(log)
    item["address"] = normalize_hex(item.get("address", "0x"))
    item["topics"] = [normalize_hex(topic) for topic in item.get("topics", [])]
    item["data"] = normalize_hex(item.get("data", "0x"))
    item["transactionHash"] = normalize_hex(item.get("transactionHash", "0x"))
    item["blockNumber"] = int(item.get("blockNumber", 0))
    item["logIndex"] = int(item.get("logIndex", 0))
    return item


def normalize_hex(value: Any) -> str:
    if isinstance(value, str):
        return value
    if hasattr(value, "hex"):
        text = value.hex()
        return text if text.startswith("0x") else f"0x{text}"
    if isinstance(value, int):
        return hex(value)
    return str(value)


def address_to_topic(address: str) -> str:
    return "0x" + address.lower().removeprefix("0x").rjust(64, "0")
