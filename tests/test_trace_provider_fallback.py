"""The second RPC provider, and the rule that a trace is never half-read.

Alchemy is the primary and Ankr the backup, chosen because one company's
outage (Blockscout refused for five hours on 20 December) used to end a case
with no ranking at all. What is tested here is the fallback as the product
promises it: per call, invisible when the primary is healthy, recorded when it
is not, and never a substitute for an answer.
"""

from __future__ import annotations

import pytest

from app.core.chains import resolve_fallback_rpc_url
from app.core.config import Settings
from app.core.exceptions import RpcConnectionError, RpcQueryError
from app.services.web3_client import EthereumClient, provider_label


PRIMARY_URL = "https://eth-mainnet.g.alchemy.com/v2/primary-key"
BACKUP_URL = "https://rpc.ankr.com/eth/backup-key"
REFUSAL = "execution reverted"


class FakeEth:
    """One provider's chain surface, answering or refusing every call."""

    def __init__(self, answer: int, error: Exception | None = None) -> None:
        self.answer = answer
        self.error = error
        self.calls = 0

    @property
    def block_number(self) -> int:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.answer

    @property
    def chain_id(self) -> int:
        return self.block_number


class FakeWeb3:
    def __init__(self, answer: int, error: Exception | None = None) -> None:
        self.eth = FakeEth(answer, error)


def client_with(
    *,
    primary_error: Exception | None = None,
    backup_error: Exception | None = None,
) -> EthereumClient:
    client = EthereumClient(Settings(), rpc_url=PRIMARY_URL, fallback_rpc_url=BACKUP_URL)
    client._providers = [
        ("Alchemy", FakeWeb3(103, primary_error)),
        ("Ankr", FakeWeb3(104, backup_error)),
    ]
    return client


def test_the_backup_is_configured_for_ethereum_only_when_the_variable_is_set():
    assert resolve_fallback_rpc_url("ethereum", environ={}) is None
    assert (
        resolve_fallback_rpc_url("ethereum", environ={"ANKR_ETHEREUM_RPC_URL": BACKUP_URL}) == BACKUP_URL
    )
    # A chain with no backup variable never reads through one.
    assert resolve_fallback_rpc_url("polygon", environ={"ANKR_ETHEREUM_RPC_URL": BACKUP_URL}) is None


def test_a_provider_label_never_carries_the_key_in_the_url():
    assert provider_label(PRIMARY_URL) == "Alchemy"
    assert provider_label(BACKUP_URL) == "Ankr"
    assert "primary-key" not in provider_label(PRIMARY_URL)
    assert provider_label(None) == "none"


def test_primary_answers_and_the_backup_is_never_asked():
    client = client_with()

    answer = client._rpc_call(lambda: client.w3.eth.block_number, "fetch latest block number")

    assert answer == 103
    assert client._providers[1][1].eth.calls == 0
    assert client.take_warnings() == []


def test_primary_refuses_and_the_backup_answers_the_call():
    client = client_with(primary_error=RuntimeError(REFUSAL))

    answer = client._rpc_call(lambda: client.w3.eth.block_number, "fetch latest block number")

    assert answer == 104
    assert client._providers[0][1].eth.calls == 1


def test_the_payload_says_which_provider_answered_once_per_trace():
    client = client_with(primary_error=RuntimeError(REFUSAL))

    for _ in range(3):
        client._rpc_call(lambda: client.w3.eth.block_number, "fetch latest block number")

    warnings = client.take_warnings()
    assert len(warnings) == 1, "the note is one sentence per trace, not one per call"
    note = warnings[0]
    assert "Ankr" in note and "Alchemy" in note
    assert "backup RPC provider" in note
    # Handed to the caller once, so the next trace starts clean.
    assert client.take_warnings() == []


def test_both_refuse_and_the_call_fails_loudly():
    client = client_with(
        primary_error=RuntimeError(REFUSAL),
        backup_error=RuntimeError("invalid params"),
    )

    with pytest.raises(RpcQueryError) as excinfo:
        client._rpc_call(lambda: client.w3.eth.block_number, "fetch latest block number")

    assert "RPC failed while attempting to fetch latest block number" in excinfo.value.message
    assert excinfo.value.details["providers"] == ["Alchemy", "Ankr"]
    assert "invalid params" in excinfo.value.details["error"]


def test_a_refused_primary_is_asked_second_for_a_short_window():
    client = client_with(primary_error=RuntimeError(REFUSAL))
    assert client._provider_order() == [0, 1]

    client._rpc_call(lambda: client.w3.eth.block_number, "fetch latest block number")

    # The primary just refused, so the next call in the same trace asks the
    # backup first instead of paying the primary's retry backoff again.
    assert client._provider_order() == [1, 0]


def test_connection_check_passes_when_either_provider_answers():
    client = client_with(primary_error=RuntimeError(REFUSAL))

    client.ensure_connected()

    assert client.take_warnings(), "a trace read through the backup says so"


def test_connection_check_fails_only_when_every_provider_refuses():
    client = client_with(primary_error=RuntimeError(REFUSAL), backup_error=RuntimeError("invalid params"))

    with pytest.raises(RpcConnectionError) as excinfo:
        client.ensure_connected()

    assert excinfo.value.details["providers"] == ["Alchemy", "Ankr"]


def test_a_backup_equal_to_the_primary_is_dropped():
    client = EthereumClient(Settings(), rpc_url=PRIMARY_URL, fallback_rpc_url=PRIMARY_URL)

    assert client.provider_names == ["Alchemy"]
    assert client._provider_order() == [0]
