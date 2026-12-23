"""TRC-20 wallet features under the cross-chain-correct rules.

``app/services/ml/features.py`` computes the thirteen features the risk model
was fitted on. Four of its assumptions hold on Ethereum and break on TRON, and
each one moves a feature the model actually weights:

* **Windows are counted in blocks.** Two blocks is 24 seconds on Ethereum and
  6 on TRON, so the same setting measures a quarter of the behaviour. Here a
  window is always a wall-clock number of seconds.
* **Value is summed across token contracts.** Raw or decimal-normalised units
  from different contracts are not the same currency, so a wallet that moves
  USDT and a six-decimal sh*tcoin gets an out/in ratio that means nothing. Here
  every value ratio is computed per contract and combined by flow count.
* **Addresses are lowercased.** TRON base58 is case-sensitive: lowercasing
  merges distinct accounts and quietly undercounts counterparty breadth, the
  model's heaviest weight.
* **Rental traffic is behaviour.** Energy and bandwidth rental makes a wallet
  look like it transacts with many counterparties when it is buying resources.
  Operators are excluded from the counterparty and roundtrip features.

The weights are not fitted here. This module only produces the vector; scoring
stays ``RiskModel.score`` so a per-chain model and the shared model remain
comparable.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

MAX_RATIO = 10.0
DEFAULT_WINDOW_SECONDS = 24
FEATURE_NAMES = (
    "out_in_ratio",
    "counterparty_breadth",
    "max_fanout",
    "same_block_ratio",
    "activity_volume",
    "one_off_counterparty_ratio",
    "value_retention",
    "token_breadth",
    "active_span",
    "burst_ratio",
    "top_recipient_share",
    "roundtrip_ratio",
    "sender_only_share",
)


@dataclass(frozen=True)
class TronTransfer:
    """One TRC-20 transfer, already decoded and already canonical."""

    contract: str
    from_address: str
    to_address: str
    amount: float
    block: int
    timestamp_ms: int


@dataclass
class TronFeatureConfig:
    window_seconds: int = DEFAULT_WINDOW_SECONDS
    per_contract_values: bool = True
    canonical_addresses: bool = True
    rental_operators: frozenset[str] = field(default_factory=frozenset)


def canonical_address(address: str, *, canonical: bool = True) -> str:
    """TRON base58 is case-sensitive; only EVM hex is safe to lowercase."""

    return address if canonical else address.lower()


def build_profiles(
    events: list[TronTransfer],
    config: TronFeatureConfig | None = None,
) -> dict[str, dict[str, float]]:
    """One feature dict per wallet that appears in ``events``."""

    config = config or TronFeatureConfig()
    canon = lambda a: canonical_address(a, canonical=config.canonical_addresses)  # noqa: E731
    rentals = {canon(a) for a in config.rental_operators}

    total_in: dict[str, float] = defaultdict(float)
    total_out: dict[str, float] = defaultdict(float)
    sent_to: dict[str, Counter[str]] = defaultdict(Counter)
    received_from: dict[str, Counter[str]] = defaultdict(Counter)
    count: dict[str, int] = defaultdict(int)
    blocks: dict[str, list[int]] = defaultdict(list)
    tokens: dict[str, set[str]] = defaultdict(set)
    outgoing: dict[str, list[tuple[int, str]]] = defaultdict(list)
    per_contract: dict[str, dict[str, dict]] = defaultdict(lambda: defaultdict(lambda: {
        "in": 0.0, "out": 0.0, "flows": 0, "sent": Counter(),
        "block_in": defaultdict(float), "block_out": defaultdict(float),
    }))

    for event in events:
        sender, recipient = canon(event.from_address), canon(event.to_address)
        token = event.contract
        amount = event.amount
        total_out[sender] += amount
        total_in[recipient] += amount
        count[sender] += 1
        blocks[sender].append(event.block)
        tokens[sender].add(token)
        outgoing[sender].append((event.timestamp_ms, recipient))
        slot = per_contract[sender][token]
        slot["out"] += amount
        slot["flows"] += 1
        slot["block_out"][event.block] += amount
        if recipient != sender:
            sent_to[sender][recipient] += 1
            received_from[recipient][sender] += 1
            count[recipient] += 1
            blocks[recipient].append(event.block)
            tokens[recipient].add(token)
            slot["sent"][recipient] += 1
            peer_slot = per_contract[recipient][token]
            peer_slot["in"] += amount
            peer_slot["flows"] += 1
            peer_slot["block_in"][event.block] += amount

    profiles: dict[str, dict[str, float]] = {}
    for address in sorted(set(total_in) | set(total_out)):
        peers = set(sent_to[address]) | set(received_from[address])
        if rentals:
            peers -= rentals
        unique = len(peers)
        both = len(set(sent_to[address]) & set(received_from[address]) - rentals)
        sender_only = len(set(received_from[address]) - set(sent_to[address]) - rentals)
        value_in, value_out = total_in[address], total_out[address]
        if config.per_contract_values:
            out_in = _weighted(_per_contract_ratio(per_contract[address], "out_in"))
            retention = _weighted(_per_contract_ratio(per_contract[address], "retention"))
            top_share = _weighted(_per_contract_ratio(per_contract[address], "top_share"))
        else:
            out_in = _ratio(value_out, value_in)
            retention = _ratio(min(value_in, value_out), max(value_in, value_out))
            top_share = _top_share(sent_to[address])
        profiles[address] = {
            "out_in_ratio": out_in,
            "counterparty_breadth": round(math.log1p(unique), 6),
            "max_fanout": float(_max_fanout(outgoing.get(address, []), config.window_seconds)),
            "same_block_ratio": _same_block_ratio(per_contract[address]) if config.per_contract_values
            else _same_block_ratio_flat(address, events, canon),
            "activity_volume": round(math.log1p(count[address]), 6),
            "one_off_counterparty_ratio": round(
                sum(1 for peer in peers if sent_to[address][peer] + received_from[address][peer] == 1) / unique, 6
            ) if unique else 0.0,
            "value_retention": retention,
            "token_breadth": round(math.log1p(len(tokens[address])), 6),
            "active_span": round(math.log1p(max(blocks[address]) - min(blocks[address])), 6) if blocks[address] else 0.0,
            "burst_ratio": _burst_ratio(outgoing.get(address, []), count[address], config.window_seconds),
            "top_recipient_share": top_share,
            "roundtrip_ratio": round(both / unique, 6) if unique else 0.0,
            "sender_only_share": round(sender_only / unique, 6) if unique else 0.0,
        }
    return profiles


def _ratio(numerator: float, denominator: float) -> float:
    return round(min(numerator / denominator, MAX_RATIO), 6) if denominator else 0.0


def _weighted(pairs: list[tuple[float, int]]) -> float:
    total = sum(weight for _, weight in pairs)
    return round(sum(value * weight for value, weight in pairs) / total, 6) if total else 0.0


def _per_contract_ratio(slots: dict[str, dict], kind: str) -> list[tuple[float, int]]:
    out: list[tuple[float, int]] = []
    for slot in slots.values():
        flows = slot["flows"]
        if not flows:
            continue
        if kind == "out_in":
            out.append((_ratio(slot["out"], slot["in"]), flows))
        elif kind == "retention":
            largest = max(slot["in"], slot["out"])
            out.append((round(min(slot["in"], slot["out"]) / largest, 6) if largest else 0.0, flows))
        else:
            sent = slot["sent"]
            total = sum(sent.values())
            out.append((round(max(sent.values()) / total, 6) if total else 0.0, flows))
    return out


def _same_block_ratio(slots: dict[str, dict]) -> float:
    ratios = []
    for slot in slots.values():
        for block in set(slot["block_in"]) | set(slot["block_out"]):
            incoming = slot["block_in"].get(block, 0.0)
            outgoing = slot["block_out"].get(block, 0.0)
            if max(incoming, outgoing):
                ratios.append(min(incoming, outgoing) / max(incoming, outgoing))
    return round(max(ratios, default=0.0), 6)


def _same_block_ratio_flat(address: str, events: list[TronTransfer], canon) -> float:
    block_in: dict[int, float] = defaultdict(float)
    block_out: dict[int, float] = defaultdict(float)
    for event in events:
        block_out[event.block] += event.amount if canon(event.from_address) == address else 0.0
        block_in[event.block] += event.amount if canon(event.to_address) == address else 0.0
    ratios = []
    for block in set(block_in) | set(block_out):
        incoming, outgoing = block_in[block], block_out[block]
        if max(incoming, outgoing):
            ratios.append(min(incoming, outgoing) / max(incoming, outgoing))
    return round(max(ratios, default=0.0), 6)


def _window(events: list[tuple[int, str]], start: int, seconds: int) -> list[tuple[int, str]]:
    return [item for item in events if 0 <= item[0] - start <= seconds * 1000]


def _max_fanout(outgoing: list[tuple[int, str]], seconds: int) -> int:
    ordered = sorted(outgoing)
    best = 0
    for index, (timestamp, _) in enumerate(ordered):
        best = max(best, len({recipient for _, recipient in _window(ordered[index:], timestamp, seconds)}))
    return best


def _burst_ratio(outgoing: list[tuple[int, str]], total: int, seconds: int) -> float:
    if not total or not outgoing:
        return 0.0
    ordered = sorted(outgoing)
    widest = 0
    for index, (timestamp, _) in enumerate(ordered):
        widest = max(widest, len(_window(ordered[index:], timestamp, seconds)))
    return round(widest / total, 6)


def _top_share(sent: Counter[str]) -> float:
    if not sent:
        return 0.0
    return round(max(sent.values()) / sum(sent.values()), 6)
