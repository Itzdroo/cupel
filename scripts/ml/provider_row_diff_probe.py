"""Diff Blockscout's rows against Alchemy's, in one process, in about forty lines.

The comparison said Alchemy scores worse on the same wallets, which is only
useful if we know whether its rows are less faithful. A dump cannot answer that
inside the app: the log window keeps about fifty lines and raw rows do not fit.
So this fetches both providers for the same few wallets, diffs them here, and
prints the answer rather than the data.

    python scripts/ml/provider_row_diff_probe.py
    python scripts/ml/provider_row_diff_probe.py --addresses 0x...,0x... --pages 2

Reads ETHEREUM_RPC_URL from the environment; that is the only place the key is.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.services.wallet_history import (  # noqa: E402
    ALCHEMY_PAGE_SIZE,
    BLOCKSCOUT_BASE,
    HISTORY_COMPLETE,
    fetch_alchemy_history,
    fetch_evm_history_status,
)
from scripts.ml.provider_row_diff import compare, summarise  # noqa: E402

FROZEN = ROOT / "app" / "data" / "ml" / "frozen_set.json"
DEFAULT_WALLETS = 5


def default_addresses(count: int) -> list[str]:
    """A few wallets the model can already score, so the diff is about rows."""

    rows = json.loads(FROZEN.read_text())["rows"]
    usable = [str(row["address"]).lower() for row in rows if not row.get("censored")]
    return usable[:count]


def assumed_decimals(rows: list[dict]) -> int:
    return sum(1 for row in rows if (row.get("token") or {}).get("decimals_assumed"))


def line_for(address: str, left: dict, right: dict, assumed: int = 0) -> list[str]:
    diff = compare(left, right)
    worst = ""
    if diff["value_deltas"]:
        top = diff["value_deltas"][0]
        worst = f" worst x{top['b_over_a']} on {str(top['token'])[:10]}"
    return [
        f"wallet ...{address[-6:]}",
        f"  rows at equal depth {diff['rows']['a']}/{diff['rows']['b']}  tokens {diff['distinct_tokens']['a']}/"
        f"{diff['distinct_tokens']['b']}  counterparties {diff['distinct_counterparties']['a']}/"
        f"{diff['distinct_counterparties']['b']}  zero-value {diff['zero_value_rows']['a']}/"
        f"{diff['zero_value_rows']['b']}  no-timestamp {diff['rows_without_timestamp']['a']}/"
        f"{diff['rows_without_timestamp']['b']}",
        f"  decimals blockscout {diff['decimals_seen']['a']}  alchemy {diff['decimals_seen']['b']}"
        + (f"  (alchemy rows that took the 18 default: {assumed})" if assumed else ""),
        f"  tokens only blockscout {len(diff['tokens_only_in_a'])} only alchemy "
        f"{len(diff['tokens_only_in_b'])}  value disagreements {len(diff['value_deltas'])}{worst}",
    ]


def verdict(findings: list[dict]) -> str:
    # Checked before the assumed-count so the probe answers on a mapper that
    # still falls back to zero: there, alchemy reports 0 decimals for a token
    # blockscout reports a real number for, and that is the whole story.
    if any(item.get("zero_decimals") and not item.get("zero_decimals_elsewhere") for item in findings):
        total = sum(item.get("zero_decimals", 0) for item in findings)
        return f"VERDICT decimals: {total} alchemy rows came back at 0 decimals where blockscout reported a real one"
    if any(item["assumed"] for item in findings):
        total = sum(item["assumed"] for item in findings)
        return f"VERDICT decimals: {total} alchemy rows carried no decimal count and took the 18 default"
    if any(item["no_timestamp"]["b"] for item in findings):
        return "VERDICT timestamps: alchemy rows arrived without a block timestamp"
    if any(item["tokens_only"]["b"] for item in findings):
        return "VERDICT token set: alchemy returned tokens blockscout did not"
    if any(item["rows"]["b"] != item["rows"]["a"] for item in findings):
        return "VERDICT row count: the two providers disagree on how many transfers exist"
    return "VERDICT no field differs: the rows agree and the scoring gap is elsewhere"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--addresses", default="", help="comma-separated; default is five scoreable frozen wallets")
    parser.add_argument(
        "--rows", type=int, default=200, help="rows asked of each provider, so neither is asked for less"
    )
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args()

    rpc_url = os.getenv("ETHEREUM_RPC_URL", "")
    if "alchemy" not in rpc_url.lower():
        print("provider_row_diff: ETHEREUM_RPC_URL is not an Alchemy endpoint")
        return 2

    addresses = [item.strip().lower() for item in args.addresses.split(",") if item.strip()]
    if not addresses:
        addresses = default_addresses(DEFAULT_WALLETS)

    # Equal depth, as a row budget rather than a page count: a page is 50 rows on
    # one side and 1,000 on the other, so asking both for "two pages" asks one
    # for a twentieth of the other and then calls the difference a finding.
    blockscout_pages = max(1, -(-args.rows // 50))
    alchemy_pages = max(1, -(-args.rows // ALCHEMY_PAGE_SIZE))

    findings: list[dict] = []
    for address in addresses:
        blockscout = fetch_evm_history_status(
            address, blockscout_pages, timeout=args.timeout, base_url=BLOCKSCOUT_BASE
        )
        if blockscout.status != HISTORY_COMPLETE:
            print(f"wallet ...{address[-6:]} blockscout read failed: {blockscout.status} ({len(blockscout.rows)} rows)")
            continue
        result = fetch_alchemy_history(address, alchemy_pages, rpc_url=rpc_url, timeout=args.timeout)
        if result.status != HISTORY_COMPLETE:
            print(f"wallet ...{address[-6:]} alchemy read failed: {result.status} ({len(result.rows)} rows)")
            continue
        # Same rows on both sides: the newest N each provider returned, where N
        # is what the shallower side managed, so depth is out of the question.
        depth = min(len(blockscout.rows), len(result.rows))
        alchemy_rows = result.rows[:depth]
        blockscout_rows = blockscout.rows[:depth]
        left, right = summarise(blockscout_rows), summarise(alchemy_rows)
        for line in line_for(address, left, right, assumed_decimals(alchemy_rows)):
            print(line)
        diff = compare(left, right)
        findings.append(
            {
                "zero_decimals": right["decimals_seen"].get(0, 0),
                "zero_decimals_elsewhere": left["decimals_seen"].get(0, 0),
                "assumed": assumed_decimals(alchemy_rows),
                "no_timestamp": diff["rows_without_timestamp"],
                "tokens_only": {"b": len(diff["tokens_only_in_b"])},
                "rows": diff["rows"],
            }
        )

    print(verdict(findings) if findings else "VERDICT nothing was fetched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
