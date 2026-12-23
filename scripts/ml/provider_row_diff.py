"""Diff two providers' rows for the same wallets, field by field.

A comparison that shows one provider scoring worse on the same wallets does not
say why. This does: it takes two dumps of raw rows for the same addresses and
reports, per wallet, the things a feature can feel - how many rows, how many
distinct tokens, how many distinct counterparties, how many zero-value rows,
which decimals each side reports, how many rows carry no timestamp, and how the
raw value sums compare per token.

    python scripts/ml/provider_row_diff.py --a blockscout.jsonl --b alchemy.jsonl

Both files are the shape the dumper writes: one JSON object per line with
address, status, source and rows.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def read(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        out[str(item["address"]).lower()] = item
    return out


def summarise(rows: list[dict]) -> dict:
    tokens = Counter()
    counterparties = set()
    zero_value = 0
    decimals = Counter()
    no_timestamp = 0
    value_by_token: dict[str, int] = defaultdict(int)
    for row in rows:
        # One key type on both sides: the contract address, lowercased, because
        # Blockscout returns lowercase and Alchemy returns checksummed, and a
        # comparison of the strings is a comparison of formatting.
        token = str((row.get("token") or {}).get("address_hash") or "?").lower()
        tokens[token] += 1
        for side in ("from", "to"):
            party = (row.get(side) or {}).get("hash")
            if party:
                counterparties.add(str(party).lower())
        raw = int(str((row.get("total") or {}).get("value") or "0"))
        if raw == 0:
            zero_value += 1
        # Decimals arrive as an int from one provider and a string from the
        # other; a mixed type makes every cross-provider equality false.
        raw_decimals = (row.get("token") or {}).get("decimals")
        try:
            decimals[int(raw_decimals)] += 1
        except (TypeError, ValueError):
            decimals[raw_decimals] += 1
        if not row.get("timestamp"):
            no_timestamp += 1
        value_by_token[token] += raw
    return {
        "rows": len(rows),
        "distinct_tokens": len(tokens),
        "distinct_counterparties": len(counterparties),
        "zero_value_rows": zero_value,
        "decimals_seen": dict(sorted(decimals.items(), key=lambda kv: str(kv[0]))),
        "rows_without_timestamp": no_timestamp,
        "tokens": set(tokens),
        "value_by_token": dict(value_by_token),
    }


def compare(a: dict, b: dict) -> dict:
    only_a = sorted(a["tokens"] - b["tokens"])
    only_b = sorted(b["tokens"] - a["tokens"])
    value_deltas = []
    for token in sorted(set(a["value_by_token"]) & set(b["value_by_token"])):
        left, right = a["value_by_token"][token], b["value_by_token"][token]
        if left != right:
            ratio = (right / left) if left else None
            value_deltas.append({"token": token, "a": left, "b": right, "b_over_a": round(ratio, 4) if ratio else None})
    return {
        "rows": {"a": a["rows"], "b": b["rows"]},
        "distinct_tokens": {"a": a["distinct_tokens"], "b": b["distinct_tokens"]},
        "distinct_counterparties": {"a": a["distinct_counterparties"], "b": b["distinct_counterparties"]},
        "zero_value_rows": {"a": a["zero_value_rows"], "b": b["zero_value_rows"]},
        "rows_without_timestamp": {"a": a["rows_without_timestamp"], "b": b["rows_without_timestamp"]},
        "decimals_seen": {"a": a["decimals_seen"], "b": b["decimals_seen"]},
        "tokens_only_in_a": only_a[:5],
        "tokens_only_in_b": only_b[:5],
        "value_deltas": value_deltas[:5],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--write", type=Path, default=None)
    args = parser.parse_args()

    left, right = read(args.a), read(args.b)
    shared = sorted(set(left) & set(right))
    report = {
        "wallets_in_a": len(left),
        "wallets_in_b": len(right),
        "shared": len(shared),
        "only_in_a": [address[-6:] for address in sorted(set(left) - set(right))][:10],
        "only_in_b": [address[-6:] for address in sorted(set(right) - set(left))][:10],
        "wallets": [],
    }
    for address in shared:
        entry = {
            "address_tail": address[-6:],
            "status": {"a": left[address].get("status"), "b": right[address].get("status")},
            "source": {"a": left[address].get("source"), "b": right[address].get("source")},
            "diff": compare(summarise(left[address].get("rows") or []), summarise(right[address].get("rows") or [])),
        }
        report["wallets"].append(entry)
    print(json.dumps(report, indent=2))
    if args.write:
        args.write.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
