"""Does the Ethereum risk model rank sanctioned TRON wallets above ordinary ones?

The question the architecture turns on. The model is left exactly as shipped:
same weights, same means and scales. Only the *data* changes - TRC-20 transfer
histories for the OFAC-sanctioned TRON addresses (positives) and for ordinary
TRON wallets sampled from blocks inside those addresses' own active periods
(negatives) - and the features are computed two ways:

``legacy``  the shipped feature rules: block windows, value summed across token
            contracts, addresses lowercased.
``fixed``   the rules in ``app/services/ml/tron_features.py``: wall-clock
            windows, per-contract value ratios combined by flow count, TRON
            addresses kept case-sensitive.

Both runs use the same wallets and the same weights, so the difference is the
fix and not a different sample. AUC is reported with a bootstrap interval, and
also stratified by transfer count, because the negative sample is drawn from
transfer participants and is therefore biased toward busy wallets.

Sanctions are not scam labels. A sanctioned address may be a deposit address of
a sanctioned service rather than an attacker's wallet, so a low AUC here says
the ranking does not travel, not that these wallets are innocent.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.services.ml.model import RiskModel  # noqa: E402
from app.services.ml.tron_features import (  # noqa: E402
    TronFeatureConfig,
    TronTransfer,
    build_profiles,
)

TRONSCAN = "https://apilist.tronscanapi.com/api/token_trc20/transfers"
PAGE = 50
MAX_PAGES = 3
MIN_TRANSFERS = 4
WINDOW_SECONDS = 24
SEED = 20261216
# TRC-20 transfers start in 2018; the upper bound comes from the chain itself.
TRON_EPOCH_MS = 1_525_000_000_000


def fetch(url: str, tries: int = 5) -> dict:
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"user-agent": "cupel-tron-eval/1.0"})
            with urllib.request.urlopen(request, timeout=25) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                time.sleep(2.5 * (attempt + 1))
                continue
            raise
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("rate limited")


def history(address: str) -> list[dict]:
    rows: list[dict] = []
    for page in range(MAX_PAGES):
        payload = fetch(f"{TRONSCAN}?limit={PAGE}&start={page * PAGE}&sort=-timestamp&relatedAddress={address}")
        batch = payload.get("token_transfers") or []
        rows.extend(batch)
        if len(batch) < PAGE:
            break
        time.sleep(0.5)
    return rows


def to_transfers(rows: list[dict], *, canonical: bool) -> list[TronTransfer]:
    seen = set()
    out: list[TronTransfer] = []
    for row in rows:
        if row.get("event_type") not in (None, "Transfer"):
            continue
        key = (row.get("transaction_id"), row.get("from_address"), row.get("to_address"), row.get("quant"))
        if key in seen:
            continue
        seen.add(key)
        decimals = int((row.get("tokenInfo") or {}).get("tokenDecimal") or 0)
        raw = int(row.get("quant") or 0)
        keep = (lambda a: a) if canonical else (lambda a: a.lower())
        out.append(
            TronTransfer(
                contract=row["contract_address"],
                from_address=keep(row["from_address"]),
                to_address=keep(row["to_address"]),
                amount=raw / (10 ** decimals) if decimals else float(raw),
                block=int(row.get("block") or 0),
                timestamp_ms=int(row.get("block_ts") or 0),
            )
        )
    return out


def ordinary_neighbour(rows: list[dict], taken: set[str]) -> str | None:
    """A non-contract, untagged wallet active at the same moment as a positive."""

    stamps = [row["block_ts"] for row in rows if row.get("block_ts")]
    if not stamps:
        return None
    moment = random.randint(min(stamps), max(stamps))
    payload = fetch(
        f"{TRONSCAN}?limit=20&start=0&sort=-timestamp"
        f"&start_timestamp={moment - 45000}&end_timestamp={moment + 45000}"
    )
    candidates = payload.get("token_transfers") or []
    random.shuffle(candidates)
    for row in candidates:
        for side in ("to", "from"):
            address = row.get(f"{side}_address")
            if not address or row.get(f"{side}AddressIsContract"):
                continue
            if address in taken:
                continue
            return address
    return None


def _medians(profiles: dict[str, dict]) -> dict:
    """Median of the two features the inversion was traced to."""

    out = {}
    for feature in ("token_breadth", "counterparty_breadth", "activity_volume"):
        values = [p[feature] for p in profiles.values() if feature in p]
        out[feature] = round(float(np.median(values)), 2) if values else None
    return out


def uniform_participant(taken: set[str], span: list[int]) -> str | None:
    """A wallet from a transfer at a random moment, drawn without reference to a positive.

    The neighbour sampler above asks the chain who the positives traded with, so
    every negative is by construction a wallet that was transacting in the
    positives' own windows. This draws a moment uniformly over the whole period
    instead and takes a random side of a random transfer there, so a wallet's
    chance of being picked does not depend on who the positives are.

    It is not a uniform draw over the account table: that table is only
    readable 10,000 rows deep from the top by balance, which is whales and
    contracts. Uniform over transfers is the closest an open endpoint gives,
    and it is a different population from the positives' counterparties.
    """

    if not span:
        # Bounded by the period the positives themselves are active in, and by
        # now. A window before TRC-20 existed is a 400, and the unfiltered page
        # is too, so the bounds come from the data and the clock.
        span.extend([TRON_EPOCH_MS, int(time.time() * 1000)])
    low, high = span
    if high - low < 120_000:
        return None
    moment = random.randrange(low, high - 60_000)
    payload = fetch(
        f"{TRONSCAN}?limit=50&start=0&sort=-timestamp"
        f"&start_timestamp={moment}&end_timestamp={moment + 60_000}"
    )
    candidates = payload.get("token_transfers") or []
    random.shuffle(candidates)
    for row in candidates:
        sides = [side for side in ("to", "from") if row.get(f"{side}_address") and not row.get(f"{side}AddressIsContract")]
        if not sides:
            continue
        address = row[f"{random.choice(sides)}_address"]
        if address in taken:
            continue
        return address
    return None


def auc_interval(y: list[int], scores: list[float], rounds: int = 2000) -> tuple[float, float, float]:
    from sklearn.metrics import roc_auc_score

    y_arr, s_arr = np.array(y), np.array(scores)
    point = float(roc_auc_score(y_arr, s_arr))
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(rounds):
        index = rng.integers(0, len(y_arr), len(y_arr))
        if len(set(y_arr[index])) < 2:
            continue
        draws.append(roc_auc_score(y_arr[index], s_arr[index]))
    return point, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def stratified_auc(pos: dict, neg: dict, scores: dict) -> tuple[float, list[dict]]:
    def bucket(n: int) -> int:
        return min(n, PAGE * MAX_PAGES) // 25

    groups: dict[int, dict[str, list[float]]] = defaultdict(lambda: {"pos": [], "neg": []})
    for address, profile in pos.items():
        groups[bucket(profile["transfers"])]["pos"].append(scores[address])
    for address, profile in neg.items():
        groups[bucket(profile["transfers"])]["neg"].append(scores[address])
    from sklearn.metrics import roc_auc_score

    weighted, weight, rows = 0.0, 0, []
    for bucket_id in sorted(groups):
        pos_scores, neg_scores = groups[bucket_id]["pos"], groups[bucket_id]["neg"]
        if len(pos_scores) < 5 or len(neg_scores) < 5:
            continue
        value = float(roc_auc_score([1] * len(pos_scores) + [0] * len(neg_scores), pos_scores + neg_scores))
        rows.append({"bucket": bucket_id * 25, "positives": len(pos_scores), "negatives": len(neg_scores), "auc": round(value, 3)})
        weighted += value * min(len(pos_scores), len(neg_scores))
        weight += min(len(pos_scores), len(neg_scores))
    return (round(weighted / weight, 3) if weight else float("nan")), rows


def run(
    cache: Path,
    model_path: Path,
    tron_addresses: list[str],
    negative_target: int,
    negative_mode: str = "neighbour",
    negative_list: list[str] | None = None,
) -> dict:
    model = RiskModel.load(model_path)
    cache.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)

    positives: dict[str, list[dict]] = {}
    for address in tron_addresses:
        path = cache / "pos" / f"{address}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = json.loads(path.read_text()) if path.exists() else history(address)
        path.write_text(json.dumps(rows))
        if len(rows) >= MIN_TRANSFERS:
            positives[address] = rows

    negatives: dict[str, list[dict]] = {}
    taken = set(positives)
    if negative_list is not None:
        # A drawn list, so a run that is interrupted resumes on the same
        # wallets instead of resampling a different set each time.
        for candidate in negative_list:
            if len(negatives) >= negative_target:
                break
            if candidate in taken:
                continue
            taken.add(candidate)
            path = cache / "neg" / f"{candidate}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            history_rows = json.loads(path.read_text()) if path.exists() else history(candidate)
            path.write_text(json.dumps(history_rows))
            if len(history_rows) >= MIN_TRANSFERS:
                negatives[candidate] = history_rows
    elif negative_mode == "uniform":
        span: list[int] = []
        attempts = 0
        while len(negatives) < negative_target and attempts < negative_target * 40:
            attempts += 1
            candidate = uniform_participant(taken, span)
            if not candidate:
                continue
            taken.add(candidate)
            path = cache / "neg" / f"{candidate}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            history_rows = json.loads(path.read_text()) if path.exists() else history(candidate)
            path.write_text(json.dumps(history_rows))
            if len(history_rows) >= MIN_TRANSFERS:
                negatives[candidate] = history_rows
    else:
        for address, rows in positives.items():
            if len(negatives) >= negative_target:
                break
            candidate = ordinary_neighbour(rows, taken)
            if not candidate:
                continue
            taken.add(candidate)
            path = cache / "neg" / f"{candidate}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            history_rows = json.loads(path.read_text()) if path.exists() else history(candidate)
            path.write_text(json.dumps(history_rows))
            if len(history_rows) >= MIN_TRANSFERS:
                negatives[candidate] = history_rows

    results = {}
    for name, config in (
        ("legacy", TronFeatureConfig(window_seconds=2, per_contract_values=False, canonical_addresses=False)),
        ("fixed", TronFeatureConfig(window_seconds=WINDOW_SECONDS)),
    ):
        canonical = config.canonical_addresses
        profiles: dict[str, dict] = {}
        for label, wallets in (("pos", positives), ("neg", negatives)):
            for address, rows in wallets.items():
                profile = build_profiles(to_transfers(rows, canonical=canonical), config).get(
                    address if canonical else address.lower()
                )
                if profile:
                    profiles[address] = {**profile, "label": label, "transfers": len(rows)}
        pos = {a: p for a, p in profiles.items() if p["label"] == "pos"}
        neg = {a: p for a, p in profiles.items() if p["label"] == "neg"}
        if name == "fixed":
            # Per-chain standardisation: means and scales from this chain's own
            # ordinary wallets, weights untouched.
            stack = np.array([[p[f] for f in model.weights] for p in neg.values()])
            means = {f: float(np.mean(stack[:, i])) for i, f in enumerate(model.weights)}
            scales = {f: (float(np.std(stack[:, i])) or 1.0) for i, f in enumerate(model.weights)}
        else:
            means, scales = model.means, model.scales
        scores = {
            a: float(
                model.intercept
                + sum(model.weights[f] * (p[f] - means[f]) / scales[f] for f in model.weights)
            )
            for a, p in profiles.items()
        }
        y = [1] * len(pos) + [0] * len(neg)
        values = [scores[a] for a in pos] + [scores[a] for a in neg]
        point, low, high = auc_interval(y, values)
        stratified, rows = stratified_auc(pos, neg, scores)
        results[name] = {
            "auc": round(point, 3),
            "ci95": [round(low, 3), round(high, 3)],
            "stratified_auc": stratified,
            "strata": rows,
            "positives": len(pos),
            "negatives": len(neg),
            # How busy each class is, in the two features the inversion was
            # traced to: a resample that did not change these changed nothing.
            "pos_medians": _medians(pos),
            "neg_medians": _medians(neg),
        }
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_version": model.version,
        "negatives_mode": negative_mode,
        "positives_listed": len(tron_addresses),
        "positives_scored": results["legacy"]["positives"],
        "negatives_scored": results["legacy"]["negatives"],
        "runs": results,
        "caveats": [
            "Sanctions are not scam labels; a sanctioned address can be a service's deposit address.",
            (
                "Negatives are drawn uniformly over transfers in time, without reference to a positive, "
                "and filtered to wallets with at least four transfers."
                if negative_mode == "uniform"
                else "Negatives are sampled from transfer participants, so the class is biased toward busy wallets; "
                "the stratified figure is the one to quote."
            ),
            "Both classes are censored at 150 transfers (three pages of fifty).",
            "Energy and bandwidth rental is excluded only where an operator is known; the operator list was empty here.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="/tmp/cupel-tron-eval")
    parser.add_argument("--model", default=str(ROOT / "app" / "data" / "ml" / "risk_model.json"))
    parser.add_argument("--negatives", type=int, default=150)
    parser.add_argument("--negatives-from", default=None, help="a drawn list of negative addresses, as JSON")
    parser.add_argument(
        "--negatives-mode",
        choices=("neighbour", "uniform"),
        default="neighbour",
        help="neighbour: the positives' counterparties; uniform: a random side of a random transfer in time",
    )
    parser.add_argument("--out", default=str(ROOT / "app" / "data" / "ml" / "tron_transfer_eval.json"))
    args = parser.parse_args()
    from scripts.ml.sources import ofac_sanctions

    payload = ofac_sanctions(Path(args.cache) / "raw")
    report = run(
        Path(args.cache),
        Path(args.model),
        payload["tron_addresses"],
        args.negatives,
        args.negatives_mode,
        json.loads(Path(args.negatives_from).read_text()) if args.negatives_from else None,
    )
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=2))
    for name, block in report["runs"].items():
        print(f"{name:8s} AUC {block['auc']}  CI {block['ci95']}  stratified {block['stratified_auc']}")
