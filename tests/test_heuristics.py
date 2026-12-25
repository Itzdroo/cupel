from __future__ import annotations

import networkx as nx
import pytest

from app.models.schemas import HeuristicThresholds
from app.services.heuristics import ForensicsHeuristicsEngine

from conftest import address, make_event


@pytest.fixture()
def engine() -> ForensicsHeuristicsEngine:
    return ForensicsHeuristicsEngine()


def test_peeling_chain_detected(engine):
    a, b, c, d, e = (address(x) for x in ("aaa", "bbb", "ccc", "ddd", "eee"))
    events = [
        make_event(frm=a, to=b, amount=100, block=10),
        make_event(frm=b, to=c, amount=95, block=11),
        make_event(frm=c, to=d, amount=94, block=12),
        make_event(frm=d, to=e, amount=93, block=13),
    ]
    findings = engine.detect_peeling_chains(events)
    assert len(findings) == 1
    finding = findings[0]
    assert finding.type == "peeling_chain"
    assert finding.severity == "high"
    assert finding.evidence["hop_count"] == 3


def test_peeling_chain_respects_ratio_threshold(engine):
    a, b, c, d = (address(x) for x in ("aaa", "bbb", "ccc", "ddd"))
    events = [
        make_event(frm=a, to=b, amount=100, block=10),
        make_event(frm=b, to=c, amount=95, block=11),
        make_event(frm=c, to=d, amount=94, block=12),
    ]
    strict = HeuristicThresholds(peel_ratio=0.99)
    assert engine.detect_peeling_chains(events, thresholds=strict) == []
    assert len(engine.detect_peeling_chains(events)) == 1


def test_clean_flow_flags_nothing(engine):
    a, b = address("aaa"), address("bbb")
    events = [make_event(frm=a, to=b, amount=10, block=100)]
    findings = engine.analyze(nx.DiGraph(), events)
    assert findings == []


def test_splitter_mixer_fanout(engine):
    sender = address("sender")
    events = [
        make_event(frm=sender, to=address(f"rcpt{i}"), amount=5, block=20 + i // 3, log_index=i)
        for i in range(6)
    ]
    findings = engine.detect_splitter_mixers(events)
    assert len(findings) == 1
    assert findings[0].type == "splitter_mixer"
    assert findings[0].evidence["recipient_count"] == 6


def test_splitter_below_threshold_not_flagged(engine):
    sender = address("sender")
    events = [
        make_event(frm=sender, to=address(f"rcpt{i}"), amount=5, block=20, log_index=i)
        for i in range(5)
    ]
    assert engine.detect_splitter_mixers(events) == []


def test_flash_loan_same_block_loop(engine):
    x, p, q, r = (address(v) for v in ("xxxx", "pppp", "qqqq", "rrrr"))
    events = [
        make_event(frm=p, to=x, amount=100, block=30, log_index=0),
        make_event(frm=x, to=q, amount=60, block=30, log_index=1),
        make_event(frm=x, to=r, amount=40, block=30, log_index=2),
    ]
    findings = engine.detect_flash_loans(events)
    assert len(findings) == 1
    assert findings[0].type == "flash_loan"
    assert findings[0].node == x.lower()


def test_liquidity_drain_detected(engine):
    n, a, b = address("node"), address("aaaa"), address("bbbb")
    events = [
        make_event(frm=a, to=n, amount=100, block=40),
        make_event(frm=n, to=b, amount=90, block=41),
    ]
    findings = engine.detect_liquidity_drains(events)
    assert len(findings) == 1
    assert findings[0].type == "liquidity_drain"
    assert findings[0].severity == "medium"


def test_rug_pull_on_pool_role(engine):
    pool = address("pool")
    graph = nx.DiGraph()
    graph.add_node(pool, role="liquidity_pool_candidate", tags=[])
    events = [
        make_event(frm=address("user1"), to=pool, amount=40, block=50),
        make_event(frm=address("user2"), to=pool, amount=35, block=50),
        make_event(frm=address("user3"), to=pool, amount=25, block=50),
        make_event(frm=pool, to=address("out1"), amount=40, block=51),
        make_event(frm=pool, to=address("out2"), amount=35, block=51),
        make_event(frm=pool, to=address("out3"), amount=24, block=51),
    ]
    findings = engine.detect_rug_pulls(graph, events)
    assert len(findings) == 1
    assert findings[0].type == "rug_pull"
    assert findings[0].severity == "high"


def test_bridge_activity_detected(engine):
    hub = address("hub")
    events = []
    for i in range(3):
        events.append(make_event(frm=hub, to=address(f"dest{i}"), amount=10, block=60, log_index=i))
    for i in range(3):
        events.append(make_event(frm=address(f"src{i}"), to=hub, amount=10, block=61, log_index=i))
    findings = engine.detect_bridge_activity(events)
    assert len(findings) == 1
    assert findings[0].type == "bridge_activity"


# -- `path` is a list of addresses, `tx_hashes` is the list of transactions --
def _is_tx_hash(value: str) -> bool:
    return len(value) == 66 and value.startswith("0x")


def test_bridge_activity_path_carries_the_wallet_not_its_transactions(engine):
    hub = address("hub")
    events = []
    for i in range(3):
        events.append(make_event(frm=hub, to=address(f"dest{i}"), amount=10, block=60, log_index=i))
    for i in range(3):
        events.append(make_event(frm=address(f"src{i}"), to=hub, amount=10, block=61, log_index=i))
    finding = engine.detect_bridge_activity(events)[0]
    assert finding.path == [hub.lower()]
    assert not any(_is_tx_hash(item) for item in finding.path)
    assert len(finding.tx_hashes) == 6


def test_analyze_never_puts_a_transaction_hash_in_a_path(engine):
    """Every rule, on a case built to trip several of them at once."""

    graph = nx.DiGraph()
    hub = address("hub")
    events = []
    # Bridge: six events across five counterparties.
    for i in range(3):
        events.append(make_event(frm=hub, to=address(f"dest{i}"), amount=10, block=60, log_index=i))
    for i in range(3):
        events.append(make_event(frm=address(f"src{i}"), to=hub, amount=10, block=61, log_index=i))
    # Flash loan: same block in and out, several counterparties.
    flash = address("flash")
    events.append(make_event(frm=address("lender"), to=flash, amount=100, block=70, log_index=0))
    for i in range(2):
        events.append(make_event(frm=flash, to=address(f"out{i}"), amount=50, block=70, log_index=i + 1))
    # Liquidity drain: in, then nearly all of it out in the next block.
    drain = address("drain")
    events.append(make_event(frm=address("payer"), to=drain, amount=100, block=80, log_index=0))
    events.append(make_event(frm=drain, to=address("sink"), amount=95, block=81, log_index=0))
    for node in {hub, flash, drain, address("lender"), address("payer"), address("sink")}:
        graph.add_node(node)

    findings = engine.analyze(graph, events)
    assert findings, "the fixture is supposed to trip at least one rule"
    for finding in findings:
        offenders = [item for item in finding.path if _is_tx_hash(item)]
        assert not offenders, f"{finding.type} put a transaction hash in path: {offenders}"
