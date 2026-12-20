"""The value card has to carry the partial marker, and keep carrying it.

#43 put the marker on the card so an investigator quoting "$207,545.11 routed in
1 hop" would see that the total came from a transfer list that had been cut. Two
later commits replaced app/static/app.js whole and deleted it without anyone
noticing, because nothing tested the card. This is that test.

It is two checks, because the failure had two halves: the payload has to keep
sending the flag, and the card has to keep rendering it.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from app.models.schemas import DecodedTransferEvent
from app.services.heuristics import PARTIAL_NOTE
from app.services.reporting import UseCaseReportBuilder

ROOT = "0x" + "a" * 40
CUT = "0x" + "b" * 40
WHOLE = "0x" + "c" * 40
APP_JS = Path(__file__).resolve().parents[1] / "app" / "static" / "app.js"


def _event(frm: str, to: str, amount: float, index: int) -> DecodedTransferEvent:
    return DecodedTransferEvent(
        contract_address="0x" + "d" * 40,
        event_type="erc20_transfer",
        asset_standard="ERC20",
        from_address=frm,
        to_address=to,
        value_raw=int(amount * 10**6),
        amount=amount,
        token_symbol="USDT",
        decimals=6,
        block_number=100 + index,
        block_timestamp=1_700_000_000 + index,
        tx_hash="0x" + f"{index:064x}",
        log_index=index,
    )


def _case():
    events = [
        _event(ROOT, CUT, 40_000.0, 0),
        _event(ROOT, WHOLE, 10_000.0, 1),
        _event(CUT, "0x" + "e" * 40, 39_000.0, 2),
        _event(WHOLE, "0x" + "f" * 40, 9_000.0, 3),
    ]
    graph = nx.DiGraph()
    for event in events:
        graph.add_edge(event.from_address, event.to_address, weight=event.amount)
    for node in graph.nodes:
        graph.nodes[node].setdefault("total_in", 0.0)
        graph.nodes[node].setdefault("total_out", 0.0)
    for event in events:
        graph.nodes[event.to_address]["total_in"] += event.amount
        graph.nodes[event.from_address]["total_out"] += event.amount
    return graph, events


def test_a_candidate_whose_wallet_was_cut_carries_the_marker_and_its_note() -> None:
    graph, events = _case()

    report = UseCaseReportBuilder().build(
        graph,
        events,
        [],
        profile="incident_response",
        root_target=ROOT,
        partial_wallets=frozenset({CUT.lower()}),
    )

    by_address = {row.address.lower(): row for row in report.ranked_dispersal_candidates}
    assert by_address[CUT.lower()].partial is True
    assert by_address[CUT.lower()].partial_note == PARTIAL_NOTE
    assert by_address[WHOLE.lower()].partial is False
    assert by_address[WHOLE.lower()].partial_note is None


def test_the_value_card_still_renders_the_marker() -> None:
    """A source-level guard, because the marker was deleted twice by overwrites.

    The card is built as an HTML string, so there is no DOM to assert against
    without a browser. What this pins is the one line whose absence is the bug:
    a candidate carrying the flag renders the note under the number.
    """

    source = APP_JS.read_text()

    assert "cand.partial ?" in source, "the value card no longer renders the partial marker"
    assert "cand.partial_note" in source, "the value card no longer renders the partial note"
    assert "Computed from partial transfer data." in source, "the marker lost its fallback text"
