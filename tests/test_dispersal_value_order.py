"""The report's candidate list is value order, and says so.

The report card sits beside the model's ranking, which is the list that ranks
suspects. This one is the structural list: where the value went. Printing its
composite as a percentage next to a model score made two different scales look
comparable, so the score is no longer printed and the order is value.
"""

from __future__ import annotations

from app.models.schemas import DecodedTransferEvent
from app.services.graph_builder import GraphConstructionFactory
from app.services.reporting import UseCaseReportBuilder

TOKEN = "0xdAC17F958D2ee523a2206206994597C13D831ec7"
ROOT = "0x1111111111111111111111111111111111111111"
EXCHANGE = "0x00000000000000000000000000000000000000ee"


def event(sender: str, recipient: str, amount: float, block: int, index: int = 0):
    return DecodedTransferEvent(
        contract_address=TOKEN,
        event_type="erc20_transfer",
        asset_standard="ERC20",
        from_address=sender,
        to_address=recipient,
        value_raw=int(amount * 1e6),
        amount=amount,
        token_symbol="USDT",
        decimals=6,
        block_number=block,
        block_timestamp=1_700_000_000 + block * 12,
        tx_hash=f"0x{block:064x}{index}",
        log_index=index,
    )


def case():
    """A large payout, a smaller one, and a mid-size payout to an exchange.

    The exchange bonus (0.35) is enough to lift the 200,000 payout over the
    900,000 one on the composite score, which is exactly the inversion this
    ordering removes.
    """

    return [
        event(ROOT, "0x00000000000000000000000000000000000000a1", 900_000.0, 100),
        event(ROOT, "0x00000000000000000000000000000000000000a2", 40_000.0, 101),
        event(ROOT, EXCHANGE, 200_000.0, 102),
        event(ROOT, "0x00000000000000000000000000000000000000a3", 5_000.0, 103),
        event(ROOT, "0x00000000000000000000000000000000000000a4", 2_000.0, 104),
        event(ROOT, "0x00000000000000000000000000000000000000a5", 1_000.0, 105),
    ]


def case_with_a_far_big_payout():
    """A large payout at the end of a trail, and a smaller one next door.

    On the composite score the far wallet loses: hop proximity is 0.35 for a
    direct recipient against 0.1 six hops out, enough to put a 500,000 payout
    above a 900,000 one. Value order puts the 900,000 first, which is the point.
    """

    hops = ["0x0000000000000000000000000000000000000b0" + str(i) for i in range(5)]
    events = [event(ROOT, hops[0], 1_000.0, 100)]
    previous = hops[0]
    for index, hop in enumerate(hops[1:], start=1):
        events.append(event(previous, hop, 1_000.0, 100 + index))
        previous = hop
    events.append(event(previous, "0x00000000000000000000000000000000000000c1", 900_000.0, 110))
    events.append(event(ROOT, "0x00000000000000000000000000000000000000c2", 500_000.0, 111))
    return events


def report(events=None):
    events = events or case()
    graph = GraphConstructionFactory().build(events, max_depth=6)
    return UseCaseReportBuilder().build(graph, events, [], profile="incident_response", root_target=ROOT)


def test_a_large_payout_further_out_still_leads_by_value() -> None:
    candidates = report(case_with_a_far_big_payout()).ranked_dispersal_candidates
    values = [candidate.total_value for candidate in candidates]
    assert values == sorted(values, reverse=True), "value order, not hop proximity"

    far = next(c for c in candidates if c.address.lower() == "0x00000000000000000000000000000000000000c1")
    near = next(c for c in candidates if c.address.lower() == "0x00000000000000000000000000000000000000c2")
    assert far.hops > near.hops, "the far payout really is further out"
    assert far.score < near.score, "and scores lower on the composite, which is why the order differs"
    assert candidates.index(far) < candidates.index(near), "900,000 at six hops still leads 500,000 next door"


def test_candidates_are_ordered_by_value() -> None:
    values = [candidate.total_value for candidate in report().ranked_dispersal_candidates]
    assert values == sorted(values, reverse=True)
    assert values[0] == 900_000.0, "the largest payout leads, whatever its hop count or role"


def test_an_exchange_payout_does_not_outrank_a_larger_one() -> None:
    """The exchange bonus used to lift a 200,000 USDT payout over a 900,000 one."""

    candidates = report().ranked_dispersal_candidates
    exchange = next(c for c in candidates if c.address.lower() == EXCHANGE.lower())
    largest = candidates[0]
    assert largest.total_value > exchange.total_value
    assert candidates.index(largest) < candidates.index(exchange)


def test_the_justification_says_what_moved_and_does_not_call_it_routing() -> None:
    """The number on the card is inflow plus outflow, so the row says both.

    "routed" covered both directions in one word and overstated what a wallet
    that kept most of what arrived actually passed on.
    """

    for candidate in report().ranked_dispersal_candidates:
        assert not candidate.justification.startswith("Rank "), candidate.justification
        assert "received," in candidate.justification, candidate.justification
        assert "sent on" in candidate.justification, candidate.justification
        assert "routed" not in candidate.justification, candidate.justification


def test_the_score_is_still_in_the_payload_for_anything_that_reads_it() -> None:
    for candidate in report().ranked_dispersal_candidates:
        assert 0.0 <= candidate.score <= 0.99


def test_the_recommended_action_does_not_call_the_value_list_a_ranking() -> None:
    """The action sent a reader to the largest transfer, not the highest risk.

    On the documented case the top value card and the top risk-ranked wallet are
    different addresses, and the page's own note says this list is not a ranking.
    The action now names the order it is in and points at the risk ranking above.
    """

    actions = report().recommended_actions
    value_actions = [line for line in actions if "dispersal candidate" in line]
    assert value_actions, "the value list still has an action pointing at it"
    line = value_actions[0]
    assert "value order" in line
    assert "risk ranking" in line
    assert "ranked dispersal candidate" not in line
    # One sentence that names the order and one that says where to start reading.
    assert line.count(".") >= 1


def test_the_first_highlight_says_where_each_list_starts() -> None:
    """The highlight sits above the value list and used to say it started at the hop.

    It read "the value list below starts from that hop", which claimed a
    correspondence between two lists that start in different places: the value
    list measures hops from the traced wallet, the risk ranking scores what the
    model scores. On the documented TRON case they share one address and the
    exit hop is not in the value list at all, so the sentence is built by its
    own function and checked as a string.
    """

    from types import SimpleNamespace

    from app.services.pipeline import exit_hop_highlight

    hop = SimpleNamespace(
        address="TQwTswa4rQ4noJQtEdxCrZAAxKHFvBw5Bi",
        block_number=88681929,
        amount=150.0,
        token_symbol="USDT",
    )
    line = exit_hop_highlight(hop)
    assert line.startswith(
        "Funds first left the traced wallet to TQwTswa4rQ4noJQtEdxCrZAAxKHFvBw5Bi at block 88681929 (150 USDT)."
    )
    assert "with hops counted from the traced wallet" in line
    assert "it is not the same list as the risk ranking" in line
    assert "the value list below starts from that hop" not in line
    assert "which of those wallets to read first" not in line


# -- a thin list may only be filled with wallets the case can place ---------
DEAD = [f"0x{index:040x}" for index in range(500, 506)]


def thin_case_with_dead_ends():
    """A thin case plus nodes that received and sent nothing in the window.

    This is the shape that produced dead rows on the TRON case: the pool of
    flagged wallets was short, so the top-up filled the list from every node in
    the graph, and each row claimed an amount was routed in N hops by a wallet
    that routed nothing.
    """

    events = case()
    graph = GraphConstructionFactory().build(events, max_depth=2)
    for address in DEAD:
        graph.add_node(address, label=address[:8], total_in=0.0, total_out=0.0)
    return graph, events


def test_a_wallet_that_moved_nothing_is_never_a_candidate() -> None:
    graph, events = thin_case_with_dead_ends()
    candidates = UseCaseReportBuilder()._rank_dispersal_candidates(
        graph, events, [], [], root_target=ROOT
    )
    listed = {candidate.address.lower() for candidate in candidates}
    assert not (listed & {address.lower() for address in DEAD})


def test_rows_added_to_fill_a_thin_list_are_marked_as_added() -> None:
    graph, events = thin_case_with_dead_ends()
    candidates = UseCaseReportBuilder()._rank_dispersal_candidates(
        graph, events, [], [], root_target=ROOT
    )
    assert candidates
    assert all(candidate.top_up for candidate in candidates)
    assert all("no rule flagged" in candidate.justification.lower() for candidate in candidates)


def test_a_holding_wallet_says_it_held_rather_than_routed() -> None:
    graph, events = thin_case_with_dead_ends()
    candidates = UseCaseReportBuilder()._rank_dispersal_candidates(
        graph, events, [], [], root_target=ROOT
    )
    holding = next(c for c in candidates if c.address.lower() == "0x00000000000000000000000000000000000000a1")
    assert "holding place rather than a hand-off" in holding.justification
    assert "routed" not in holding.justification


def test_a_list_with_enough_flagged_wallets_gets_no_top_up() -> None:
    from app.models.schemas import ProtocolRoleFinding

    graph, events = thin_case_with_dead_ends()
    flagged = [
        ProtocolRoleFinding(address=address, role="dispersal_hub", confidence=0.9, evidence={})
        for address in [
            "0x00000000000000000000000000000000000000a1",
            "0x00000000000000000000000000000000000000a2",
            "0x00000000000000000000000000000000000000ee",
            "0x00000000000000000000000000000000000000a3",
            "0x00000000000000000000000000000000000000a4",
        ]
    ]
    candidates = UseCaseReportBuilder()._rank_dispersal_candidates(
        graph, events, flagged, [], root_target=ROOT
    )
    assert candidates
    assert not any(candidate.top_up for candidate in candidates)


def test_the_action_line_counts_the_rows_added_to_fill_the_list() -> None:
    graph, events = thin_case_with_dead_ends()
    report = UseCaseReportBuilder().build(
        graph, events, [], profile="incident_response", root_target=ROOT
    )
    line = next(a for a in report.recommended_actions if "dispersal candidate" in a)
    assert "added because too few wallets were flagged" in line


def test_the_action_line_does_not_claim_a_direction_for_the_added_rows() -> None:
    """The rows say whether each added wallet passed value on or held it.

    A sentence above the list that picked one answer contradicted the rows
    underneath whenever the case was the other shape, so it reports both.
    """

    graph, events = thin_case_with_dead_ends()
    report = UseCaseReportBuilder().build(
        graph, events, [], profile="incident_response", root_target=ROOT
    )
    line = next(a for a in report.recommended_actions if "dispersal candidate" in a)
    assert "whether the wallet passed the value on or is holding it" in line
    assert "passed through" not in line
    # The case's own rows are holding places, so a sentence claiming they
    # passed the value on would be false right above them.
    assert all("holding place" in c.justification for c in report.ranked_dispersal_candidates)
