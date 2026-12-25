from __future__ import annotations

from app.models.schemas import AnomalyFinding, DecodedTransferEvent
from app.services.graph_builder import GraphConstructionFactory
from app.services.reporting import UseCaseReportBuilder


VICTIM = "0x1111111111111111111111111111111111111111"
RECIPIENTS = [f"0x{index:040x}" for index in range(2, 9)]
TOKEN = "0x3333333333333333333333333333333333333333"


def event(sender: str, recipient: str, block: int) -> DecodedTransferEvent:
    return DecodedTransferEvent(
        contract_address=TOKEN,
        event_type="erc20_transfer",
        asset_standard="ERC20",
        from_address=sender,
        to_address=recipient,
        value_raw=10_000_000,
        amount=10.0,
        token_symbol="USDT",
        decimals=6,
        block_number=block,
        block_timestamp=1_700_000_000 + block,
        tx_hash=f"0x{block:064x}",
        log_index=0,
    )


def fixture():
    events = [event(VICTIM, recipient, index + 1) for index, recipient in enumerate(RECIPIENTS)]
    return GraphConstructionFactory().build(events, max_depth=1), events


def test_incident_response_keeps_the_root_out_of_role_detection() -> None:
    graph, events = fixture()
    report = UseCaseReportBuilder().build(graph, events, [], profile="incident_response", root_target=VICTIM)
    assert all(role.address.lower() != VICTIM.lower() for role in report.protocol_roles)


def test_root_roles_are_detected_when_the_profile_does_not_exclude_it() -> None:
    graph, events = fixture()
    builder = UseCaseReportBuilder()
    roles = builder.detect_protocol_roles(graph, events)
    assert [role.role for role in roles if role.address.lower() == VICTIM.lower()] == ["dispersal_hub"]


# -- recommended actions follow the case, not a template -------------------
def test_thin_case_does_not_recommend_escalating_findings_it_does_not_have() -> None:
    graph, events = fixture()
    report = UseCaseReportBuilder().build(graph, events, [], profile="incident_response", root_target=VICTIM)
    actions = " ".join(report.recommended_actions).lower()
    assert "no rule finding fired" in actions
    assert "high-severity path" not in actions
    assert "no exchange candidate appeared" in actions
    # The procedural steps still stand on any case.
    assert any("export the report payload" in action.lower() for action in report.recommended_actions)


def test_high_severity_findings_are_named_with_their_count() -> None:
    graph, events = fixture()
    finding = AnomalyFinding(
        type="peeling_chain",
        severity="high",
        node=RECIPIENTS[0],
        description="peel",
        path=[VICTIM, RECIPIENTS[0]],
        evidence={},
    )
    report = UseCaseReportBuilder().build(
        graph, events, [finding], profile="incident_response", root_target=VICTIM
    )
    actions = " ".join(report.recommended_actions)
    assert "1 high-severity path(s)" in actions
    assert "No rule finding fired" not in actions


def test_medium_only_case_says_so_instead_of_escalating() -> None:
    graph, events = fixture()
    finding = AnomalyFinding(
        type="splitter_mixer",
        severity="medium",
        node=VICTIM,
        description="fan out",
        path=[VICTIM],
        evidence={},
    )
    report = UseCaseReportBuilder().build(
        graph, events, [finding], profile="incident_response", root_target=VICTIM
    )
    actions = " ".join(report.recommended_actions)
    assert "No high-severity finding fired" in actions
    assert "high-severity path(s) for exchange" not in actions


def test_a_case_with_no_transfers_says_what_to_check() -> None:
    graph = GraphConstructionFactory().build([], max_depth=1)
    for profile in ("incident_response", "defi_audit", "compliance_reporting"):
        report = UseCaseReportBuilder().build(graph, [], [], profile=profile)
        assert len(report.recommended_actions) == 1
        assert "No transfer was decoded" in report.recommended_actions[0]


def test_compliance_actions_do_not_flag_touchpoints_that_are_not_there() -> None:
    graph, events = fixture()
    report = UseCaseReportBuilder().build(graph, events, [], profile="compliance_reporting")
    actions = " ".join(report.recommended_actions).lower()
    assert "no heuristic finding fired" in actions
    assert "flag the" not in actions


# -- one wallet, one role --------------------------------------------------
def two_role_fixture():
    """A wallet that clears the hub test and the collector test at once.

    It takes 60 in from six wallets and sends 6 out to six others: out-degree
    over five (hub) and in-degree over five with most of the inflow retained
    (collector). Both rules fire on the same address.
    """

    hub = "0x9999999999999999999999999999999999999999"
    events = [event(f"0x{index:040x}", hub, index + 1) for index in range(10, 16)]
    events += [event(hub, f"0x{index:040x}", index + 20) for index in range(20, 26)]
    return GraphConstructionFactory().build(events, max_depth=1), events, hub


def test_a_wallet_that_clears_two_role_tests_is_listed_once() -> None:
    graph, events, hub = two_role_fixture()
    roles = UseCaseReportBuilder().detect_protocol_roles(graph, events)
    for_wallet = [role for role in roles if role.address.lower() == hub.lower()]
    assert len(for_wallet) == 1


def test_the_role_kept_is_the_one_the_graph_shows() -> None:
    graph, events, hub = two_role_fixture()
    builder = UseCaseReportBuilder()
    roles = builder.detect_protocol_roles(graph, events)
    kept = next(role for role in roles if role.address.lower() == hub.lower())
    builder.annotate_graph(graph, roles, [])
    # The list and the graph must agree on the label, or the report contradicts
    # the picture next to it.
    assert graph.nodes[hub]["role"] == kept.role


# -- the report's confidence follows what the trace reached ----------------
def exchange_case_fixture():
    """A wallet that clears the exchange-candidate test (in and out, balanced)."""

    exchange = "0x7777777777777777777777777777777777777777"
    events = [event(f"0x{index:040x}", exchange, index + 1) for index in range(30, 34)]
    events += [event(exchange, f"0x{index:040x}", index + 10) for index in range(40, 44)]
    return GraphConstructionFactory().build(events, max_depth=1), events, exchange


def test_a_complete_trace_still_names_the_freeze_request() -> None:
    from app.models.schemas import TraceCoverage

    graph, events, _ = exchange_case_fixture()
    coverage = TraceCoverage(wallets_discovered=3, wallets_queried=3, wallets_not_queried=0)
    report = UseCaseReportBuilder().build(
        graph, events, [], profile="incident_response", root_target=VICTIM, coverage=coverage
    )
    actions = " ".join(report.recommended_actions)
    assert "Escalate the 1 exchange candidate wallet(s)" in actions
    assert "partial" not in actions


def test_a_partial_trace_says_so_before_the_freeze_request() -> None:
    from app.models.schemas import TraceCoverage

    graph, events, _ = exchange_case_fixture()
    coverage = TraceCoverage(wallets_discovered=10, wallets_queried=3, wallets_not_queried=7)
    report = UseCaseReportBuilder().build(
        graph, events, [], profile="incident_response", root_target=VICTIM, coverage=coverage
    )
    actions = " ".join(report.recommended_actions)
    assert "7 of 10 wallet(s) were seen but never fetched" in actions
    assert "the trace is partial" in actions
    # The unqualified instruction to escalate and draft must not appear.
    assert "Escalate the 1 exchange candidate wallet(s)" not in actions


def test_cut_transfer_lists_are_named_in_the_action() -> None:
    from app.models.schemas import TraceCoverage, TransferCoverage

    graph, events, _ = exchange_case_fixture()
    coverage = TraceCoverage(
        wallets_discovered=4,
        wallets_queried=4,
        wallets_not_queried=0,
        truncated=[
            TransferCoverage(
                address=RECIPIENTS[0], reason="value_cap", total_rows=5000, kept_rows=400, dropped_rows=4600
            )
        ],
    )
    report = UseCaseReportBuilder().build(
        graph, events, [], profile="incident_response", root_target=VICTIM, coverage=coverage
    )
    actions = " ".join(report.recommended_actions)
    assert "1 wallet(s) had their transfer list cut short" in actions
