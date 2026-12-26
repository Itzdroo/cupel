"""Nothing in the report points a reader at a ranking that was not produced.

The model ranks Ethereum only. On TRON it produces no ranking and a note saying
why, but three sentences still told the reader to go and read a risk ranking:
the exit-hop highlight, the recommended action beside the value list, and the
case file's score table with its footer. This is the third fault of that class
found in a day, so the check here is the class, not the three strings.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from app.models.schemas import DecodedTransferEvent
from app.services.graph_builder import GraphConstructionFactory
from app.services.ml import ranking_supported
from app.services.pipeline import exit_hop_highlight
from app.services.reporting import UseCaseReportBuilder

TOKEN = "0xdAC17F958D2ee523a2206206994597C13D831ec7"
ROOT = "0x1111111111111111111111111111111111111111"
APP_JS = Path(__file__).resolve().parents[1] / "app" / "static" / "app.js"
INDEX_HTML = Path(__file__).resolve().parents[1] / "app" / "static" / "index.html"

HOP = SimpleNamespace(
    address="TQwTswa4rQ4noJQtEdxCrZAAxKHFvBw5Bi",
    block_number=88681929,
    amount=150.0,
    token_symbol="USDT",
)


def event(sender: str, recipient: str, amount: float, block: int) -> DecodedTransferEvent:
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
        tx_hash=f"0x{block:064x}",
        log_index=0,
    )


def case() -> list[DecodedTransferEvent]:
    return [
        event(ROOT, "0x00000000000000000000000000000000000000a1", 900_000.0, 100),
        event(ROOT, "0x00000000000000000000000000000000000000a2", 40_000.0, 101),
        event(ROOT, "0x00000000000000000000000000000000000000a3", 5_000.0, 102),
    ]


def report(*, ranking_available: bool):
    events = case()
    graph = GraphConstructionFactory().build(events, max_depth=6)
    return UseCaseReportBuilder().build(
        graph,
        events,
        [],
        profile="incident_response",
        root_target=ROOT,
        ranking_available=ranking_available,
    )


def test_the_chain_that_ranks_is_declared_once() -> None:
    assert ranking_supported("ethereum") is True
    assert ranking_supported("tron") is False


def test_ethereum_keeps_the_pointer_to_the_risk_ranking() -> None:
    line = exit_hop_highlight(HOP)
    assert "so it is not the same list as the risk ranking" in line
    assert "ranks nothing" not in line


def test_a_chain_with_no_ranking_is_pointed_at_what_it_has() -> None:
    line = exit_hop_highlight(HOP, ranking_available=False)
    assert "risk ranking" not in line
    assert "On this chain the report ranks nothing, so read the rule findings and the exit hop." in line
    assert "with hops counted from the traced wallet." in line, "the value-order sentence stays"


def test_the_recommended_action_follows_the_ranking() -> None:
    ranking_action = next(line for line in report(ranking_available=True).recommended_actions if "dispersal candidate" in line)
    assert "risk ranking" in ranking_action

    plain_action = next(line for line in report(ranking_available=False).recommended_actions if "dispersal candidate" in line)
    assert "risk ranking" not in plain_action
    assert "On this chain the report ranks nothing, so read the rule findings and the exit hop." in plain_action
    assert "value order" in plain_action, "the list still says what order it is in"


def test_no_report_text_on_a_chain_without_a_ranking_points_at_one() -> None:
    """The class, not the two strings: no action and no highlight sends a reader
    to a ranking when none was produced."""

    built = report(ranking_available=False)
    for line in list(built.recommended_actions) + list(built.highlights):
        assert "risk ranking" not in line, line


def test_the_case_file_does_not_print_a_score_table_with_no_scores() -> None:
    source = APP_JS.read_text()
    assert "const rankingAvailable = !!(ml && ml.ranking && ml.ranking.length);" in source
    assert "No ranked wallets for this case." not in source, "the empty score table is gone"
    assert "No wallet is scored on this chain, so this case file carries no ranking." in source


def test_the_reading_guide_hides_the_ranking_lines_when_there_is_none() -> None:
    app = APP_JS.read_text()
    assert 'document.querySelector("#guide-ranking")' in app
    assert 'document.querySelector("#guide-scores")' in app
    index = INDEX_HTML.read_text()
    assert 'id="guide-ranking"' in index
    assert 'id="guide-scores"' in index


def test_the_panel_does_not_open_with_a_ranking_label_when_there_is_none() -> None:
    """"Ranking signal, not a probability" describes a list of scores. On TRON
    the panel shows the note that says there is no ranking, and nothing above it
    should describe one."""

    app = APP_JS.read_text()
    assert 'note.textContent = ranked\n    ? `Ranking signal, not a probability. ${mlNoteText(ml)}`\n    : mlNoteText(ml);' in app
    assert 'note.textContent = `Ranking signal, not a probability. ${mlNoteText(ml)}`;' not in app


def test_the_candidate_list_is_not_called_ranked() -> None:
    """The list is value order. Its tooltip called it a ranked list on every chain."""

    app = APP_JS.read_text()
    assert 'metric.title = "Click to toggle the candidate list";' in app
    assert "toggle ranked candidate list" not in app
