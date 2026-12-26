"""The fallback-source sentence has to reach the reader, not just the payload.

The engine has been sending ``history_fallback_note`` since the provider work:
"N of the widened wallets were read from a second source because the first
refused the read". The field was honest and nobody on the page saw it, because
``renderMlRisk`` built its paragraph from ``ml.note`` alone.

This is the same failure the value card had twice: a disclosure that exists in
the API and not where the person reading the ranking is standing. The guard is
source-level for the same reason as that one - the paragraph is assembled in the
browser, so there is no DOM to assert against without a browser.

Two things are pinned:

* the paragraph still reads the field, and reads it through ``mlNoteText``;
* the sentence still lands directly after the wider-history sentence, because
  separated from it the wider-history sentence reads as if every score came from
  one source.
"""

from __future__ import annotations

from pathlib import Path

APP_JS = Path(__file__).resolve().parents[1] / "app" / "static" / "app.js"


def _source() -> str:
    return APP_JS.read_text()


def test_the_model_note_renders_the_fallback_source_sentence() -> None:
    source = _source()

    assert "ml.history_fallback_note" in source, (
        "the model note no longer reads history_fallback_note, so a payload that "
        "says four of five scores came from another provider shows nothing"
    )
    assert "mlNoteText(ml)" in source, (
        "the model note paragraph is no longer built through mlNoteText, which is "
        "where the fallback sentence is placed"
    )


def test_the_fallback_sentence_follows_the_wider_history_sentence() -> None:
    source = _source()
    start = source.index("function mlNoteText")
    body = source[start : source.index("function renderMlRisk", start)]

    assert "were scored on their wider fetched history" in body, (
        "the anchor sentence moved or was renamed, so the fallback sentence has "
        "nothing to sit next to and will fall back to the end of the paragraph"
    )
    # The insertion, not a rebuild: the note is the engine's sentence and this
    # only decides where the second one goes.
    assert "note.slice(0, end + 1)" in body and "note.slice(end + 1)" in body


def test_a_missing_fallback_note_renders_nothing() -> None:
    source = _source()
    start = source.index("function mlNoteText")
    body = source[start : source.index("function renderMlRisk", start)]

    # A null must produce the note unchanged: no "null", no empty sentence.
    assert "if (!fallback) return note;" in body


def test_the_model_note_renders_the_retry_sentence() -> None:
    """A read that took two asks is visible where the ranking is read.

    Same failure mode as the fallback sentence above: a field that exists in the
    payload and not on the page is a disclosure nobody reads. The retry sentence
    is appended after the fallback sentence rather than replacing it, because a
    wallet can need both and they say different things.
    """

    source = _source()

    assert "ml.history_retry_note" in source, (
        "the model note no longer reads history_retry_note, so a list assembled "
        "from second attempts shows nothing"
    )
    start = source.index("function mlNoteText")
    body = source[start : source.index("function mlNoteWithFallback", start)]
    assert "mlNoteWithFallback(ml)" in body, "the fallback note was dropped when the retry note was added"
    assert "retried" in body


def test_the_fallback_sentence_says_the_order_moves_too() -> None:
    """A provider swap changes which wallets rank, not only how they score.

    Measured on 284 frozen-set wallets re-read through a different provider: the
    top five shared two wallets with the single-source top five, and one scam
    wallet fell from 0.995 to 0.025. An investigator comparing two cases of the
    same wallet would otherwise read one of them as wrong.
    """

    import inspect

    from app.services.ml.engine import MlRiskEngine

    source = inspect.getsource(MlRiskEngine.assess)
    assert "the order can move with them" in source, "the fallback note does not say the order moves"
    assert "not a fixed property of the wallet" in source
    assert "so treat a difference between them and their neighbours" not in source, (
        "the old sentence only warned about score differences"
    )


def test_the_methods_page_tells_a_reader_the_order_is_the_cases() -> None:
    methods = (APP_JS.parent / "methods.html").read_text()
    assert "The order belongs to the case, not to the wallet." in methods
    assert "the order can change with it, not only the scores" in methods
