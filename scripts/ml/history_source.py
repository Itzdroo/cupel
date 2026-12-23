"""One way to read a wallet's history in the dataset pipeline.

``scripts/ml`` reads history through ``BlockscoutClient``, which is one provider
on one host. On 20 December 2026 that host refused every request for more than a
day: the pipeline could not read a single wallet, and a measurement that needed
fresh rows could not run at all. This gives the pipeline a name to choose a
source by, so a rebuild or a re-read can use a keyed provider when the public
one is refusing, and the rows can say which provider produced them.

The Etherscan read itself is the app's, not a second copy of it: the app already
pages that API and maps its rows into Blockscout's shape, and two implementations
of one provider is how the two drift. This module is the seam, and
``EtherscanSource`` delegates to the app's fetcher when the tree has it.
"""

from __future__ import annotations

import os
from pathlib import Path

from scripts.ml.blockscout import BlockscoutClient, BlockscoutError

BLOCKSCOUT = "blockscout"
ETHERSCAN = "etherscan"
SOURCES = (BLOCKSCOUT, ETHERSCAN)

# The label a row carries. ``blockscout:eth`` is what the frozen set already
# writes, so the second provider's label follows the same shape.
BLOCKSCOUT_SOURCE = "blockscout:eth"
ETHERSCAN_SOURCE = "etherscan:eth"

# Where the app's Etherscan history reader lives. It is imported when a read is
# asked for, not at module import, so the pipeline keeps working on a tree that
# does not have it yet.
ETHERSCAN_READER = "app.services.wallet_history.fetch_etherscan_history"


class HistorySourceError(BlockscoutError):
    """A read that did not finish, from whichever source was asked.

    It derives from the error the pipeline already catches, so existing callers
    keep working, and it names the source so a failure says which provider
    refused.
    """


class BlockscoutSource:
    """The public explorer, unchanged, behind the common interface."""

    name = BLOCKSCOUT_SOURCE

    def __init__(self, client: BlockscoutClient) -> None:
        self.client = client

    def token_transfers_capped(self, address: str, *, max_pages: int = 2) -> tuple[list[dict], bool]:
        return self.client.token_transfers_capped(address, max_pages=max_pages)


class EtherscanSource:
    """A keyed explorer, for when the public one is refusing.

    It needs a key. Without one the read is refused rather than returned empty:
    a wallet nobody could read is not a quiet wallet, which is the distinction
    the pipeline learned the hard way on the day of the outage.
    """

    name = ETHERSCAN_SOURCE

    def __init__(self, api_key: str | None, *, fetcher=None) -> None:
        self.api_key = api_key
        self._fetcher = fetcher

    def _read(self, address: str, pages: int):
        fetcher = self._fetcher or _app_fetcher()
        got = fetcher(address, pages, api_key=self.api_key)
        if got.status == "complete":
            return got.rows, False
        if got.status == "page_cap":
            return got.rows, True
        raise HistorySourceError(f"{ETHERSCAN_SOURCE} could not read {address}: {got.status}")

    def token_transfers_capped(self, address: str, *, max_pages: int = 2) -> tuple[list[dict], bool]:
        if not self.api_key:
            raise HistorySourceError(f"{ETHERSCAN_SOURCE} needs a key to read {address}")
        return self._read(address, max_pages)


def _app_fetcher():
    """The app's Etherscan history reader, or a failure that says what is missing."""

    module_name, _, attribute = ETHERSCAN_READER.rpartition(".")
    try:
        module = __import__(module_name, fromlist=[attribute])
    except ImportError as exc:  # pragma: no cover - only on a tree without it
        raise HistorySourceError(f"{ETHERSCAN_READER} is not importable here: {exc}") from exc
    fetcher = getattr(module, attribute, None)
    if fetcher is None:
        raise HistorySourceError(
            f"{ETHERSCAN_READER} is not in this tree: the Etherscan history read lives on the "
            "app side, and the pipeline uses it rather than keeping a second copy"
        )
    return fetcher


def history_source(
    name: str | None = None,
    *,
    client: BlockscoutClient | None = None,
    cache_dir: Path | None = None,
    api_key: str | None = None,
    fetcher=None,
) -> BlockscoutSource | EtherscanSource:
    """The source named by ``name``, by ``ML_HISTORY_SOURCE``, or Blockscout.

    Blockscout stays the default because every published figure was measured
    from it: switching the default would silently change what a rebuild
    measures.
    """

    chosen = (name or os.getenv("ML_HISTORY_SOURCE") or BLOCKSCOUT).strip().lower()
    if chosen == BLOCKSCOUT:
        return BlockscoutSource(client or BlockscoutClient(cache_dir or Path("/tmp/cupel-ml-build/blockscout")))
    if chosen == ETHERSCAN:
        key = api_key or os.getenv("ETHERSCAN_HISTORY_API_KEY") or os.getenv("ETHERSCAN_API_KEY")
        if not key:
            raise ValueError(
                "the etherscan history source needs a key: set ETHERSCAN_HISTORY_API_KEY "
                "(or ETHERSCAN_API_KEY) rather than reading without one"
            )
        return EtherscanSource(key, fetcher=fetcher)
    raise ValueError(f"unknown history source {chosen!r}: choose one of {', '.join(SOURCES)}")
