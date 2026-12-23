"""The claims that ship belong to the model, and live in one place.

Tonight produced four versions of the same failure: a number that came from the
drawing rather than the data, a model card holding two contradictory claims, a
setting that silently decided behaviour, and a trainer that would overwrite the
shipped caveat with a shorter one on the next retrain. Each was a second place
where the truth lived. These tests hold the caveat and the provisional flag to
one place each.
"""

import json
from pathlib import Path

from app.services.ml.caveat import PROVISIONAL, SHIPPED_CAVEAT

ARTIFACT = Path(__file__).resolve().parents[1] / "app" / "data" / "ml" / "risk_model.json"
TRAINER = Path(__file__).resolve().parents[1] / "scripts" / "ml" / "train.py"


def kept_copy(artifact: dict) -> Path:
    return ARTIFACT.parent / "models" / f"risk_model-{artifact['version']}.json"


def test_shipped_artifact_carries_the_caveat_constant() -> None:
    artifact = json.loads(ARTIFACT.read_text())
    assert artifact["caveat"] == SHIPPED_CAVEAT


def test_kept_copy_of_the_shipped_version_carries_the_caveat_constant() -> None:
    """The kept copy of the shipped version must not tell a different story."""

    artifact = json.loads(ARTIFACT.read_text())
    versioned = kept_copy(artifact)
    assert versioned.exists(), f"no kept copy of the shipped version {artifact['version']}"
    assert json.loads(versioned.read_text())["caveat"] == SHIPPED_CAVEAT


def test_shipped_artifact_carries_the_provisional_flag() -> None:
    artifact = json.loads(ARTIFACT.read_text())
    assert artifact["provisional"] is PROVISIONAL


def test_kept_copy_carries_the_provisional_flag() -> None:
    artifact = json.loads(ARTIFACT.read_text())
    assert json.loads(kept_copy(artifact).read_text())["provisional"] is PROVISIONAL


def test_trainer_writes_the_constants_rather_than_its_own_text() -> None:
    """A source check, because the trainer needs labelled rows to run at all."""

    source = TRAINER.read_text()
    assert "from app.services.ml.caveat import PROVISIONAL, SHIPPED_CAVEAT" in source
    assert '"caveat": SHIPPED_CAVEAT' in source
    assert '"provisional": PROVISIONAL' in source
