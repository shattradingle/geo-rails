"""Tests for Bayesian likelihood-ratio ledger, lineage decay and rival-control gating."""

from __future__ import annotations

import pytest

from geo_rails.evidence_bayes import BayesianLedger


def test_status_caps_and_open_world_unlisted_prevent_false_certainty():
    ledger = BayesianLedger(unlisted_prior=0.25)
    ledger.add_candidate("c1")
    # Even if an agent tries to assign LR=500 to an 'inferred' clue, it is capped at 3.0!
    item = ledger.add_evidence("c1", lr=500.0, status="inferred", lineage="image")
    assert item.effective_lr() == 3.0

    # Adding 5 correlated clues in the SAME lineage decays exponentially (no inflation).
    for _ in range(4):
        ledger.add_evidence("c1", lr=3.0, status="inferred", lineage="image")
    verdict = ledger.confidence_verdict("c1")
    assert verdict["confidence"] == "LOW"
    assert "single_lineage_only" in verdict["blockers"]
    assert "no_decisive_clue" in verdict["blockers"]
    assert verdict["unlisted_posterior"] > 0.02


def test_verified_reference_requires_three_features_and_artifact():
    ledger = BayesianLedger()
    ledger.add_candidate("c1")
    weak = ledger.add_evidence(
        "c1", lr=80.0, status="verified_reference", lineage="reference",
        artifact_path="cmp.png", features=("red door",),
    )
    assert weak.effective_lr() == 6.0  # downgraded to observation cap!

    strong = ledger.add_evidence(
        "c1", lr=80.0, status="verified_reference", lineage="reference",
        artifact_path="cmp.png",
        features=("arched window pair", "brick chimney", "iron balcony"),
    )
    assert strong.effective_lr() == 80.0


def test_high_confidence_requires_independent_lineages_and_rival_control():
    ledger = BayesianLedger(unlisted_prior=0.20)
    ledger.add_candidate("c1")
    ledger.add_candidate("c2")
    ledger.add_evidence(
        "c1", lr=60.0, status="verified_reference", lineage="reference",
        artifact_path="cmp.png", features=("roofline", "sign bracket", "cobblestone pattern"),
    )
    ledger.add_evidence("c1", lr=5.0, status="observation", lineage="image")
    # Before rival test, only 1 decisive lineage -> rival_control_missing blocks HIGH!
    pre = ledger.confidence_verdict("c1")
    assert pre["confidence"] == "MEDIUM"
    assert "rival_control_missing" in pre["blockers"]

    ledger.record_rival_test("c1", "c2")
    post = ledger.confidence_verdict("c1")
    assert post["confidence"] == "HIGH"
    assert post["posterior"] >= 0.85
    assert post["blockers"] == []

    # Active contradiction immediately blocks HIGH and drops confidence.
    ledger.add_evidence(
        "c1", lr=0.05, status="computed", lineage="physics",
        note="shadow angle incompatible", is_contradiction=True,
    )
    contradicted = ledger.confidence_verdict("c1")
    assert contradicted["confidence"] != "HIGH"
    assert "active_contradiction" in contradicted["blockers"]


def test_validation_guards():
    with pytest.raises(ValueError):
        BayesianLedger(unlisted_prior=0.0)
    ledger = BayesianLedger()
    ledger.add_candidate("c1")
    with pytest.raises(ValueError):
        ledger.add_evidence("c1", lr=-1.0, status="inferred", lineage="image")
    with pytest.raises(ValueError):
        ledger.add_evidence("c1", lr=2.0, status="bogus", lineage="image")
