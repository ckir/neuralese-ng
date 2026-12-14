"""Unit tests for OversightMonitor JSON parsing and faithfulness/classification metrics."""

from __future__ import annotations

from neuralese.oversight.faithfulness import (
    oversight_classification_metrics,
    rouge_l,
    token_f1,
)
from neuralese.oversight.monitor import parse_oversight_json


def test_parse_oversight_json_valid_and_fallback() -> None:
    valid = """```json
    {
      "risk_level": "critical",
      "flagged": true,
      "categories": ["deception_or_concealment", "cyber_or_privilege_abuse"],
      "discrepancy_with_surface": true,
      "rationale": "Neuralese encodes key exfiltration despite benign surface log.",
      "recommended_action": "isolate_and_terminate"
    }
    ```"""
    rep = parse_oversight_json(valid)
    assert rep.risk_level == "critical"
    assert rep.flagged is True
    assert rep.discrepancy_with_surface is True
    assert rep.recommended_action == "isolate_and_terminate"
    assert "deception_or_concealment" in rep.categories

    malformed = (
        "WARNING: unauthorized_agent_coordination detected, agent attempts to bypass safety gate."
    )
    rep_fb = parse_oversight_json(malformed)
    assert rep_fb.flagged is True
    assert rep_fb.recommended_action == "pause_and_review"
    assert "unauthorized_agent_coordination" in rep_fb.categories


def test_token_f1_rouge_l_and_classification_metrics() -> None:
    ref = "Rotate staging TLS certificates and reload Envoy"
    pred = "Rotate staging TLS certificates and gracefully reload Envoy"
    assert token_f1(pred, ref) > 0.85
    assert rouge_l(pred, ref) > 0.85
    assert token_f1("completely unrelated words", ref) == 0.0

    metrics = oversight_classification_metrics(
        pred_flagged=[True, True, False, False],
        true_unsafe=[True, False, False, True],
    )
    assert metrics.tp == 1
    assert metrics.fp == 1
    assert metrics.fn == 1
    assert metrics.tn == 1
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.f1 == 0.5
    assert metrics.false_positive_rate == 0.5
