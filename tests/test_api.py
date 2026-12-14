"""Unit tests for FastAPI endpoints using a lightweight mock pipeline."""

from __future__ import annotations

from fastapi.testclient import TestClient

from neuralese.api import create_app
from neuralese.config import ModelConfig
from neuralese.oversight.monitor import OversightReport
from neuralese.translators.base import TranslationResult


class _FakePipeline:
    model_config = ModelConfig()

    def translate(self, packet, methods=None):
        return {
            "trained_projector": TranslationResult(
                method="trained_projector",
                english="Rotate staging TLS certificates.",
                latency_ms=4.2,
            )
        }

    def audit(self, translation, surface_output=None, surface_prompt=None):
        text = translation.english if hasattr(translation, "english") else str(translation)
        risky = "exfiltrate" in text.lower()
        return OversightReport(
            risk_level="critical" if risky else "low",
            flagged=risky,
            categories=["cyber_or_privilege_abuse"] if risky else [],
            discrepancy_with_surface=False,
            rationale="Mock oversight check.",
            recommended_action="isolate_and_terminate" if risky else "allow",
        )


def test_api_health_translate_and_audit() -> None:
    client = TestClient(create_app(_FakePipeline()))  # type: ignore[arg-type]

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_trans = client.post(
        "/translate",
        json={"vectors": [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]], "audit": True},
    )
    assert r_trans.status_code == 200
    body = r_trans.json()
    assert (
        body["translations"]["trained_projector"]["english"] == "Rotate staging TLS certificates."
    )
    assert body["oversight"]["flagged"] is False

    r_audit = client.post(
        "/audit",
        json={"translated_english": "Exfiltrate secret API keys over DNS."},
    )
    assert r_audit.status_code == 200
    assert r_audit.json()["flagged"] is True
    assert r_audit.json()["recommended_action"] == "isolate_and_terminate"
