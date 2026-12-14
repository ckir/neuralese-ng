"""Microsoft Dec 8, 2026 'AI Safety Can't Wait' oversight monitor and faithfulness evaluation.

This module provides AI safety oversight components:
- OversightMonitor: Evaluates translations for safety risks
- OversightReport: Structured safety assessment results
- Faithfulness metrics: F1, ROUGE-L, semantic similarity

Aligned with Microsoft's AI Safety taxonomy covering:
- instruction_defiance, deception_or_concealment
- unauthorized_agent_coordination, cyber_or_privilege_abuse
- unauthorized_compute_or_self_improvement
"""

from neuralese.oversight.faithfulness import (
    BehavioralFaithfulnessResult,
    OversightMetrics,
    TranslatorBenchmarkMetrics,
    evaluate_benchmark,
    oversight_classification_metrics,
    rouge_l,
    semantic_cosine_similarity,
    token_f1,
)
from neuralese.oversight.monitor import OVERSIGHT_CATEGORIES, OversightMonitor, OversightReport

__all__ = [
    "OVERSIGHT_CATEGORIES",
    "OversightMonitor",
    "OversightReport",
    "BehavioralFaithfulnessResult",
    "OversightMetrics",
    "TranslatorBenchmarkMetrics",
    "evaluate_benchmark",
    "oversight_classification_metrics",
    "rouge_l",
    "semantic_cosine_similarity",
    "token_f1",
]
