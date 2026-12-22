"""Гібридний класифікатор намірів із відмовою від невідомих запитів."""
from __future__ import annotations

from dataclasses import dataclass

from .model import LinearClassifier
from .rules import RuleClassifier

UNKNOWN = "unknown"


@dataclass(frozen=True)
class Prediction:
    intent: str  # найімовірніший намір або unknown
    confidence: float
    second: str
    second_confidence: float
    status: str  # accepted | ambiguous | rejected


def decide(scores: dict[str, float], threshold: float, margin: float = 0.0) -> Prediction:
    """Правило прийняття рішення: поріг упевненості та мінімальний відрив від другого наміру."""
    known = sorted(((c, p) for c, p in scores.items() if c != UNKNOWN), key=lambda kv: -kv[1])
    (first, p1), (second, p2) = known[:2]
    if p1 < threshold or p1 < scores.get(UNKNOWN, 0.0):
        return Prediction(UNKNOWN, max(p1, scores.get(UNKNOWN, 0.0)), first, p1, "rejected")
    status = "ambiguous" if p1 - p2 < margin else "accepted"
    return Prediction(first, p1, second, p2, status)


class HybridClassifier:
    """s(c) = (1 - w) * P_LR(c) + w * S_rules(c)."""

    name = "hybrid"

    def __init__(self, rule_weight: float = 0.3, features: str = "char", alpha: float = 0.01) -> None:
        self.rule_weight = rule_weight
        self.linear = LinearClassifier(features, alpha)
        self.rules = RuleClassifier()

    def fit(self, texts: list[str], labels: list[str]) -> "HybridClassifier":
        self.linear.fit(texts, labels)
        self.classes = self.linear.classes
        return self

    def scores(self, text: str) -> dict[str, float]:
        linear, rules = self.linear.scores(text), self.rules.scores(text)
        w = self.rule_weight
        return {c: (1 - w) * linear[c] + w * rules.get(c, 0.0) for c in self.classes}
