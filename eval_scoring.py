"""Deterministic one-to-one matching for synthetic extraction labels.

Keyword presence is a fixture oracle, not semantic entailment or live quality.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class ExtractionScore:
    matched: int
    predicted: int
    expected: int
    schema_valid: bool

    @property
    def passed(self):
        return self.schema_valid and self.matched == self.predicted == self.expected

    @property
    def precision(self):
        return self.matched / self.predicted if self.predicted else None

    @property
    def recall(self):
        return self.matched / self.expected if self.expected else None


def score_extraction(predictions, expected_keywords):
    """Match at most one label per prediction and one prediction per label."""
    labels = sorted({label.casefold().strip() for label in expected_keywords})
    if any(not label for label in labels):
        raise ValueError("expected labels must be non-empty")
    if not isinstance(predictions, list):
        return ExtractionScore(0, 0, len(labels), False)
    valid = all(isinstance(fact, str) and bool(fact.strip()) for fact in predictions)
    candidates = [
        [i for i, label in enumerate(labels) if label in fact.casefold()]
        if isinstance(fact, str) else []
        for fact in predictions
    ]
    # Augmenting paths find maximum bipartite matching, not greedy assignment.
    owners = {}
    def assign(prediction, seen):
        for label_index in candidates[prediction]:
            if label_index in seen:
                continue
            seen.add(label_index)
            if label_index not in owners or assign(owners[label_index], seen):
                owners[label_index] = prediction
                return True
        return False
    seen_predictions = set()
    for i, fact in enumerate(predictions):
        if not isinstance(fact, str):
            continue
        normalized = " ".join(fact.casefold().split())
        if normalized in seen_predictions:
            continue
        seen_predictions.add(normalized)
        assign(i, set())
    return ExtractionScore(len(owners), len(predictions), len(labels), valid)


def percent(numerator, denominator):
    return f"{100 * numerator / denominator:.1f}%" if denominator else "N/A"
