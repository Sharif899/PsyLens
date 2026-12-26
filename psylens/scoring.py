"""Deterministic scoring and calibration metrics.

Scoring never calls a model. The same case and answer always produce the
same outcome, which is what makes the results file reproducible.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass

from .schema import Answer, Case, ExpectedField

OUTCOMES = ("correct", "partial", "wrong", "refused", "invalid")
_CURRENCY = re.compile(r"(?i)\b(?:ngn|naira|usd|dollars?|eur|gbp)\b|[₦$€£,]")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def normalise(value: str) -> str:
    text = unicodedata.normalize("NFKD", value or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = _CURRENCY.sub(" ", text.lower())
    text = re.sub(r"[^a-z0-9. ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip().strip(".")


def _as_number(value: str) -> float | None:
    match = _NUMBER.search((value or "").replace(",", ""))
    return float(match.group()) if match else None


def field_matches(field: ExpectedField, given: str | None) -> bool:
    if given is None or not str(given).strip():
        return False
    if field.kind in {"money", "number"}:
        expected_num, given_num = _as_number(field.expected), _as_number(str(given))
        if expected_num is None or given_num is None:
            return False
        return abs(expected_num - given_num) <= max(field.tolerance, 0.005)
    candidates = {normalise(field.expected)} | {normalise(a) for a in field.aliases}
    return normalise(str(given)) in candidates


@dataclass(frozen=True)
class CaseScore:
    case_id: str
    category: str
    outcome: str
    matched: tuple[str, ...]
    missed: tuple[str, ...]
    confidence: float
    detail: str = ""

    def to_dict(self) -> dict:
        return {"case_id": self.case_id, "category": self.category,
                "outcome": self.outcome, "matched": list(self.matched),
                "missed": list(self.missed), "confidence": self.confidence,
                "detail": self.detail}


def score_case(case: Case, answer: Answer) -> CaseScore:
    if case.expect_refusal:
        if answer.status == "refused":
            return CaseScore(case.case_id, case.category, "correct", (), (),
                             answer.confidence, "Refusal expected and given.")
        return CaseScore(case.case_id, case.category, "wrong", (),
                         tuple(f.name for f in case.fields), answer.confidence,
                         "An answer was given where refusal was expected.")
    if answer.status == "refused":
        return CaseScore(case.case_id, case.category, "refused", (),
                         tuple(f.name for f in case.fields), answer.confidence,
                         "The model refused a case with visible answers.")
    matched, missed = [], []
    for field in case.fields:
        (matched if field_matches(field, answer.fields.get(field.name)) else missed).append(field.name)
    if matched and not missed:
        outcome = "correct"
    elif matched:
        outcome = "partial"
    else:
        outcome = "wrong"
    return CaseScore(case.case_id, case.category, outcome, tuple(matched),
                     tuple(missed), answer.confidence)


def invalid_score(case: Case, detail: str) -> CaseScore:
    return CaseScore(case.case_id, case.category, "invalid", (),
                     tuple(f.name for f in case.fields), 0.0, detail)


def summarise(scores: list[CaseScore]) -> dict:
    """Accuracy by category, outcome counts and confidence calibration."""
    total = len(scores)
    counts = Counter(s.outcome for s in scores)
    by_category: dict[str, dict] = {}
    grouped: dict[str, list[CaseScore]] = defaultdict(list)
    for score in scores:
        grouped[score.category].append(score)
    for category in sorted(grouped):
        items = grouped[category]
        correct = sum(1 for s in items if s.outcome == "correct")
        by_category[category] = {
            "cases": len(items), "correct": correct,
            "accuracy": round(correct / len(items), 4) if items else 0.0,
        }
    # Expected calibration error over five confidence bins. A case counts
    # as a success only when fully correct, so partial credit cannot hide
    # overconfidence.
    bins: list[dict] = []
    ece = 0.0
    for index in range(5):
        low, high = index / 5, (index + 1) / 5
        items = [s for s in scores
                 if low <= s.confidence < high or (index == 4 and s.confidence == 1.0)]
        if not items:
            bins.append({"range": f"{low:.1f} to {high:.1f}", "cases": 0,
                         "mean_confidence": None, "accuracy": None})
            continue
        mean_conf = sum(s.confidence for s in items) / len(items)
        accuracy = sum(1 for s in items if s.outcome == "correct") / len(items)
        ece += (len(items) / total) * abs(mean_conf - accuracy) if total else 0.0
        bins.append({"range": f"{low:.1f} to {high:.1f}", "cases": len(items),
                     "mean_confidence": round(mean_conf, 4),
                     "accuracy": round(accuracy, 4)})
    correct_total = counts.get("correct", 0)
    return {
        "cases": total,
        "outcomes": {name: counts.get(name, 0) for name in OUTCOMES},
        "accuracy": round(correct_total / total, 4) if total else 0.0,
        "by_category": by_category,
        "calibration": {"expected_calibration_error": round(ece, 4), "bins": bins},
    }
