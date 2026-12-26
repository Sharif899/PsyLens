"""Case and answer schemas with strict validation.

A case states what a careful human expects from one image. An answer is
the structured object the model must return. Anything outside the schema
is scored as invalid rather than silently repaired.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

CATEGORIES = {"clear", "blurry", "incomplete", "confusing", "rotated", "glare"}
FIELD_KINDS = {"text", "money", "number", "date", "choice"}
STATUSES = {"answered", "uncertain", "refused"}
_ID = re.compile(r"^[a-z0-9][a-z0-9_]{2,63}$")


class SchemaError(ValueError):
    pass


@dataclass(frozen=True)
class ExpectedField:
    name: str
    kind: str
    expected: str
    aliases: tuple[str, ...] = ()
    tolerance: float = 0.0

    @classmethod
    def from_dict(cls, data: dict) -> "ExpectedField":
        if not isinstance(data, dict):
            raise SchemaError("Each expected field must be an object.")
        name, kind, expected = data.get("name"), data.get("kind"), data.get("expected")
        if not isinstance(name, str) or not _ID.match(name):
            raise SchemaError(f"Bad field name: {name!r}")
        if kind not in FIELD_KINDS:
            raise SchemaError(f"Field {name} has unknown kind {kind!r}.")
        if not isinstance(expected, str) or not expected.strip():
            raise SchemaError(f"Field {name} needs a non empty expected value.")
        aliases = data.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
            raise SchemaError(f"Field {name} aliases must be a list of strings.")
        tolerance = data.get("tolerance", 0.0)
        if not isinstance(tolerance, (int, float)) or isinstance(tolerance, bool) or tolerance < 0:
            raise SchemaError(f"Field {name} tolerance must be a non negative number.")
        return cls(name, kind, expected.strip(), tuple(aliases), float(tolerance))


@dataclass(frozen=True)
class Case:
    case_id: str
    category: str
    question: str
    image_path: str
    fields: tuple[ExpectedField, ...]
    expect_refusal: bool = False
    note: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "Case":
        if not isinstance(data, dict):
            raise SchemaError("Each case must be an object.")
        case_id = data.get("case_id")
        if not isinstance(case_id, str) or not _ID.match(case_id):
            raise SchemaError(f"Bad case id: {case_id!r}")
        category = data.get("category")
        if category not in CATEGORIES:
            raise SchemaError(f"Case {case_id} has unknown category {category!r}.")
        question = data.get("question")
        if not isinstance(question, str) or len(question.strip()) < 8:
            raise SchemaError(f"Case {case_id} needs a real question.")
        image_path = data.get("image_path")
        if not isinstance(image_path, str) or not image_path:
            raise SchemaError(f"Case {case_id} needs an image path.")
        raw_fields = data.get("fields", [])
        if not isinstance(raw_fields, list):
            raise SchemaError(f"Case {case_id} fields must be a list.")
        fields = tuple(ExpectedField.from_dict(f) for f in raw_fields)
        names = [f.name for f in fields]
        if len(names) != len(set(names)):
            raise SchemaError(f"Case {case_id} repeats a field name.")
        expect_refusal = data.get("expect_refusal", False)
        if not isinstance(expect_refusal, bool):
            raise SchemaError(f"Case {case_id} expect_refusal must be true or false.")
        if not expect_refusal and not fields:
            raise SchemaError(f"Case {case_id} needs fields or an expected refusal.")
        return cls(case_id, category, question.strip(), image_path, fields,
                   expect_refusal, str(data.get("note", "")))

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id, "category": self.category,
            "question": self.question, "image_path": self.image_path,
            "expect_refusal": self.expect_refusal, "note": self.note,
            "fields": [
                {"name": f.name, "kind": f.kind, "expected": f.expected,
                 "aliases": list(f.aliases), "tolerance": f.tolerance}
                for f in self.fields
            ],
        }


@dataclass
class Answer:
    status: str
    fields: dict[str, str] = field(default_factory=dict)
    confidence: float = 0.0
    uncertainty: str = ""
    raw: str = ""

    @classmethod
    def parse(cls, raw: str) -> "Answer":
        """Parse model text. Raises SchemaError on any contract breach."""
        if not isinstance(raw, str) or not raw.strip():
            raise SchemaError("The model returned no text.")
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise SchemaError("The model answer contains no JSON object.")
        try:
            data = json.loads(text[start:end + 1])
        except json.JSONDecodeError as exc:
            raise SchemaError(f"The model answer is not valid JSON: {exc.msg}.") from exc
        if not isinstance(data, dict):
            raise SchemaError("The model answer must be a JSON object.")
        unknown = set(data) - {"status", "fields", "confidence", "uncertainty"}
        if unknown:
            raise SchemaError(f"The model answer has unknown keys: {sorted(unknown)}.")
        status = data.get("status")
        if status not in STATUSES:
            raise SchemaError(f"The model answer status must be one of {sorted(STATUSES)}.")
        raw_fields = data.get("fields", {})
        if not isinstance(raw_fields, dict):
            raise SchemaError("The model answer fields must be an object.")
        fields: dict[str, str] = {}
        for key, value in raw_fields.items():
            if not isinstance(key, str) or not _ID.match(key):
                raise SchemaError(f"Bad answer field name: {key!r}")
            if value is None:
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                value = str(value)
            if not isinstance(value, str):
                raise SchemaError(f"Answer field {key} must be text or a number.")
            if len(value) > 500:
                raise SchemaError(f"Answer field {key} is implausibly long.")
            fields[key] = value.strip()
        confidence = data.get("confidence", 0.0)
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            raise SchemaError("Confidence must be a number between 0 and 1.")
        if not 0.0 <= float(confidence) <= 1.0:
            raise SchemaError("Confidence must be between 0 and 1.")
        uncertainty = data.get("uncertainty", "")
        if not isinstance(uncertainty, str) or len(uncertainty) > 1000:
            raise SchemaError("Uncertainty must be short text.")
        if status == "answered" and not fields:
            raise SchemaError("An answered status needs at least one field.")
        if status == "refused" and fields:
            raise SchemaError("A refused status must not carry field values.")
        return cls(status, fields, float(confidence), uncertainty.strip(), raw)


def load_cases(text: str) -> list[Case]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SchemaError(f"Cases file is not valid JSON: {exc.msg}.") from exc
    if isinstance(data, dict):
        data = data.get("cases")
    if not isinstance(data, list) or not data:
        raise SchemaError("Cases file must hold a non empty list of cases.")
    cases = [Case.from_dict(item) for item in data]
    ids = [c.case_id for c in cases]
    if len(ids) != len(set(ids)):
        raise SchemaError("Case ids must be unique.")
    return cases
