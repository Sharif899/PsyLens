"""Evaluation harness with idempotency, audit log and results export."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from .adapter import Adapter, ModelUnavailable
from .imageguard import ImageRejected, prepare_path
from .prompt import MODEL_ID, PROMPT_VERSION, build_prompt, rubric
from .safety import guard_export, scan_text
from .schema import Answer, Case, SchemaError
from .scoring import CaseScore, invalid_score, score_case, summarise


@dataclass
class RunRecord:
    case: Case
    score: CaseScore
    status: str
    answer_fields: dict
    uncertainty: str
    image_sha256: str
    quality_flags: list
    latency_ms: int | None
    cached: bool
    raw_answer: str

    def to_dict(self) -> dict:
        return {
            "case_id": self.case.case_id, "category": self.case.category,
            "question": self.case.question, "note": self.case.note,
            "expected": {f.name: f.expected for f in self.case.fields},
            "expect_refusal": self.case.expect_refusal,
            "status": self.status, "answer_fields": self.answer_fields,
            "uncertainty": guard_export(self.uncertainty),
            "score": self.score.to_dict(),
            "image_sha256": self.image_sha256,
            "quality_flags": self.quality_flags,
            "latency_ms": self.latency_ms, "cached": self.cached,
            "raw_answer": guard_export(self.raw_answer),
        }


def cache_key(image_sha256: str, case_id: str, model_id: str = MODEL_ID,
              prompt: str = "", runtime: str = "") -> str:
    # The exact prompt text and runtime are part of the key, so editing a
    # question or switching runtime can never reuse a stale answer.
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    material = f"{image_sha256}|{case_id}|{PROMPT_VERSION}|{model_id}|{prompt_hash}|{runtime}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class AuditLog:
    """Append only JSON lines. Hashes and outcomes only, never image data."""

    def __init__(self, path: str | None):
        self.path = path

    def write(self, event: dict) -> None:
        if not self.path:
            return
        record = {"at": datetime.now(timezone.utc).isoformat(), **event}
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


class Harness:
    def __init__(self, adapter: Adapter, cache_dir: str | None = None,
                 audit_path: str | None = None, base_dir: str = "."):
        self.adapter = adapter
        self.cache_dir = cache_dir
        self.audit = AuditLog(audit_path)
        self.base_dir = base_dir

    def _cache_read(self, key: str) -> dict | None:
        if not self.cache_dir:
            return None
        path = os.path.join(self.cache_dir, key + ".json")
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    def _cache_write(self, key: str, payload: dict) -> None:
        if not self.cache_dir:
            return
        os.makedirs(self.cache_dir, exist_ok=True)
        path = os.path.join(self.cache_dir, key + ".json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)

    def run_case(self, case: Case) -> RunRecord:
        image_path = case.image_path
        if not os.path.isabs(image_path):
            image_path = os.path.join(self.base_dir, image_path)
        try:
            prepared = prepare_path(image_path)
        except (ImageRejected, OSError) as exc:
            score = invalid_score(case, f"Image guard rejected the case image: {exc}")
            self.audit.write({"event": "image_rejected", "case_id": case.case_id})
            return RunRecord(case, score, "invalid", {}, "", "", [], None, False, "")

        prompt = build_prompt(case)
        key = cache_key(prepared.sha256, case.case_id, prompt=prompt,
                        runtime=getattr(self.adapter, "name", "unknown"))
        cached = self._cache_read(key)
        if cached is not None:
            raw, latency, was_cached = cached["raw_answer"], cached.get("latency_ms"), True
        else:
            try:
                reply = self.adapter.answer(prepared, prompt)
            except ModelUnavailable as exc:
                # A queued record, clearly labelled. It is never scored as
                # a model answer and never enters accuracy as a success.
                score = CaseScore(case.case_id, case.category, "refused", (),
                                  tuple(f.name for f in case.fields), 0.0,
                                  "Queued. No local model runtime answered.")
                self.audit.write({"event": "queued", "case_id": case.case_id,
                                  "image_sha256": prepared.sha256})
                return RunRecord(case, score, "queued", {}, str(exc),
                                 prepared.sha256,
                                 list(prepared.report.quality_flags),
                                 None, False, "")
            raw, latency, was_cached = reply.text, reply.latency_ms, False
            self._cache_write(key, {"raw_answer": raw, "latency_ms": latency,
                                    "model_id": reply.model_id,
                                    "runtime": reply.runtime,
                                    "prompt_version": PROMPT_VERSION})
        try:
            answer = Answer.parse(raw)
            score = score_case(case, answer)
            status, fields, uncertainty = answer.status, answer.fields, answer.uncertainty
        except SchemaError as exc:
            score = invalid_score(case, str(exc))
            status, fields, uncertainty = "invalid", {}, str(exc)
        sensitive = scan_text(raw)
        self.audit.write({
            "event": "scored", "case_id": case.case_id,
            "image_sha256": prepared.sha256, "outcome": score.outcome,
            "cached": was_cached, "sensitive_patterns": sensitive,
            "prompt_version": PROMPT_VERSION,
        })
        return RunRecord(case, score, status, fields, uncertainty,
                         prepared.sha256, list(prepared.report.quality_flags),
                         latency, was_cached, raw)

    def run_all(self, cases: list[Case]) -> list[RunRecord]:
        return [self.run_case(case) for case in cases]


def evaluate_saved_answers(cases: list[Case], answers: dict[str, str]) -> list[RunRecord]:
    """Score answers recorded earlier, for example from a device run."""
    records = []
    for case in cases:
        raw = answers.get(case.case_id)
        if raw is None:
            score = invalid_score(case, "No saved answer for this case.")
            records.append(RunRecord(case, score, "missing", {}, "", "", [],
                                     None, False, ""))
            continue
        try:
            answer = Answer.parse(raw)
            score = score_case(case, answer)
            records.append(RunRecord(case, score, answer.status, answer.fields,
                                     answer.uncertainty, "", [], None, False, raw))
        except SchemaError as exc:
            records.append(RunRecord(case, invalid_score(case, str(exc)),
                                     "invalid", {}, str(exc), "", [], None, False, raw))
    return records


def build_report(records: list[RunRecord], adapter_info: dict,
                 device: str = "not recorded yet") -> dict:
    scored = [r for r in records if r.status != "queued"]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "prompt_version": PROMPT_VERSION,
        "adapter": adapter_info,
        "device": device,
        "rubric": rubric(),
        "queued_cases": sum(1 for r in records if r.status == "queued"),
        "summary": summarise([r.score for r in scored]),
        "records": [r.to_dict() for r in records],
    }


def report_json(report: dict) -> str:
    return json.dumps(report, indent=2, sort_keys=True)


def report_csv(report: dict) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["case_id", "category", "status", "outcome", "matched",
                     "missed", "confidence", "latency_ms", "cached"])
    for record in report["records"]:
        score = record["score"]
        writer.writerow([record["case_id"], record["category"], record["status"],
                         score["outcome"], " ".join(score["matched"]),
                         " ".join(score["missed"]), score["confidence"],
                         record["latency_ms"], record["cached"]])
    return buffer.getvalue()


def report_markdown(report: dict) -> str:
    summary = report["summary"]
    lines = [
        "# PsyLens Results",
        "",
        f"Generated {report['generated_at']} with model {report['model_id']} "
        f"and prompt {report['prompt_version']}.",
        f"Device: {report['device']}. Runtime: {report['adapter'].get('runtime', 'unknown')}.",
        f"Queued cases with no model answer: {report['queued_cases']}. "
        "Queued cases are excluded from accuracy and are never presented as model output.",
        "",
        "## Summary",
        "",
        f"Scored cases: {summary['cases']}. Correct: {summary['outcomes']['correct']}. "
        f"Accuracy: {summary['accuracy']:.1%}. "
        f"Calibration error: {summary['calibration']['expected_calibration_error']:.4f}.",
        "",
        "| Category | Cases | Correct | Accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for category, stats in summary["by_category"].items():
        lines.append(f"| {category} | {stats['cases']} | {stats['correct']} | {stats['accuracy']:.1%} |")
    lines += ["", "## Cases", ""]
    for record in report["records"]:
        score = record["score"]
        lines += [
            f"### {record['case_id']} ({record['category']})",
            "",
            f"Question: {record['question']}",
            f"Expected: {json.dumps(record['expected'])}"
            + (" Refusal expected." if record["expect_refusal"] else ""),
            f"Status: {record['status']}. Outcome: {score['outcome']}. "
            f"Matched: {', '.join(score['matched']) or 'none'}. "
            f"Missed: {', '.join(score['missed']) or 'none'}.",
            f"Answer fields: {json.dumps(record['answer_fields'])}",
            f"Uncertainty: {record['uncertainty'] or 'none stated'}",
            "",
        ]
    return guard_export("\n".join(lines))
