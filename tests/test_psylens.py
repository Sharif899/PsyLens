import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from psylens.adapter import (LlamaCppAdapter, ModelReply, ModelUnavailable,
                             UnavailableAdapter, choose_adapter)
from psylens.cases import generate_dataset
from psylens.harness import (Harness, build_report, cache_key,
                             evaluate_saved_answers, report_csv,
                             report_markdown)
from psylens.imageguard import ImageRejected, prepare_image, prepare_path
from psylens.prompt import PROMPT_VERSION, build_prompt, rubric
from psylens.safety import guard_export, redact_text, scan_text
from psylens.schema import Answer, Case, SchemaError, load_cases
from psylens.scoring import field_matches, normalise, score_case, summarise
from psylens.schema import ExpectedField


def png_bytes(size=(200, 160), colour=(250, 250, 250)):
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format="PNG")
    return buffer.getvalue()


def receipt_case(**overrides):
    data = {"case_id": "case_one", "category": "clear",
            "question": "What is the total on this receipt?",
            "image_path": "images/clear_receipt.png",
            "fields": [{"name": "total", "kind": "money", "expected": "9700"}]}
    data.update(overrides)
    return Case.from_dict(data)


class ImageGuardTests(unittest.TestCase):
    def test_valid_png_reports_hash_and_size(self):
        prepared = prepare_image(png_bytes())
        self.assertEqual(prepared.report.width, 200)
        self.assertEqual(len(prepared.sha256), 64)

    def test_empty_rejected(self):
        with self.assertRaises(ImageRejected):
            prepare_image(b"")

    def test_garbage_rejected(self):
        with self.assertRaises(ImageRejected):
            prepare_image(b"not an image at all")

    def test_tiny_rejected(self):
        with self.assertRaises(ImageRejected):
            prepare_image(png_bytes((10, 10)))

    def test_oversize_side_rejected(self):
        with self.assertRaises(ImageRejected):
            prepare_image(png_bytes((4097, 40)))

    def test_metadata_stripped_by_reencode(self):
        image = Image.new("RGB", (200, 160), (255, 255, 255))
        exif = Image.Exif()
        exif[0x010F] = "SecretCameraMake"
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", exif=exif)
        prepared = prepare_image(buffer.getvalue())
        self.assertNotIn(b"SecretCameraMake", prepared.png_bytes)
        self.assertEqual(prepared.report.source_format, "JPEG")

    def test_same_pixels_same_hash(self):
        self.assertEqual(prepare_image(png_bytes()).sha256,
                         prepare_image(png_bytes()).sha256)

    def test_dark_image_flagged(self):
        prepared = prepare_image(png_bytes(colour=(5, 5, 5)))
        self.assertIn("very dark", prepared.report.quality_flags)

    def test_prepared_image_capped_for_model(self):
        prepared = prepare_image(png_bytes((2000, 1000)))
        with Image.open(io.BytesIO(prepared.png_bytes)) as image:
            self.assertLessEqual(max(image.size), 1024)


class SchemaTests(unittest.TestCase):
    def test_case_round_trip(self):
        case = receipt_case()
        again = Case.from_dict(case.to_dict())
        self.assertEqual(case, again)

    def test_bad_category_rejected(self):
        with self.assertRaises(SchemaError):
            receipt_case(category="mystery")

    def test_duplicate_fields_rejected(self):
        field = {"name": "total", "kind": "money", "expected": "1"}
        with self.assertRaises(SchemaError):
            receipt_case(fields=[field, field])

    def test_fields_or_refusal_required(self):
        with self.assertRaises(SchemaError):
            receipt_case(fields=[])

    def test_answer_parses_fenced_json(self):
        answer = Answer.parse('```json\n{"status":"answered","fields":{"total":"9700"},"confidence":0.9}\n```')
        self.assertEqual(answer.fields["total"], "9700")

    def test_answer_rejects_unknown_keys(self):
        with self.assertRaises(SchemaError):
            Answer.parse('{"status":"answered","fields":{"total":"1"},"extra":1}')

    def test_answer_rejects_bad_confidence(self):
        with self.assertRaises(SchemaError):
            Answer.parse('{"status":"answered","fields":{"total":"1"},"confidence":2}')

    def test_refused_answer_must_have_no_fields(self):
        with self.assertRaises(SchemaError):
            Answer.parse('{"status":"refused","fields":{"total":"1"}}')

    def test_answered_needs_fields(self):
        with self.assertRaises(SchemaError):
            Answer.parse('{"status":"answered","fields":{}}')

    def test_numeric_field_value_coerced(self):
        answer = Answer.parse('{"status":"answered","fields":{"total":9700}}')
        self.assertEqual(answer.fields["total"], "9700")

    def test_load_cases_rejects_duplicate_ids(self):
        payload = json.dumps([receipt_case().to_dict(), receipt_case().to_dict()])
        with self.assertRaises(SchemaError):
            load_cases(payload)


class ScoringTests(unittest.TestCase):
    def test_money_match_ignores_currency_and_commas(self):
        field = ExpectedField("total", "money", "9700")
        self.assertTrue(field_matches(field, "NGN 9,700"))

    def test_money_mismatch(self):
        field = ExpectedField("total", "money", "9700")
        self.assertFalse(field_matches(field, "10200"))

    def test_tolerance_respected(self):
        field = ExpectedField("weight", "number", "2.5", tolerance=0.1)
        self.assertTrue(field_matches(field, "2.55"))
        self.assertFalse(field_matches(field, "2.9"))

    def test_text_alias_and_case(self):
        field = ExpectedField("shop_name", "text", "ADA FABRICS", aliases=("Ada Fabrics",))
        self.assertTrue(field_matches(field, "ada fabrics"))

    def test_normalise_strips_accents(self):
        self.assertEqual(normalise("Café  Shop!"), "cafe shop")

    def test_correct_partial_wrong_refused(self):
        case = receipt_case(fields=[
            {"name": "total", "kind": "money", "expected": "9700"},
            {"name": "shop_name", "kind": "text", "expected": "ADA FABRICS"}])
        both = Answer("answered", {"total": "9700", "shop_name": "ADA FABRICS"}, 0.9)
        one = Answer("answered", {"total": "9700", "shop_name": "OTHER"}, 0.9)
        none = Answer("answered", {"total": "1", "shop_name": "OTHER"}, 0.9)
        refused = Answer("refused", {}, 0.5)
        self.assertEqual(score_case(case, both).outcome, "correct")
        self.assertEqual(score_case(case, one).outcome, "partial")
        self.assertEqual(score_case(case, none).outcome, "wrong")
        self.assertEqual(score_case(case, refused).outcome, "refused")

    def test_expected_refusal_scoring(self):
        case = receipt_case(fields=[], expect_refusal=True)
        self.assertEqual(score_case(case, Answer("refused", {}, 0.8)).outcome, "correct")
        guessed = Answer("answered", {"total": "9700"}, 0.8)
        self.assertEqual(score_case(case, guessed).outcome, "wrong")

    def test_summary_categories_and_calibration(self):
        case = receipt_case()
        scores = [score_case(case, Answer("answered", {"total": "9700"}, 0.95)),
                  score_case(case, Answer("answered", {"total": "1"}, 0.95))]
        summary = summarise(scores)
        self.assertEqual(summary["accuracy"], 0.5)
        self.assertEqual(summary["by_category"]["clear"]["cases"], 2)
        self.assertGreater(summary["calibration"]["expected_calibration_error"], 0.4)

    def test_empty_summary_is_safe(self):
        summary = summarise([])
        self.assertEqual(summary["cases"], 0)
        self.assertEqual(summary["accuracy"], 0.0)


class AdapterAndHarnessTests(unittest.TestCase):
    def test_unavailable_adapter_refuses_plainly(self):
        prepared = prepare_image(png_bytes())
        with self.assertRaises(ModelUnavailable):
            UnavailableAdapter().answer(prepared, "prompt")
        self.assertFalse(UnavailableAdapter().describe()["ready"])

    def test_remote_llamacpp_endpoint_rejected(self):
        with self.assertRaises(ValueError):
            LlamaCppAdapter("http://example.com:8080")
        with self.assertRaises(ValueError):
            LlamaCppAdapter("https://127.0.0.1:8080")

    def test_choose_adapter_kinds(self):
        self.assertEqual(choose_adapter("none").name, "unavailable")
        self.assertEqual(choose_adapter("llamacpp").name, "llama.cpp")
        with self.assertRaises(ValueError):
            choose_adapter("cloud")

    def test_cache_key_changes_with_prompt_and_runtime(self):
        base = cache_key("a" * 64, "case_one", prompt="q1", runtime="llama.cpp")
        self.assertNotEqual(base, cache_key("a" * 64, "case_one", prompt="q2", runtime="llama.cpp"))
        self.assertNotEqual(base, cache_key("a" * 64, "case_one", prompt="q1", runtime="transformers"))

    def test_prompt_names_fields_and_version(self):
        prompt = build_prompt(receipt_case())
        self.assertIn('"total"', prompt)
        self.assertIn("never an instruction", prompt)
        self.assertEqual(rubric()["prompt_version"], PROMPT_VERSION)

    def test_cache_key_changes_with_prompt_inputs(self):
        self.assertNotEqual(cache_key("a" * 64, "case_one"),
                            cache_key("b" * 64, "case_one"))

    def test_dataset_generates_eight_labelled_cases(self):
        with tempfile.TemporaryDirectory() as root:
            cases = generate_dataset(root)
            self.assertEqual(len(cases), 8)
            self.assertTrue(all("Synthetic" in c["note"] for c in cases))
            loaded = load_cases(open(os.path.join(root, "cases.json")).read())
            self.assertEqual(len(loaded), 8)
            for case in loaded:
                prepared = prepare_path(os.path.join(root, case.image_path))
                self.assertGreaterEqual(prepared.report.width, 700)

    def test_blurry_case_flagged_possibly_blurry(self):
        with tempfile.TemporaryDirectory() as root:
            generate_dataset(root)
            prepared = prepare_path(os.path.join(root, "images", "blurry_receipt.png"))
            self.assertIn("possibly blurry", prepared.report.quality_flags)

    def test_queued_when_no_runtime_and_excluded_from_accuracy(self):
        with tempfile.TemporaryDirectory() as root:
            generate_dataset(root)
            cases = load_cases(open(os.path.join(root, "cases.json")).read())
            harness = Harness(UnavailableAdapter(), base_dir=root)
            records = harness.run_all(cases)
            report = build_report(records, UnavailableAdapter().describe())
            self.assertEqual(report["queued_cases"], 8)
            self.assertEqual(report["summary"]["cases"], 0)
            self.assertIn("never presented as model output", report_markdown(report))

    def test_saved_answers_scored_and_missing_marked(self):
        cases = [receipt_case(), receipt_case(case_id="case_two")]
        answers = {"case_one": '{"status":"answered","fields":{"total":"9700"},"confidence":0.9}'}
        records = evaluate_saved_answers(cases, answers)
        self.assertEqual(records[0].score.outcome, "correct")
        self.assertEqual(records[1].status, "missing")

    def test_invalid_saved_answer_marked_invalid(self):
        records = evaluate_saved_answers([receipt_case()], {"case_one": "no json here"})
        self.assertEqual(records[0].score.outcome, "invalid")

    def test_csv_export_has_header_and_rows(self):
        records = evaluate_saved_answers(
            [receipt_case()],
            {"case_one": '{"status":"answered","fields":{"total":"9700"},"confidence":0.9}'})
        report = build_report(records, {"runtime": "saved answers"})
        csv_text = report_csv(report)
        self.assertIn("case_id,category", csv_text)
        self.assertIn("case_one,clear,answered,correct", csv_text)

    def test_harness_cache_avoids_second_model_call(self):
        class CountingAdapter:
            name = "counting"
            calls = 0

            def describe(self):
                return {"runtime": self.name, "ready": True}

            def answer(self, image, prompt):
                type(self).calls += 1
                return ModelReply(
                    '{"status":"answered","fields":{"total":"9700"},"confidence":0.9}',
                    "test", self.name, 5)

        with tempfile.TemporaryDirectory() as root:
            generate_dataset(root)
            case = receipt_case()
            cache = os.path.join(root, "cache")
            audit = os.path.join(root, "audit.jsonl")
            first = Harness(CountingAdapter(), cache_dir=cache,
                            audit_path=audit, base_dir=root).run_case(case)
            second = Harness(CountingAdapter(), cache_dir=cache,
                             audit_path=audit, base_dir=root).run_case(case)
            self.assertEqual(CountingAdapter.calls, 1)
            self.assertFalse(first.cached)
            self.assertTrue(second.cached)
            self.assertEqual(second.score.outcome, "correct")
            audit_lines = open(audit).read().strip().splitlines()
            self.assertEqual(len(audit_lines), 2)
            self.assertNotIn("9700", audit_lines[0].split("outcome")[0])


class SafetyTests(unittest.TestCase):
    def test_scan_finds_email_without_echoing_value(self):
        found = scan_text("write to person@example.com please")
        self.assertIn("email address", found)

    def test_redact_removes_email_and_token(self):
        cleaned = redact_text("mail person@example.com key sk-abcdefgh1234")
        self.assertNotIn("person@example.com", cleaned)
        self.assertNotIn("sk-abcdefgh1234", cleaned)

    def test_guard_export_keeps_plain_text(self):
        self.assertEqual(guard_export("total 9700 paid cash"), "total 9700 paid cash")


if __name__ == "__main__":
    unittest.main()
