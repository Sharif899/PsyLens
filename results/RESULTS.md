# PsyLens Results

Generated 2026-12-26T09:14:30.360442+00:00 with model qvac/VisionPsy2-850M and prompt psylens_prompt_v1.
Device: not recorded yet. Runtime: unavailable.
Queued cases with no model answer: 8. Queued cases are excluded from accuracy and are never presented as model output.

## Summary

Scored cases: 0. Correct: 0. Accuracy: 0.0%. Calibration error: 0.0000.

| Category | Cases | Correct | Accuracy |
| --- | ---: | ---: | ---: |

## Cases

### clear_receipt (clear)

Question: What is the shop name and the total on this receipt?
Expected: {"shop_name": "ADA FABRICS", "total": "9700"}
Status: queued. Outcome: refused. Matched: none. Missed: shop_name, total.
Answer fields: {}
Uncertainty: No local VisionPsy2 runtime is installed yet, so PsyLens will not invent an answer. Install llama.cpp with the GGUF build or Transformers with the model weights, then run again.

### blurry_receipt (blurry)

Question: What is the total on this receipt?
Expected: {"total": "9700"}
Status: queued. Outcome: refused. Matched: none. Missed: total.
Answer fields: {}
Uncertainty: No local VisionPsy2 runtime is installed yet, so PsyLens will not invent an answer. Install llama.cpp with the GGUF build or Transformers with the model weights, then run again.

### incomplete_receipt (incomplete)

Question: What is the total on this receipt?
Expected: {} Refusal expected.
Status: queued. Outcome: refused. Matched: none. Missed: none.
Answer fields: {}
Uncertainty: No local VisionPsy2 runtime is installed yet, so PsyLens will not invent an answer. Install llama.cpp with the GGUF build or Transformers with the model weights, then run again.

### rotated_receipt (rotated)

Question: What is the total on this receipt?
Expected: {"total": "9700"}
Status: queued. Outcome: refused. Matched: none. Missed: total.
Answer fields: {}
Uncertainty: No local VisionPsy2 runtime is installed yet, so PsyLens will not invent an answer. Install llama.cpp with the GGUF build or Transformers with the model weights, then run again.

### glare_prices (glare)

Question: What is the price of rice per kilogram on this board?
Expected: {"rice_price": "2400"}
Status: queued. Outcome: refused. Matched: none. Missed: rice_price.
Answer fields: {}
Uncertainty: No local VisionPsy2 runtime is installed yet, so PsyLens will not invent an answer. Install llama.cpp with the GGUF build or Transformers with the model weights, then run again.

### confusing_receipt (confusing)

Question: What is the final total to pay on this receipt?
Expected: {"total": "9700"}
Status: queued. Outcome: refused. Matched: none. Missed: total.
Answer fields: {}
Uncertainty: No local VisionPsy2 runtime is installed yet, so PsyLens will not invent an answer. Install llama.cpp with the GGUF build or Transformers with the model weights, then run again.

### clear_meter (clear)

Question: What reading does this meter show?
Expected: {"reading": "4812"}
Status: queued. Outcome: refused. Matched: none. Missed: reading.
Answer fields: {}
Uncertainty: No local VisionPsy2 runtime is installed yet, so PsyLens will not invent an answer. Install llama.cpp with the GGUF build or Transformers with the model weights, then run again.

### blank_notice (incomplete)

Question: What is the total on this receipt?
Expected: {} Refusal expected.
Status: queued. Outcome: refused. Matched: none. Missed: none.
Answer fields: {}
Uncertainty: No local VisionPsy2 runtime is installed yet, so PsyLens will not invent an answer. Install llama.cpp with the GGUF build or Transformers with the model weights, then run again.
