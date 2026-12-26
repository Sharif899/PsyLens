# PsyLens January Plan

## Where things stand

This repository is the early prototype, built before the VisionPsy hackathon week. The official page allows forming a team, planning, testing VisionPsy2, preparing datasets and building a prototype before 11 January 2027. It also requires something new or a meaningful improvement during 11 to 17 January 2027, and an earlier project cannot be submitted unchanged. This plan is that meaningful build, written down now so eligibility stays clean.

Submission window: 11 January 2027 at 12:00 UTC to 17 January 2027 at 16:00 UTC on DoraHacks. That is 13:00 to 17:00 West Africa Time.

## Meaningful build during the week

1. Install one local runtime and prove it: llama.cpp with the GGUF build and vision projector, or Transformers with the model weights. Record device, model version, prompt version and timing for every run.
2. Run the full tricky set through the real model. Keep original answers untouched in the results file, including failures.
3. Add permissioned everyday photos: receipts, price boards and meter readings shared with consent, personal details removed. Keep at least one blurry, incomplete or confusing case, as the Everyday apps track requires three examples including one such image.
4. Build the correction flow: show each field, mark uncertainty, let the person fix a value, and record what changed. The submission should show what VisionPsy2 saw, how the app used the answer and what happened next, including corrections.
5. Tune the prompt once from measured failures only, bump the prompt version, and rerun the same set so the change is comparable.
6. Report accuracy by category, calibration, latency per case and the single most instructive tricky case with expected value, model answer and what research could improve.
7. Record the demo video at two minutes or less showing the task from start to finish including one tricky case. Upload it publicly and confirm it plays without a login.
8. Answer the three form questions: model setup, where results live, and one difficult case for research to improve.
9. Check every link as a judge would: repository, demo, video and results path.
10. Submit on DoraHacks inside the window and keep the submitted project unchanged afterwards.

## Track and scoring fit

Track: Everyday apps. Judging weighs task completion, VisionPsy2 contribution, reproducibility, difficult cases and demo clarity. The harness already serves reproducibility and difficult cases. January work must earn the task completion and model contribution marks with real local reading.

## Risks and fallbacks

* Device too weak for the 850M build: try the smaller GGUF quantisation first, then the 490M sibling if rules and time allow, and record exactly what ran.
* Runtime install trouble: the saved answer evaluation path still scores device runs recorded elsewhere, and the queued honesty rule still holds.
* Real photos hard to permission: keep synthetic cases, say so plainly, and lean on the tricky categories.
