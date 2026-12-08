# Project instructions

- The default execution path must use `part_presence.vision.classify_sample`; do not use annotation or proposed-label files to determine statuses.
- Keep predictions evidence-driven. Do not hard-code per-image expected statuses or counts.
- Zero-pixel stencil IDs must remain UNCERTAIN and include `MASK_DATA_MISSING` in the reason.
- Every sample must produce exactly 32 rows, one per JSON `StencilValue`.
- Keep evidence scores, region coordinates, detector method and reason in the CSV/JSON reports.
- If changing thresholds, run the test suite and inspect the evidence crops and visualizations.
- Do not describe the heuristic score as a probability or accuracy metric.
