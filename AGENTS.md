# Project instructions

- The default execution path must use `part_presence.vision.classify_sample`; do not use annotation or proposed-label files to determine statuses.
- Keep predictions evidence-driven. Do not hard-code per-image expected statuses or counts.
- Report zero-pixel and inconclusive stencil regions as `NOT_INSPECTABLE`; omit them from overlays.
- Every sample must produce exactly 32 rows, one per JSON `StencilValue`.
- Keep evidence scores, region coordinates, detector method and reason in the CSV/JSON reports.
- Keep real-image overlays score-labeled and CAD overlays stencil-ID-labeled.
- Place outputs directly under the run directory, without repeating the dataset root folder name.
- If changing thresholds, run the test suite and inspect the evidence crops and visualizations.
- Do not describe the heuristic score as a probability or accuracy metric.
