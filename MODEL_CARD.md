# Model card: CAD-to-real part presence baseline

## Intended use

An inspectable classical computer-vision baseline for flagging mapped parts in
the supplied, pixel-aligned CAD-to-physical-image samples as `PRESENT`,
`ABSENT`, `UNCERTAIN`, or `NOT_INSPECTABLE`.

## Inputs

- Physical RGB image (`BG_*.png`)
- CAD reference image (`FG_00.png`)
- Stencil mask (`Mask_00_00.bmp`)
- Part-name/stencil-value mapping (`0000.json`)

The dataset is not included in this source checkout. See the dataset setup
instructions in `README.md`.

## Method

- Decode the integer stencil-ID channel and construct mapped part regions.
- Use repeated large-washer regions or M8-bolt regions as fastener anchors.
- Evaluate physical-image crops using grayscale variation, Canny edge density,
  and gradient magnitude.
- Use mapped mask-boundary evidence for large structural regions.
- Associate nearby mapped sub-parts with their nearest repeated-fastener anchor.
- Recheck small stencil regions using enlarged CAD and real crops with a
  gradient-shape similarity comparison. Report regions without usable evidence
  as `NOT_INSPECTABLE` and omit them from visual overlays.
- Draw each mapped `StencilValue` object as a status-colored mask overlay.
  Physical-image overlays label objects with evidence scores; CAD overlays use
  stencil IDs.

## Assumptions and limitations

- Real images, CAD images, and masks share a pixel canvas and aligned component
  locations. The baseline does not register arbitrary camera pose, crop, scale,
  or perspective differences.
- This is a deterministic hand-designed feature baseline, not a learned
  detector. Its thresholds may not generalize beyond the supplied samples.
- Decisions use evidence cutoffs: anchor PRESENT/ABSENT at 0.65/0.55,
  generic-region PRESENT/ABSENT at 0.60/0.20, and zoom shape-similarity
  PRESENT/ABSENT at 0.62/0.52. Scores remain heuristic values.
- `ABSENT` is currently emitted for supported repeated-fastener regions or
  when the CAD-to-real shape comparison finds a strong mismatch inside the
  mapped object footprint.
  Inconclusive comparisons are `NOT_INSPECTABLE`.
- Scores are heuristic values, not calibrated probabilities or accuracy
  measurements.
- Zero-pixel stencil IDs are reported as `NOT_INSPECTABLE`.

## Evaluation status

Functional tests check the 32-row contract, stencil-value coverage, supported
statuses, and zero-pixel handling. They are not an accuracy benchmark. There are
no independently adjudicated labels for all part-image pairs.

## Operational guidance

Review `evidence/` crops and both real and CAD overlays, especially for
`ABSENT` and `UNCERTAIN` results. Before deployment, build a manually reviewed
validation set and measure precision, recall, false-absence rate, and
uncertainty coverage.
