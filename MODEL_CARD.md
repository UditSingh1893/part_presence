# Model card: CAD-to-real part presence baseline

## Intended use

An inspectable classical computer-vision baseline for flagging mapped parts in
the supplied, pixel-aligned CAD-to-physical-image samples as `PRESENT`,
`ABSENT`, or `UNCERTAIN`.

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
- Keep weak or missing-mask evidence `UNCERTAIN`.

## Assumptions and limitations

- Real images, CAD images, and masks share a pixel canvas and aligned component
  locations. The baseline does not register arbitrary camera pose, crop, scale,
  or perspective differences.
- This is a deterministic hand-designed feature baseline, not a learned
  detector. Its thresholds may not generalize beyond the supplied samples.
- `ABSENT` is currently emitted only for supported repeated-fastener regions.
  Other weak evidence remains `UNCERTAIN` rather than being forced into a
  binary decision.
- Scores are heuristic values, not calibrated probabilities or accuracy
  measurements.
- Zero-pixel stencil IDs are reported as `UNCERTAIN` with
  `MASK_DATA_MISSING` in the reason.

## Evaluation status

Functional tests check the 32-row contract, selected missing-fastener cases,
and zero-pixel stencil handling on five supplied images. These checks are not
an accuracy benchmark. There are no independently adjudicated labels for all
160 part-image pairs.

## Operational guidance

Review `evidence/` crops and both real and CAD overlays, especially for
`ABSENT` and `UNCERTAIN` results. Before deployment, build a manually reviewed
validation set and measure precision, recall, false-absence rate, and
uncertainty coverage.
