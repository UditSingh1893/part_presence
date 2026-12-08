# CAD-to-real part presence baseline

A classical computer-vision baseline that checks mapped regions in a physical
image and reports each JSON stencil entry as `PRESENT`, `ABSENT`, `UNCERTAIN`,
or `NOT_INSPECTABLE`. Predictions come from
`part_presence.vision.classify_sample`; external annotation labels are not used.

## What it does

- Reads a physical image, its CAD image, a stencil mask, and the part-name to
  stencil-value JSON mapping.
- Requires the real image, CAD image, and mask to have matching dimensions and
  uses their native pixel coordinates. It does not register images taken from
  a different camera pose, scale, crop, or perspective.
- Produces exactly one result row for each JSON `StencilValue` (32 rows for the
  supplied samples), with status, evidence score, mapped coordinates, method,
  and reason.
- Uses evidence rules based on each distinct `StencilValue` in `Mask_00_00`.
  Small stencil regions receive a zoomed CAD-to-real gradient-shape comparison.
  Regions without usable evidence are `NOT_INSPECTABLE` and omitted from overlays.
- Writes whole-object status-colored stencil overlays on both the physical and
  CAD images. Green means `PRESENT`, red means `ABSENT`, and yellow means
  `UNCERTAIN`. Physical overlays show evidence scores; CAD overlays show stencil
  IDs. Both omit `NOT_INSPECTABLE` regions and place labels beside each object's
  largest connected stencil component.

This is a deterministic heuristic baseline, not a trained or independently
validated inspection system. Its scores are not probabilities or accuracy
metrics. Review the generated evidence before relying on a status.

## Dataset setup

The image dataset is not included in this source checkout. Obtain the supplied
dataset separately and use either of these layouts:

1. Place the archive at `data/AI_sample_CAD.zip`. The program extracts it on
   first run to `data/raw/AI_sample_CAD/`.
2. Or extract it yourself to `data/raw/AI_sample_CAD/`.

The dataset directory name is not repeated beneath `outputs/visualizations/`;
only sample filenames and optional subdirectories such as `TestCase2/` appear.

The dataset root must contain `FG_00.png`, `Mask_00_00.bmp`, `0000.json`, and
the physical `BG_*.png` images. The optional `TestCase2/` subfolder uses the
same layout. You can also pass an extracted dataset root with `--dataset`.

## Run

Python 3.10 or newer is recommended.

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python run.py
```

To use a non-default dataset folder:

```powershell
python run.py --dataset path\to\AI_sample_CAD
```

On Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

The `run_windows.bat` and `run_linux_mac.sh` helpers perform these steps on
their respective platforms.

The run creates a timestamped folder under `outputs/` containing:

- `summary.txt` and `summary.csv` with per-image counts.
- `results.csv` and `results.json` with one row per mapped part and its
  evidence details.
- `visualizations/` with whole-object status-colored physical and CAD overlays.
  The physical image uses `<image>_overlay.jpg`; the CAD image uses
  `<image>_cad_overlay.jpg`. Physical overlays show scores, while CAD overlays
  show stencil IDs.
- `evidence/` with paired CAD and physical crops for repeated-fastener anchors.

## Tests

Install the development dependencies and run the supplied-data checks:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests require the supplied dataset in one of the layouts described above.
They check the 32-row contract, unique stencil-value coverage, valid statuses,
and zero-pixel handling. They do not measure predictive accuracy.

## Project files

- `src/part_presence/dataset.py` loads the dataset and stencil mapping.
- `src/part_presence/vision.py` classifies parts and writes visual evidence.
- `src/part_presence/reports.py` writes CSV, JSON, and text reports.
- `src/part_presence/cli.py` provides the command-line entry point.
- `tests/` contains the functional checks.
- `MODEL_CARD.md` documents intended use and limitations.
