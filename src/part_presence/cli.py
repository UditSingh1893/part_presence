from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from .dataset import ensure_dataset, iter_samples, load_sample_arrays
from .reports import write_reports
from .vision import classify_sample, create_visualizations


def main(project_root: Path | None = None) -> int:
    root = project_root or Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Detect part presence/absence from physical images, CAD references, masks and JSON mappings."
    )
    parser.add_argument("--output", type=Path, default=None, help="Output directory (default: outputs/run_<timestamp>).")
    parser.add_argument(
        "--dataset", type=Path, default=None,
        help="Extracted dataset root (default: data/raw/AI_sample_CAD or data/AI_sample_CAD.zip).",
    )
    args = parser.parse_args()

    dataset_root = args.dataset or ensure_dataset(root)
    if not dataset_root.is_absolute():
        dataset_root = root / dataset_root
    if not dataset_root.exists():
        raise SystemExit(f"Dataset directory does not exist: {dataset_root}")

    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    output_dir = args.output or (root / "outputs" / run_name)
    if not output_dir.is_absolute():
        output_dir = root / output_dir

    all_rows = []
    metadata = []
    samples = iter_samples(dataset_root)
    print(f"Found {len(samples)} physical image(s). Running image-based part analysis...\n")

    for sample in samples:
        arrays = load_sample_arrays(sample)
        rows, summary = classify_sample(sample, arrays)
        create_visualizations(sample, arrays, rows, summary, output_dir)
        all_rows.extend(rows)
        metadata.append(summary)
        counts = {
            name: sum(r["status"] == name for r in rows)
            for name in ("PRESENT", "ABSENT", "UNCERTAIN", "NOT_INSPECTABLE")
        }
        print(
            f"{sample['sample_id']}: PRESENT {counts['PRESENT']}, ABSENT {counts['ABSENT']}, "
            f"UNCERTAIN {counts['UNCERTAIN']}, NOT INSPECTABLE {counts['NOT_INSPECTABLE']}"
        )

    write_reports(output_dir, all_rows, metadata)
    expected_rows = len(samples) * 32
    if len(all_rows) != expected_rows:
        raise SystemExit(f"Expected {expected_rows} output rows (32 per image); generated {len(all_rows)}")

    print(f"\nPredictions and visual evidence saved to: {output_dir}")
    return 0
