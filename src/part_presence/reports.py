from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


RESULT_FIELDS = [
    "sample_id", "stencil_id", "part_name", "status", "confidence", "evidence_score",
    "mask_pixel_count", "largest_component_area", "center_x", "center_y",
    "anchor_stencil_id", "method", "reason",
]


def write_reports(output_dir: Path, rows: list[dict[str, Any]], metadata: list[dict[str, Any]]) -> dict[str, Counter]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_sample[row["sample_id"]].append(row)

    summaries: dict[str, Counter] = {}
    for sample_id, sample_rows in rows_by_sample.items():
        counter = Counter(r["status"] for r in sample_rows)
        for status in ("PRESENT", "ABSENT", "UNCERTAIN"):
            counter.setdefault(status, 0)
        summaries[sample_id] = counter

    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    (output_dir / "results.json").write_text(
        json.dumps({
            "model": "classical_cv_baseline_v2",
            "notes": [
                "Predictions are derived from supplied image pixels and segmentation masks.",
                "Zero-pixel stencil IDs are UNCERTAIN, not automatically ABSENT.",
                "This is a heuristic baseline, not a trained or independently validated model.",
            ],
            "summaries": {k: dict(v) for k, v in summaries.items()},
            "samples": metadata,
            "parts": rows,
        }, indent=2),
        encoding="utf-8",
    )

    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "PRESENT", "ABSENT", "UNCERTAIN", "TOTAL"])
        for sample_id in sorted(summaries):
            c = summaries[sample_id]
            writer.writerow([sample_id, c["PRESENT"], c["ABSENT"], c["UNCERTAIN"], sum(c.values())])

    lines = [
        "PART PRESENCE DETECTION RESULTS — COMPUTER-VISION PREDICTIONS",
        "=" * 74,
        "Method: mask-coordinate regions + local texture/edge evidence + repeated-fastener grouping.",
        "These results are heuristic predictions and are not certified ground truth.",
        "A zero-pixel stencil ID is reported as UNCERTAIN (MASK_DATA_MISSING).",
        "",
    ]
    for sample_id in sorted(summaries):
        c = summaries[sample_id]
        total = sum(c.values())
        lines.append(
            f"{sample_id}: PRESENT {c['PRESENT']}, ABSENT {c['ABSENT']}, "
            f"UNCERTAIN {c['UNCERTAIN']}  (TOTAL {total}/32)"
        )
    lines.extend([
        "",
        "Files:",
        "- results.csv: one row per mapped part, including confidence and method",
        "- results.json: predictions, per-image summaries and anchor diagnostics",
        "- summary.csv: compact per-image counts",
        "- visualizations/: matching status-colored stencil-ID overlays on each physical image and CAD image",
        "- evidence/: paired CAD/real crops for each detected fastener anchor",
        "",
        "Interpretation:",
        "- PRESENT means the mapped physical region contains sufficient visual evidence.",
        "- ABSENT is emitted only for a detected repeated-fastener region below the negative-evidence threshold.",
        "- UNCERTAIN means the mask is empty or the image evidence is weak/borderline.",
        "- Inspect evidence crops and overlay images before using the output as final labels.",
    ])
    (output_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summaries
