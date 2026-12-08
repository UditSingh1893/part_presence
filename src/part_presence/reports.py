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
        for status in ("PRESENT", "ABSENT", "UNCERTAIN", "NOT_INSPECTABLE"):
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
                "Small stencil regions receive a zoomed CAD-to-real shape comparison when inspectable.",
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
        writer.writerow(["sample_id", "PRESENT", "ABSENT", "UNCERTAIN", "NOT_INSPECTABLE", "TOTAL"])
        for sample_id in sorted(summaries):
            c = summaries[sample_id]
            writer.writerow([sample_id, c["PRESENT"], c["ABSENT"], c["UNCERTAIN"], c["NOT_INSPECTABLE"], sum(c.values())])

    lines = [
        "PART PRESENCE DETECTION RESULTS — COMPUTER-VISION PREDICTIONS",
        "=" * 74,
        "Method: mask-coordinate regions + local texture/edge evidence + repeated-fastener grouping.",
        "These results are heuristic predictions and are not certified ground truth.",
        "Small or weak non-empty regions receive zoomed shape review; inconclusive and zero-pixel regions are described as Not Inspectable.",
        "",
    ]
    for sample_id in sorted(summaries):
        c = summaries[sample_id]
        total = sum(c.values())
        lines.append(
            f"{sample_id}: PRESENT {c['PRESENT']}, ABSENT {c['ABSENT']}, "
            f"UNCERTAIN {c['UNCERTAIN']}, NOT INSPECTABLE {c['NOT_INSPECTABLE']}  (TOTAL {total}/32)"
        )
    lines.extend([
        "",
        "Files:",
        "- results.csv: one row per mapped part, including confidence and method",
        "- results.json: predictions, per-image summaries and anchor diagnostics",
        "- summary.csv: compact per-image counts",
        "- visualizations/: status-colored physical score and CAD stencil-ID overlays; Not Inspectable regions are omitted",
        "- evidence/: paired CAD/real crops for repeated-fastener anchors",
        "",
        "Interpretation:",
        "- PRESENT means the mapped physical region contains sufficient visual evidence.",
        "- ABSENT is emitted for supported fastener regions or a small-object CAD-to-real shape mismatch.",
        "- NOT_INSPECTABLE means the mapped region has no usable evidence and is omitted from overlays.",
        "- UNCERTAIN is reserved for borderline evidence that could plausibly support either decision.",
        "- Inspect evidence crops and overlay images before using the output as final labels.",
    ])
    (output_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summaries
