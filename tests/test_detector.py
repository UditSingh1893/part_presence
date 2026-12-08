from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from part_presence.dataset import ensure_dataset, iter_samples, load_sample_arrays
from part_presence.vision import classify_sample


@lru_cache(maxsize=1)
def _run_all():
    outputs = {}
    for sample in iter_samples(ensure_dataset(ROOT)):
        rows, _ = classify_sample(sample, load_sample_arrays(sample))
        outputs[sample["sample_id"]] = rows
    return outputs


def test_each_sample_has_one_result_per_stencil_value():
    for sample in iter_samples(ensure_dataset(ROOT)):
        rows = _run_all()[sample["sample_id"]]
        stencil_values = [int(part["StencilValue"]) for part in sample["mapping"]]
        assert len(rows) == 32
        assert Counter(int(row["stencil_id"]) for row in rows) == Counter(stencil_values)


def test_zero_pixel_stencil_values_are_not_inspectable():
    for sample in iter_samples(ensure_dataset(ROOT)):
        arrays = load_sample_arrays(sample)
        rows = {int(row["stencil_id"]): row for row in _run_all()[sample["sample_id"]]}
        for part in sample["mapping"]:
            stencil_id = int(part["StencilValue"])
            if not (arrays["mask"] == stencil_id).any():
                assert rows[stencil_id]["status"] == "NOT_INSPECTABLE"
                assert "zero pixels" in rows[stencil_id]["reason"].lower()


def test_status_values_are_supported():
    valid_statuses = {"PRESENT", "ABSENT", "UNCERTAIN", "NOT_INSPECTABLE"}
    for rows in _run_all().values():
        assert all(row["status"] in valid_statuses for row in rows)
