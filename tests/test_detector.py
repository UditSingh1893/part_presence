from pathlib import Path
import sys
from collections import Counter
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from part_presence.dataset import ensure_dataset, iter_samples, load_sample_arrays
from part_presence.vision import classify_sample


@lru_cache(maxsize=1)
def _run_all():
    dataset_root = ensure_dataset(ROOT)
    outputs = {}
    for sample in iter_samples(dataset_root):
        rows, meta = classify_sample(sample, load_sample_arrays(sample))
        assert len(rows) == 32
        counts = Counter(r["status"] for r in rows)
        assert sum(counts.values()) == 32
        outputs[sample["sample_id"]] = {r["stencil_id"]: r for r in rows}
    return outputs


def test_detects_missing_upper_right_fastener_in_test_image():
    outputs = _run_all()
    sample = outputs["AI_sample_CAD/BG_00_TestImage.png"]
    # IDs 10 and 24 are the large-washer and hex-nut masks for this repeated
    # fastener; nearby small mapped components are linked by CAD position.
    for stencil_id in (10, 13, 17, 24):
        assert sample[stencil_id]["status"] == "ABSENT"


def test_detects_two_missing_upper_m8_bolts_in_testcase2():
    outputs = _run_all()
    sample = outputs["AI_sample_CAD/TestCase2/BG_00.png"]
    assert sample[30]["status"] == "ABSENT"
    assert sample[31]["status"] == "ABSENT"
    assert sample[28]["status"] == "PRESENT"
    assert sample[29]["status"] == "PRESENT"


def test_zero_pixel_stencil_ids_are_uncertain_not_absent():
    outputs = _run_all()
    main = outputs["AI_sample_CAD/BG_00.png"]
    for stencil_id in (29, 30, 31):
        assert main[stencil_id]["status"] == "UNCERTAIN"
    tc2 = outputs["AI_sample_CAD/TestCase2/BG_00.png"]
    for stencil_id in (1, 3, 6, 10, 12, 13, 18, 20, 26, 27):
        assert tc2[stencil_id]["status"] == "UNCERTAIN"
