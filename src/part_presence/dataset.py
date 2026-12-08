from __future__ import annotations

import json
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class DatasetError(RuntimeError):
    """Raised when the supplied CAD dataset is incomplete or inconsistent."""


def ensure_dataset(project_root: Path) -> Path:
    """Extract the local dataset archive if needed and return its sample root."""
    data_dir = project_root / "data"
    extract_dir = data_dir / "raw"
    expected = extract_dir / "AI_sample_CAD"
    if expected.exists():
        return expected

    archive = data_dir / "AI_sample_CAD.zip"
    if not archive.exists():
        raise DatasetError(f"Dataset archive not found: {archive}")

    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "r") as zf:
        # Do not allow archive members to write outside the extraction directory.
        base = extract_dir.resolve()
        for member in zf.infolist():
            target = (extract_dir / member.filename).resolve()
            if target != base and base not in target.parents:
                raise DatasetError(f"Unsafe path in dataset archive: {member.filename}")
        zf.extractall(extract_dir)

    if not expected.exists():
        raise DatasetError(
            "The archive was extracted, but data/raw/AI_sample_CAD was not found. "
            "Check the archive's internal folder structure."
        )
    return expected


def load_mapping(folder: Path) -> list[dict[str, Any]]:
    json_path = folder / "0000.json"
    if not json_path.exists():
        raise DatasetError(f"Missing part mapping JSON: {json_path}")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise DatasetError(f"Unexpected mapping structure in {json_path}")
    entries = next(iter(payload.values()))
    if not isinstance(entries, list):
        raise DatasetError(f"Mapping entries should be a list in {json_path}")
    for entry in entries:
        if "Name" not in entry or "StencilValue" not in entry:
            raise DatasetError(f"Mapping entry is missing Name/StencilValue in {json_path}")
    return entries


@lru_cache(maxsize=4)
def _decode_stencil_channel_cached(mask_path_text: str, mtime_ns: int) -> np.ndarray:
    mask_path = Path(mask_path_text)
    """Decode the integer stencil-ID channel from the supplied mask.

    The supplied masks are 3-channel BMP files in which one channel carries
    the integer stencil IDs.  The channel with the most distinct values is
    selected, which also allows grayscale masks to be used.
    """
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise DatasetError(f"Could not read mask image: {mask_path}")
    if mask.ndim == 2:
        return mask
    if mask.ndim != 3:
        raise DatasetError(f"Unsupported mask dimensions {mask.shape}: {mask_path}")
    channels = cv2.split(mask)
    _, _, best = max(
        ((len(np.unique(channel)), index, channel) for index, channel in enumerate(channels)),
        key=lambda item: item[0],
    )
    return best


def decode_stencil_channel(mask_path: Path) -> np.ndarray:
    """Cached wrapper for stencil decoding (same mask is reused across views)."""
    path = Path(mask_path).resolve()
    return _decode_stencil_channel_cached(str(path), path.stat().st_mtime_ns)


def iter_samples(dataset_root: Path) -> list[dict[str, Any]]:
    """Return each supplied physical image and its matching CAD/mask mapping."""
    folders = [dataset_root]
    nested = dataset_root / "TestCase2"
    if nested.exists():
        folders.append(nested)

    samples: list[dict[str, Any]] = []
    for folder in folders:
        cad_path = folder / "FG_00.png"
        mask_path = folder / "Mask_00_00.bmp"
        if not cad_path.exists() or not mask_path.exists():
            raise DatasetError(f"Missing CAD image or segmentation mask in {folder}")
        mapping = load_mapping(folder)
        real_images = sorted(folder.glob("BG_*.png"))
        if not real_images:
            raise DatasetError(f"No BG_*.png physical images found in {folder}")
        for image_path in real_images:
            rel = image_path.relative_to(dataset_root.parent).as_posix()
            samples.append({
                "sample_id": rel,
                "folder": folder,
                "image_path": image_path,
                "cad_path": cad_path,
                "mask_path": mask_path,
                "mapping": mapping,
            })
    return samples


def load_sample_arrays(sample: dict[str, Any]) -> dict[str, Any]:
    real = cv2.imread(str(sample["image_path"]), cv2.IMREAD_COLOR)
    cad = cv2.imread(str(sample["cad_path"]), cv2.IMREAD_COLOR)
    mask = decode_stencil_channel(sample["mask_path"])
    if real is None or cad is None:
        raise DatasetError(f"Could not read image pair for {sample['sample_id']}")
    if real.shape[:2] != cad.shape[:2] or real.shape[:2] != mask.shape[:2]:
        raise DatasetError(
            f"Image/CAD/mask dimensions must match for native-coordinate comparison: "
            f"real={real.shape[:2]}, CAD={cad.shape[:2]}, mask={mask.shape[:2]} "
            f"({sample['sample_id']})"
        )
    return {"real": real, "cad": cad, "mask": mask}
