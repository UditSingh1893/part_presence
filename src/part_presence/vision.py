from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MIN_INSPECTABLE_MASK_PIXELS = 4_000


@dataclass
class Region:
    stencil_id: int
    name: str
    pixel_count: int
    center_x: float | None
    center_y: float | None
    median_x: float | None
    median_y: float | None
    bbox: tuple[int, int, int, int] | None
    largest_component_area: int


@dataclass
class Anchor:
    stencil_id: int
    name: str
    center_x: float
    center_y: float
    bbox: tuple[int, int, int, int]
    score: float
    status: str
    confidence: float
    metrics: dict[str, float]


def _largest_component(binary: np.ndarray) -> tuple[int, tuple[int, int, int, int], tuple[float, float]] | None:
    count, _, stats, centroids = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
    if count <= 1:
        return None
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = map(int, stats[index])
    cx, cy = map(float, centroids[index])
    return area, (x, y, w, h), (cx, cy)


_REGION_CACHE: dict[int, tuple[np.ndarray, dict[int, Region]]] = {}

def build_regions(mask: np.ndarray, mapping: list[dict[str, Any]]) -> dict[int, Region]:
    cache_key = id(mask)
    cached = _REGION_CACHE.get(cache_key)
    if cached is not None and cached[0] is mask:
        return cached[1]
    regions: dict[int, Region] = {}
    for part in mapping:
        sid = int(part["StencilValue"])
        ys, xs = np.where(mask == sid)
        if len(xs) == 0:
            regions[sid] = Region(sid, str(part["Name"]), 0, None, None, None, None, None, 0)
            continue
        component = _largest_component(mask == sid)
        assert component is not None
        area, bbox, center = component
        regions[sid] = Region(
            stencil_id=sid,
            name=str(part["Name"]),
            pixel_count=int(len(xs)),
            center_x=float(center[0]),
            center_y=float(center[1]),
            median_x=float(np.median(xs)),
            median_y=float(np.median(ys)),
            bbox=bbox,
            largest_component_area=area,
        )
    _REGION_CACHE[cache_key] = (mask, regions)
    return regions


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _crop_metrics(gray: np.ndarray, bbox: tuple[int, int, int, int], inner_fraction: float = 0.22) -> dict[str, float]:
    x, y, w, h = bbox
    cx, cy = x + w / 2.0, y + h / 2.0
    half_w = max(8, int(w * inner_fraction))
    half_h = max(8, int(h * inner_fraction))
    x0, x1 = max(0, int(cx - half_w)), min(gray.shape[1], int(cx + half_w + 1))
    y0, y1 = max(0, int(cy - half_h)), min(gray.shape[0], int(cy + half_h + 1))
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return {"gray_std": 0.0, "edge_density": 0.0, "mean_gradient": 0.0, "score": 0.0}

    edges = cv2.Canny(crop, 30, 100)
    gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
    gradient = float(np.mean(cv2.magnitude(gx, gy)))
    std = float(np.std(crop))
    edge_density = float(np.mean(edges > 0))

    score = (
        0.40 * _clamp(std / 20.0)
        + 0.35 * _clamp(edge_density / 0.08)
        + 0.25 * _clamp(gradient / 40.0)
    )
    return {
        "gray_std": std,
        "edge_density": edge_density,
        "mean_gradient": gradient,
        "score": float(score),
        "roi_x": float(x0),
        "roi_y": float(y0),
        "roi_width": float(x1 - x0),
        "roi_height": float(y1 - y0),
    }


def _boundary_metrics(gray: np.ndarray, part_mask: np.ndarray) -> dict[str, float]:
    binary = (part_mask > 0).astype(np.uint8)
    if int(binary.sum()) == 0:
        return {"boundary_gradient": 0.0, "boundary_edge_density": 0.0, "score": 0.0}
    eroded = cv2.erode(binary, np.ones((5, 5), np.uint8), iterations=1)
    boundary = (binary > 0) & (eroded == 0)
    if not np.any(boundary):
        return {"boundary_gradient": 0.0, "boundary_edge_density": 0.0, "score": 0.0}
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)
    edges = cv2.Canny(gray, 30, 100) > 0
    mean_gradient = float(gradient[boundary].mean())
    edge_density = float(edges[boundary].mean())
    score = 0.40 * _clamp(mean_gradient / 30.0) + 0.60 * _clamp(edge_density / 0.06)
    return {
        "boundary_gradient": mean_gradient,
        "boundary_edge_density": edge_density,
        "score": float(score),
    }


def _anchor_status(score: float) -> tuple[str, float]:
    if score >= 0.65:
        return "PRESENT", float(score)
    if score <= 0.55:
        return "ABSENT", float(1.0 - score)
    return "UNCERTAIN", 0.50


def detect_anchor_family(regions: dict[int, Region]) -> tuple[str, list[Region]]:
    """Find the repeated front fastener family from names + mask components."""
    main_anchors = [
        r for r in regions.values()
        if r.name.lower().startswith("large_washer_") and r.largest_component_area >= 5000 and r.bbox
    ]
    if len(main_anchors) >= 4:
        return "main_washer_fasteners", main_anchors

    tc2_anchors = [
        r for r in regions.values()
        if r.name.lower().startswith("bolts_m8_") and r.largest_component_area >= 8000 and r.bbox
    ]
    if len(tc2_anchors) >= 4:
        return "m8_bolt_fasteners", tc2_anchors
    return "none", []


def _generic_region_evidence(gray: np.ndarray, region: Region, mask: np.ndarray) -> tuple[str, float, dict[str, float], str]:
    """Evaluate a non-anchor part using its own mask footprint in the photo."""
    if region.pixel_count == 0:
        return "NOT_INSPECTABLE", 0.0, {}, "Stencil ID has no pixels in the supplied mask"

    if region.pixel_count >= 100_000:
        boundary = _boundary_metrics(gray, mask == region.stencil_id)
        score = boundary["score"]
        if score >= 0.50:
            status, confidence = "PRESENT", score
        elif score <= 0.15:
            status, confidence = "ABSENT", 1.0 - score
        else:
            status, confidence = "UNCERTAIN", 0.50
        return status, confidence, boundary, "Large-part silhouette/boundary evidence"

    if region.center_x is None or region.center_y is None:
        return "NOT_INSPECTABLE", 0.0, {}, "No usable mask component"

    if region.largest_component_area >= 15 and region.bbox is not None:
        x, y, w, h = region.bbox
        cx, cy = region.center_x, region.center_y
        radius = max(20, min(55, int(min(w, h) * 0.25))) if region.largest_component_area > 1000 else 28
    else:
        cx, cy = region.median_x or region.center_x, region.median_y or region.center_y
        radius = 28
    radius = int(radius)
    bbox = (
        max(0, int(cx - radius)),
        max(0, int(cy - radius)),
        min(gray.shape[1], int(cx + radius + 1)) - max(0, int(cx - radius)),
        min(gray.shape[0], int(cy + radius + 1)) - max(0, int(cy - radius)),
    )
    metrics = _crop_metrics(gray, bbox, inner_fraction=0.50)
    score = metrics["score"]
    if score >= 0.60:
        status, confidence = "PRESENT", score
        reason = "Local texture/edge evidence detected in the mapped region"
    elif score <= 0.20:
        status, confidence = "ABSENT", 1.0 - score
        reason = "Very weak local texture/edge evidence in the mapped region"
    else:
        status, confidence = "NOT_INSPECTABLE", 0.50
        reason = "Not Inspectable: local region does not provide enough evidence for a decision"
    return status, confidence, metrics, reason


def _hog_descriptor(gray_crop: np.ndarray, grid_size: int = 4, bins: int = 9) -> np.ndarray:
    """Return a normalized, cell-based gradient-orientation descriptor."""
    image = cv2.resize(gray_crop, (64, 64), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    orientation = (np.arctan2(gy, gx) % np.pi) * bins / np.pi
    cell = 64 // grid_size
    features: list[float] = []
    for row in range(grid_size):
        for col in range(grid_size):
            y0, y1 = row * cell, (row + 1) * cell
            x0, x1 = col * cell, (col + 1) * cell
            indices = np.floor(orientation[y0:y1, x0:x1]).astype(np.int32)
            indices = np.clip(indices, 0, bins - 1)
            histogram = np.bincount(
                indices.ravel(), weights=magnitude[y0:y1, x0:x1].ravel(), minlength=bins,
            )
            features.extend(histogram.tolist())
    descriptor = np.asarray(features, dtype=np.float32)
    return descriptor / (float(np.linalg.norm(descriptor)) + 1e-8)


def _zoomed_region_decision(
    region: Region, real_gray: np.ndarray, cad_gray: np.ndarray,
    real_edges: np.ndarray, cad_edges: np.ndarray, stencil_mask: np.ndarray,
) -> tuple[str, float, float | None, dict[str, float], str]:
    """Recheck a mapped object by comparing CAD and real crop shape features."""
    object_pixels = stencil_mask == region.stencil_id
    if not np.any(object_pixels):
        return "NOT_INSPECTABLE", 0.0, None, {}, "No stencil pixels to inspect"

    real_edges = real_edges > 0
    cad_edges = cad_edges > 0
    real_density = float(real_edges[object_pixels].mean())
    cad_density = float(cad_edges[object_pixels].mean())
    metrics = {"zoom_factor": 4.0, "real_mask_edge_density": real_density,
               "cad_mask_edge_density": cad_density}

    if region.bbox is None or region.largest_component_area < 1_000:
        return "NOT_INSPECTABLE", 0.0, None, metrics, "No large enough connected object fragment to inspect"
    x, y, width, height = region.bbox
    pad = max(12, int(max(width, height) * 0.25))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(real_gray.shape[1], x + width + pad), min(real_gray.shape[0], y + height + pad)
    real_crop = real_gray[y0:y1, x0:x1]
    cad_crop = cad_gray[y0:y1, x0:x1]
    if real_crop.size == 0 or cad_crop.size == 0:
        return "NOT_INSPECTABLE", 0.0, None, metrics, "Zoom crop is empty"

    real_descriptor = _hog_descriptor(real_crop)
    cad_descriptor = _hog_descriptor(cad_crop)
    similarity = float(np.dot(real_descriptor, cad_descriptor))
    metrics["shape_similarity"] = similarity
    if region.pixel_count >= 1_000 and similarity <= 0.52:
        status, reason = "ABSENT", "Zoom review: real crop shape differs strongly from the mapped CAD object"
    elif region.pixel_count >= 1_000 and similarity >= 0.62:
        status, reason = "PRESENT", "Zoom review: real crop shape matches the mapped CAD object"
    else:
        status, reason = "NOT_INSPECTABLE", "Zoomed CAD-to-real shape comparison is inconclusive"
    return status, similarity, similarity, metrics, reason


def classify_sample(sample: dict[str, Any], arrays: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    real = arrays["real"]
    mask = arrays["mask"]
    regions = build_regions(mask, sample["mapping"])
    gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
    cad_gray = cv2.cvtColor(arrays["cad"], cv2.COLOR_BGR2GRAY)
    real_edges = cv2.Canny(gray, 30, 100)
    cad_edges = cv2.Canny(cad_gray, 30, 100)
    family, anchor_regions = detect_anchor_family(regions)

    anchor_results: dict[int, Anchor] = {}
    for region in anchor_regions:
        assert region.bbox is not None and region.center_x is not None and region.center_y is not None
        metrics = _crop_metrics(gray, region.bbox, inner_fraction=0.22)
        status, confidence = _anchor_status(metrics["score"])
        anchor_results[region.stencil_id] = Anchor(
            stencil_id=region.stencil_id,
            name=region.name,
            center_x=region.center_x,
            center_y=region.center_y,
            bbox=region.bbox,
            score=metrics["score"],
            status=status,
            confidence=confidence,
            metrics=metrics,
        )

    anchor_centers = list(anchor_results.values())
    rows: list[dict[str, Any]] = []
    for region in regions.values():
        status = "UNCERTAIN"
        confidence = 0.0
        method = "unclassified"
        reason = "Insufficient evidence"
        score: float | None = None
        anchor_id: int | None = None
        metrics: dict[str, float] = {}

        if region.pixel_count == 0:
            status, confidence = "NOT_INSPECTABLE", 0.0
            method = "mask_validation"
            reason = "Not Inspectable: stencil ID has zero pixels in the supplied segmentation mask"
        elif family == "main_washer_fasteners" and anchor_centers and region.stencil_id not in anchor_results:
            nearest = min(
                anchor_centers,
                key=lambda a: float(np.hypot(region.median_x - a.center_x, region.median_y - a.center_y)),
            )
            distance = float(np.hypot(region.median_x - nearest.center_x, region.median_y - nearest.center_y))
            if (
                nearest.status == "UNCERTAIN"
                and distance <= 220.0
                and region.pixel_count >= MIN_INSPECTABLE_MASK_PIXELS
            ):
                anchor_id = nearest.stencil_id
                status, confidence, score = "UNCERTAIN", nearest.confidence, nearest.score
                method = "uncertain_fastener_cluster_member"
                reason = (
                    f"Associated hardware is within {distance:.1f}px of ambiguous fastener "
                    f"stencil {nearest.stencil_id}; the ring remains separately classified"
                )
                metrics = nearest.metrics
            elif region.pixel_count < MIN_INSPECTABLE_MASK_PIXELS:
                status, confidence, score, metrics, reason = _zoomed_region_decision(
                    region, gray, cad_gray, real_edges, cad_edges, mask,
                )
                method = "zoomed_cad_real_shape_comparison"
            else:
                status, confidence, metrics, reason = _generic_region_evidence(gray, region, mask)
                score = metrics.get("score")
                method = "part_region_texture_or_silhouette"
        elif region.pixel_count < MIN_INSPECTABLE_MASK_PIXELS:
            status, confidence, score, metrics, reason = _zoomed_region_decision(
                region, gray, cad_gray, real_edges, cad_edges, mask,
            )
            method = "zoomed_cad_real_shape_comparison"
        elif region.stencil_id in anchor_results:
            anchor = anchor_results[region.stencil_id]
            status = "PRESENT" if anchor.status == "UNCERTAIN" else anchor.status
            confidence = anchor.confidence if anchor.status != "UNCERTAIN" else anchor.score
            score = anchor.score
            method = "fastener_local_texture_edges"
            reason = (
                f"Fastener ROI evidence score={anchor.score:.3f}; "
                f"gray_std={anchor.metrics['gray_std']:.1f}, "
                f"edge_density={anchor.metrics['edge_density']:.3f}, "
                f"mean_gradient={anchor.metrics['mean_gradient']:.1f}"
            )
            metrics = anchor.metrics
        elif family == "main_washer_fasteners" and anchor_centers and region.median_x is not None:
            nearest = min(
                anchor_centers,
                key=lambda a: float(np.hypot(region.median_x - a.center_x, region.median_y - a.center_y)),
            )
            distance = float(np.hypot(region.median_x - nearest.center_x, region.median_y - nearest.center_y))
            if distance <= 220.0:
                anchor_id = nearest.stencil_id
                status = nearest.status
                confidence = nearest.confidence
                score = nearest.score
                method = "nearest_fastener_cluster"
                reason = (
                    f"Associated with CAD fastener stencil {nearest.stencil_id} "
                    f"at {distance:.1f}px; inherited observed fastener status"
                )
                metrics = nearest.metrics
            else:
                status, confidence, metrics, reason = _generic_region_evidence(gray, region, mask)
                score = metrics.get("score")
                method = "part_region_texture_or_silhouette"
        else:
            status, confidence, metrics, reason = _generic_region_evidence(gray, region, mask)
            score = metrics.get("score")
            method = "part_region_texture_or_silhouette"

        x = region.center_x if region.center_x is not None else region.median_x
        y = region.center_y if region.center_y is not None else region.median_y
        if x is None or y is None:
            x = y = None
        rows.append({
            "sample_id": sample["sample_id"],
            "stencil_id": region.stencil_id,
            "part_name": region.name,
            "status": status,
            "confidence": round(float(confidence), 4),
            "evidence_score": None if score is None else round(float(score), 4),
            "mask_pixel_count": region.pixel_count,
            "largest_component_area": region.largest_component_area,
            "center_x": None if x is None else round(float(x), 2),
            "center_y": None if y is None else round(float(y), 2),
            "anchor_stencil_id": anchor_id,
            "method": method,
            "reason": reason,
        })

    row_by_id = {int(row["stencil_id"]): row for row in rows}
    for region in regions.values():
        row = row_by_id[region.stencil_id]
        if row["status"] != "UNCERTAIN" or region.pixel_count == 0:
            continue
        if region.stencil_id in anchor_results:
            continue
        if row["method"] in {
            "zoomed_cad_real_shape_comparison",
            "uncertain_fastener_cluster_member",
        }:
            continue
        status, confidence, score, _, reason = _zoomed_region_decision(
            region, gray, cad_gray, real_edges, cad_edges, mask,
        )
        row["status"] = status
        row["confidence"] = round(float(confidence), 4)
        row["evidence_score"] = None if score is None else round(float(score), 4)
        row["method"] = "zoomed_cad_real_shape_comparison"
        row["reason"] = reason

    summary = {
        "sample_id": sample["sample_id"],
        "image_width": int(real.shape[1]),
        "image_height": int(real.shape[0]),
        "cad_image": str(sample["cad_path"].name),
        "mask_image": str(sample["mask_path"].name),
        "part_count": len(rows),
        "anchor_family": family,
        "alignment": "native pixel coordinates (real/CAD/mask dimensions match)",
        "anchors": [
            {
                "stencil_id": a.stencil_id,
                "part_name": a.name,
                "center_x": round(a.center_x, 2),
                "center_y": round(a.center_y, 2),
                "bbox": list(a.bbox),
                "status": a.status,
                "confidence": round(a.confidence, 4),
                "score": round(a.score, 4),
                **{k: round(float(v), 4) for k, v in a.metrics.items()},
            }
            for a in anchor_centers
        ],
    }
    return rows, summary


def create_visualizations(
    sample: dict[str, Any], arrays: dict[str, Any], rows: list[dict[str, Any]],
    summary: dict[str, Any], output_dir: Path,
) -> None:
    real = arrays["real"].copy()
    cad = arrays["cad"].copy()
    colors = {
        "PRESENT": (45, 170, 65),
        "ABSENT": (40, 40, 220),
        "UNCERTAIN": (0, 180, 230),
    }
    mask = arrays["mask"]
    regions = build_regions(mask, sample["mapping"])
    real_tint = real.copy()
    cad_tint = cad.copy()
    overlays: list[tuple[list[np.ndarray], tuple[int, int], int, tuple[int, int, int]]] = []
    for row in rows:
        if row["status"] == "NOT_INSPECTABLE":
            continue
        sid = int(row["stencil_id"])
        object_mask = (mask == sid).astype(np.uint8)
        if not np.any(object_mask):
            continue
        color = colors[row["status"]]
        real_tint[object_mask > 0] = color
        cad_tint[object_mask > 0] = color
        contours, _ = cv2.findContours(object_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        region = regions[sid]
        assert region.bbox is not None
        x, y, w, h = region.bbox
        label_x = min(max(2, x + w + 6), mask.shape[1] - 80)
        label_y = min(max(20, y + 20), mask.shape[0] - 4)
        overlays.append((contours, (label_x, label_y), sid, color))
    real = cv2.addWeighted(real, 0.92, real_tint, 0.08, 0)
    cad = cv2.addWeighted(cad, 0.92, cad_tint, 0.08, 0)
    for contours, anchor, sid, color in overlays:
        cv2.drawContours(real, contours, -1, color, 3, cv2.LINE_AA)
        cv2.drawContours(cad, contours, -1, color, 3, cv2.LINE_AA)
    row_by_sid = {int(row["stencil_id"]): row for row in rows}
    for contours, anchor, sid, color in overlays:
        row = row_by_sid[sid]
        score_text = "N/A" if row["evidence_score"] is None else f"{float(row['evidence_score']):.2f}"
        cv2.putText(real, score_text, anchor,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(real, score_text, anchor,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
        cv2.putText(cad, str(sid), anchor,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(cad, str(sid), anchor,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)

    relative_stem = Path(sample["sample_id"]).with_suffix("")
    overlay_dir = output_dir / "visualizations" / relative_stem.parent
    overlay_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = overlay_dir / f"{relative_stem.name}_overlay.jpg"
    cv2.imwrite(str(overlay_path), real, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cad_overlay_path = overlay_dir / f"{relative_stem.name}_cad_overlay.jpg"
    cv2.imwrite(str(cad_overlay_path), cad, [cv2.IMWRITE_JPEG_QUALITY, 92])

    evidence_dir = output_dir / "evidence" / relative_stem.parent / relative_stem.name
    evidence_dir.mkdir(parents=True, exist_ok=True)
    for anchor in summary.get("anchors", []):
        x, y, w, h = map(int, anchor["bbox"])
        pad = max(25, int(max(w, h) * 0.28))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(real.shape[1], x + w + pad), min(real.shape[0], y + h + pad)
        real_crop = arrays["real"][y0:y1, x0:x1]
        cad_crop = arrays["cad"][y0:y1, x0:x1]
        if real_crop.size == 0 or cad_crop.size == 0:
            continue
        target_h = 320
        target_w = max(1, int(real_crop.shape[1] * target_h / real_crop.shape[0]))
        real_view = cv2.resize(real_crop, (target_w, target_h))
        cad_view = cv2.resize(cad_crop, (target_w, target_h))
        cv2.putText(real_view, f"REAL | {anchor['status']} | score {anchor['score']:.2f}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, colors[anchor["status"]], 2, cv2.LINE_AA)
        cv2.putText(cad_view, f"CAD | stencil {anchor['stencil_id']}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, colors[anchor["status"]], 2, cv2.LINE_AA)
        sheet = np.hstack([cad_view, real_view])
        cv2.imwrite(
            str(evidence_dir / f"anchor_{anchor['stencil_id']}.jpg"),
            sheet, [cv2.IMWRITE_JPEG_QUALITY, 92],
        )
