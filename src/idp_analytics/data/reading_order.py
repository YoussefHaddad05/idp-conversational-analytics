"""Deterministic 2D bounding-box normalization and reading-order sorting.

Shared identically across WildReceipt dataset preparation and live PDF/OCR ingestion
so all models observe consistent top-to-bottom, left-to-right token sequences.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple


class SortedDocument(NamedTuple):
    """Reading-order aligned tokens, normalized [0, 1000] bboxes, and optional tags."""

    tokens: list[str]
    bboxes: list[list[int]]
    ner_tags: list[int] | None = None


def _clamp(val: int, low: int, high: int) -> int:
    return max(low, min(high, val))


def normalize_bboxes(
    bboxes: Sequence[Sequence[int | float]],
    image_size: tuple[int, int] | None = None,
    bbox_scale: int = 1000,
    already_normalized: bool = False,
) -> list[list[int]]:
    """Normalize [x0, y0, x1, y1] bounding boxes to [0, bbox_scale] integer space.

    Args:
        bboxes: Raw bounding boxes in pixel coordinates or normalized coordinates.
        image_size: (width, height) of the source page/image in pixels. Required when
            `already_normalized` is False and coordinates are in pixels.
        bbox_scale: Target integer upper bound (default 1000 for LayoutLMv3).
        already_normalized: Set True if boxes are already in [0, bbox_scale].

    Returns:
        List of clamped [x0, y0, x1, y1] integer boxes with x0 <= x1 and y0 <= y1.
    """
    if not bboxes:
        return []

    scale_x = 1.0
    scale_y = 1.0
    if not already_normalized:
        if image_size is not None:
            width, height = image_size
            if width <= 0 or height <= 0:
                raise ValueError(f"Invalid image_size {image_size}; dimensions must be positive.")
            scale_x = bbox_scale / float(width)
            scale_y = bbox_scale / float(height)
        else:
            # If caller did not pass image_size, infer whether scaling is needed
            max_coord = max(max(float(c) for c in box) for box in bboxes if len(box) == 4)
            if max_coord > bbox_scale:
                raise ValueError(
                    "Raw bbox coordinates exceed bbox_scale and image_size was not provided."
                )

    normalized: list[list[int]] = []
    for box in bboxes:
        if len(box) != 4:
            raise ValueError(f"Expected 4 coordinates per bbox, got {box}")
        x0_raw, y0_raw, x1_raw, y1_raw = (float(c) for c in box)
        # Ensure min <= max even if an OCR engine emits slightly inverted bounds
        if x0_raw > x1_raw:
            x0_raw, x1_raw = x1_raw, x0_raw
        if y0_raw > y1_raw:
            y0_raw, y1_raw = y1_raw, y0_raw

        x0 = _clamp(round(x0_raw * scale_x), 0, bbox_scale)
        y0 = _clamp(round(y0_raw * scale_y), 0, bbox_scale)
        x1 = _clamp(round(x1_raw * scale_x), 0, bbox_scale)
        y1 = _clamp(round(y1_raw * scale_y), 0, bbox_scale)
        if x0 > x1:
            x0, x1 = x1, x0
        if y0 > y1:
            y0, y1 = y1, y0
        normalized.append([x0, y0, x1, y1])

    return normalized


def sort_reading_order(
    tokens: Sequence[str],
    bboxes: Sequence[Sequence[int | float]],
    ner_tags: Sequence[int] | None = None,
    line_y_tolerance: int = 12,
    bbox_scale: int = 1000,
    image_size: tuple[int, int] | None = None,
    already_normalized: bool = False,
) -> SortedDocument:
    """Cluster tokens into horizontal lines and sort top-to-bottom, left-to-right.

    Uses a stable tie-breaker on the original token index so tokens sharing the same
    region bounding box preserve their exact relative word order.
    """
    n_tokens = len(tokens)
    if len(bboxes) != n_tokens:
        raise ValueError(f"tokens ({n_tokens}) and bboxes ({len(bboxes)}) length mismatch.")
    if ner_tags is not None and len(ner_tags) != n_tokens:
        raise ValueError(f"tokens ({n_tokens}) and ner_tags ({len(ner_tags)}) length mismatch.")

    if n_tokens == 0:
        return SortedDocument(tokens=[], bboxes=[], ner_tags=[] if ner_tags is not None else None)

    norm_boxes = normalize_bboxes(
        bboxes=bboxes,
        image_size=image_size,
        bbox_scale=bbox_scale,
        already_normalized=already_normalized,
    )

    # Build (y_center, x0, y0, x1, orig_idx, token, box, tag)
    items: list[tuple[float, int, int, int, int, str, list[int], int | None]] = []
    for idx in range(n_tokens):
        box = norm_boxes[idx]
        y_center = 0.5 * (box[1] + box[3])
        tag = int(ner_tags[idx]) if ner_tags is not None else None
        items.append((y_center, box[0], box[1], box[3], idx, str(tokens[idx]), box, tag))

    # First pass: sort vertically by y_center, then horizontally by x0, then original index
    items.sort(key=lambda it: (it[0], it[1], it[4]))

    # Cluster into lines using Y-center tolerance relative to the line's running mean Y-center
    lines: list[list[tuple[float, int, int, int, int, str, list[int], int | None]]] = []
    line_y_sums: list[float] = []
    for item in items:
        y_center = item[0]
        if not lines:
            lines.append([item])
            line_y_sums.append(y_center)
            continue

        current_line = lines[-1]
        mean_y = line_y_sums[-1] / len(current_line)
        if abs(y_center - mean_y) <= line_y_tolerance:
            current_line.append(item)
            line_y_sums[-1] += y_center
        else:
            lines.append([item])
            line_y_sums.append(y_center)

    # Sort lines top-to-bottom, and tokens within each line left-to-right (preserving orig_idx ties)
    line_pairs = [
        (line_y_sums[i] / len(lines[i]), lines[i]) for i in range(len(lines))
    ]
    line_pairs.sort(key=lambda pair: pair[0])

    sorted_tokens: list[str] = []
    sorted_bboxes: list[list[int]] = []
    sorted_tags: list[int] | None = [] if ner_tags is not None else None

    for _, line_items in line_pairs:
        line_items.sort(key=lambda it: (it[1], it[2], it[3], it[4]))
        for it in line_items:
            sorted_tokens.append(it[5])
            sorted_bboxes.append(it[6])
            if sorted_tags is not None and it[7] is not None:
                sorted_tags.append(it[7])

    return SortedDocument(
        tokens=sorted_tokens,
        bboxes=sorted_bboxes,
        ner_tags=sorted_tags,
    )
