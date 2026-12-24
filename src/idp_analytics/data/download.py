"""Official WildReceipt dataset download, extraction, and raw JSONL parser."""

from __future__ import annotations

import json
import logging
import tarfile
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from idp_analytics.config import DatasetConfig, load_dataset_config, resolve_path

logger = logging.getLogger(__name__)


def download_wildreceipt(
    dataset_config: DatasetConfig | None = None,
    raw_dir: str | Path | None = None,
) -> Path:
    """Download and extract the official OpenMMLab WildReceipt archive idempotently."""
    cfg = dataset_config or load_dataset_config()
    resolved_dir = resolve_path(raw_dir) if raw_dir is not None else resolve_path(cfg.dataset.raw_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)

    required = (
        resolved_dir / cfg.dataset.train_file,
        resolved_dir / cfg.dataset.test_file,
        resolved_dir / cfg.dataset.class_list_file,
    )
    if all(p.is_file() for p in required) and (resolved_dir / "image_files").is_dir():
        return resolved_dir

    tar_path = resolved_dir / "wildreceipt.tar"
    if not tar_path.is_file():
        logger.info("Downloading WildReceipt archive from %s -> %s...", cfg.dataset.archive_url, tar_path)
        urllib.request.urlretrieve(cfg.dataset.archive_url, tar_path)

    logger.info("Extracting %s -> %s...", tar_path, resolved_dir)
    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        non_empty = [m for m in members if m.name]
        has_top = bool(non_empty) and all(
            m.name == "wildreceipt" or m.name.startswith("wildreceipt/") for m in non_empty
        )
        for member in non_empty:
            if has_top:
                if member.name == "wildreceipt":
                    continue
                if member.name.startswith("wildreceipt/"):
                    member.name = member.name[len("wildreceipt/") :]
            try:
                tf.extract(member, resolved_dir, filter="data")
            except TypeError:
                tf.extract(member, resolved_dir)

    return resolved_dir


def collapse_quad_to_bbox(
    box: Sequence[float | int],
    width: int,
    height: int,
) -> list[int]:
    """Collapse an 8-point quad `[x1,y1,...,x4,y4]` or 4-point box into clamped `[x0,y0,x1,y1]`."""
    if len(box) == 8:
        xs = [float(box[i]) for i in (0, 2, 4, 6)]
        ys = [float(box[i]) for i in (1, 3, 5, 7)]
    elif len(box) == 4:
        xs = [float(box[0]), float(box[2])]
        ys = [float(box[1]), float(box[3])]
    else:
        raise ValueError(f"Expected 4 or 8 coordinates per box, got {len(box)}: {box}")

    x0 = max(0, min(int(width), round(min(xs))))
    y0 = max(0, min(int(height), round(min(ys))))
    x1 = max(x0, min(int(width), round(max(xs))))
    y1 = max(y0, min(int(height), round(max(ys))))
    return [x0, y0, x1, y1]


def load_class_list(
    raw_dir: str | Path = "data/raw/wildreceipt",
    class_list_file: str = "class_list.txt",
) -> dict[int, str]:
    """Parse WildReceipt `class_list.txt` into `{class_id: class_name}`."""
    path = resolve_path(raw_dir) / class_list_file
    mapping: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        idx_str, name = stripped.split(maxsplit=1)
        mapping[int(idx_str)] = name.strip()
    return mapping


def parse_wildreceipt_split(
    split_name: str,
    dataset_config: DatasetConfig | None = None,
    raw_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Parse `train.txt` or `test.txt` into cleaned box-level receipt records."""
    cfg = dataset_config or load_dataset_config()
    resolved_dir = (
        resolve_path(raw_dir)
        if raw_dir is not None
        else download_wildreceipt(dataset_config=cfg)
    )
    if split_name == "train":
        txt_file = cfg.dataset.train_file
    elif split_name == "test":
        txt_file = cfg.dataset.test_file
    else:
        raise ValueError(f"split_name must be 'train' or 'test', got {split_name!r}")

    split_path = resolved_dir / txt_file
    drop_tag_ids = {int(t) for t in cfg.preprocessing.drop_tag_ids}
    drop_tokens = {str(t).strip() for t in cfg.preprocessing.drop_tokens}

    records: list[dict[str, Any]] = []
    lines = [ln for ln in split_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for idx, line in enumerate(lines):
        row = json.loads(line)
        rel_image_path = str(row["file_name"]).replace("\\", "/")
        abs_image_path = resolved_dir / rel_image_path
        if not abs_image_path.is_file():
            raise FileNotFoundError(f"Missing WildReceipt image file: {abs_image_path}")

        # Use raw PIL dimensions because WildReceipt box coordinates match un-transposed PIL pixels.
        with Image.open(abs_image_path) as im:
            pil_w, pil_h = int(im.size[0]), int(im.size[1])

        box_texts: list[str] = []
        box_bboxes: list[list[int]] = []
        box_labels: list[int] = []
        for ann in row.get("annotations", []):
            lbl = int(ann["label"])
            text = str(ann.get("text", "")).strip()
            if lbl in drop_tag_ids:
                continue
            if not text or text in drop_tokens:
                continue
            if not text.split():
                continue
            bbox = collapse_quad_to_bbox(ann["box"], width=pil_w, height=pil_h)
            box_texts.append(text)
            box_bboxes.append(bbox)
            box_labels.append(lbl)

        records.append(
            {
                "sample_id": f"{split_name}_{idx:04d}",
                "official_split": split_name,
                "image_path": rel_image_path,
                "width": pil_w,
                "height": pil_h,
                "box_texts": box_texts,
                "box_bboxes": box_bboxes,
                "box_labels": box_labels,
            }
        )

    return records


def load_wildreceipt_dataset(
    dataset_config: DatasetConfig | None = None,
    raw_dir: str | Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Download/load and parse both official WildReceipt splits (`train` and `test`)."""
    cfg = dataset_config or load_dataset_config()
    resolved_dir = (
        resolve_path(raw_dir)
        if raw_dir is not None
        else download_wildreceipt(dataset_config=cfg)
    )
    return {
        "train": parse_wildreceipt_split("train", dataset_config=cfg, raw_dir=resolved_dir),
        "test": parse_wildreceipt_split("test", dataset_config=cfg, raw_dir=resolved_dir),
    }
