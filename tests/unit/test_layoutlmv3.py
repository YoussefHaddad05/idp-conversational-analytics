"""Offline CPU unit tests for LayoutLMv3 helpers, alignment, sliding windows, and I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image
from transformers import LayoutLMv3Config, LayoutLMv3ForTokenClassification

from idp_analytics.data.bio_converter import load_labels_json
from idp_analytics.models.transformers.layoutlmv3 import (
    LayoutLMv3Tagger,
    align_word_labels_to_subwords,
    build_layoutlmv3_optimizer_param_groups,
    clamp_bbox,
    clamp_bboxes,
    compute_layoutlmv3_class_weights,
    load_rgb_image,
    repair_iob2_sequence,
)


class _DummyBatchEncoding(dict):
    """Lightweight dict mimicking HF `BatchFeature` with `.word_ids(batch_index=...)`."""

    def __init__(self, data: dict[str, Any], word_ids_list: list[list[int | None]]) -> None:
        super().__init__(data)
        self._word_ids_list = word_ids_list

    def word_ids(self, batch_index: int = 0) -> list[int | None]:
        return self._word_ids_list[batch_index]


class _DummyLayoutLMv3Processor:
    """Offline dummy processor producing deterministic subword chunks & RGB tensors."""

    def __init__(self, *, vocab_size: int = 128, image_size: int = 32) -> None:
        self.vocab_size = vocab_size
        self.image_size = image_size
        self.cls_id = 0
        self.pad_id = 1
        self.sep_id = 2

    def _split_word(self, word: str) -> list[int]:
        # Split long words cleanly into 2+ deterministic subword token IDs
        pieces = max(1, min(3, (len(word) + 3) // 4))
        base = sum(ord(ch) for ch in word) % (self.vocab_size - 10)
        return [10 + ((base + i) % (self.vocab_size - 10)) for i in range(pieces)]

    def _image_to_tensor(self, image: Image.Image) -> torch.Tensor:
        resized = image.convert("RGB").resize((self.image_size, self.image_size))
        arr = torch.tensor(list(resized.getdata()), dtype=torch.float32)
        return arr.view(self.image_size, self.image_size, 3).permute(2, 0, 1) / 255.0

    def __call__(
        self,
        image: Image.Image,
        tokens: list[str],
        *,
        boxes: list[list[int]],
        max_length: int = 16,
        stride: int = 4,
        truncation: bool = True,
        padding: str = "max_length",
        return_overflowing_tokens: bool = True,
        return_tensors: str = "pt",
    ) -> _DummyBatchEncoding:
        del truncation, padding, return_overflowing_tokens, return_tensors
        flat_ids: list[int] = []
        flat_boxes: list[list[int]] = []
        flat_wids: list[int] = []

        for wid, (tok, box) in enumerate(zip(tokens, boxes, strict=True)):
            sub_ids = self._split_word(tok)
            for sid in sub_ids:
                flat_ids.append(sid)
                flat_boxes.append(box)
                flat_wids.append(wid)

        content_cap = max(2, max_length - 2)
        step = max(1, content_cap - stride)

        chunk_input_ids: list[list[int]] = []
        chunk_attn: list[list[int]] = []
        chunk_boxes: list[list[list[int]]] = []
        chunk_wids: list[list[int | None]] = []

        start = 0
        while True:
            end = min(len(flat_ids), start + content_cap)
            sub_ids = flat_ids[start:end]
            sub_boxes = flat_boxes[start:end]
            sub_wids = flat_wids[start:end]

            seq_ids = [self.cls_id, *sub_ids, self.sep_id]
            seq_boxes = [[0, 0, 0, 0], *sub_boxes, [1000, 1000, 1000, 1000]]
            seq_wids: list[int | None] = [None, *sub_wids, None]
            seq_attn = [1] * len(seq_ids)

            pad_len = max_length - len(seq_ids)
            if pad_len > 0:
                seq_ids.extend([self.pad_id] * pad_len)
                seq_boxes.extend([[0, 0, 0, 0]] * pad_len)
                seq_wids.extend([None] * pad_len)
                seq_attn.extend([0] * pad_len)

            chunk_input_ids.append(seq_ids)
            chunk_attn.append(seq_attn)
            chunk_boxes.append(seq_boxes)
            chunk_wids.append(seq_wids)

            if end >= len(flat_ids):
                break
            start += step

        pv = self._image_to_tensor(image)
        return _DummyBatchEncoding(
            {
                "input_ids": torch.tensor(chunk_input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(chunk_attn, dtype=torch.long),
                "bbox": torch.tensor(chunk_boxes, dtype=torch.long),
                "pixel_values": [pv.clone() for _ in range(len(chunk_input_ids))],
            },
            word_ids_list=chunk_wids,
        )


def _tiny_tagger(*, max_length: int = 12, stride: int = 4) -> LayoutLMv3Tagger:
    labels_cfg = load_labels_json()
    id2label = labels_cfg["id2label"]
    label2id = labels_cfg["label2id"]
    tiny_cfg = LayoutLMv3Config(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        coordinate_size=4,
        shape_size=8,
        input_size=32,
        patch_size=16,
        num_labels=int(labels_cfg["num_labels"]),
        id2label={int(k): str(v) for k, v in id2label.items()},
        label2id={str(k): int(v) for k, v in label2id.items()},
    )
    torch.manual_seed(42)
    hf_model = LayoutLMv3ForTokenClassification(tiny_cfg)
    processor = _DummyLayoutLMv3Processor(vocab_size=128, image_size=32)
    return LayoutLMv3Tagger(
        pretrained_model_name="tiny-offline-layoutlmv3",
        num_labels=int(labels_cfg["num_labels"]),
        id2label=id2label,
        label2id=label2id,
        max_length=max_length,
        stride=stride,
        model=hf_model,
        processor=processor,
    )


@pytest.mark.unit
def test_bbox_clamping_and_rgb_image_loading(tmp_path: Path) -> None:
    assert clamp_bbox([-15, -1, 1200, 1050]) == [0, 0, 1000, 1000]
    assert clamp_bbox([300, 400, 100, 200]) == [100, 200, 300, 400]
    assert clamp_bbox([10.4, 20.6, 50.2, 80.8]) == [10, 21, 50, 81]
    assert clamp_bbox([float("nan"), 0, 10, 10]) == [0, 0, 0, 0]
    assert clamp_bbox(None) == [0, 0, 0, 0]

    aligned_boxes = clamp_bboxes([[-5, 10, 50, 30]], num_tokens=3)
    assert aligned_boxes == [[0, 10, 50, 30], [0, 0, 0, 0], [0, 0, 0, 0]]

    # LA (luminance + alpha) image must convert cleanly to RGB
    img_path = tmp_path / "receipt_la.png"
    Image.new("LA", (32, 32), color=(128, 255)).save(img_path)
    loaded = load_rgb_image(img_path)
    assert loaded.mode == "RGB"
    assert loaded.size == (32, 32)


@pytest.mark.unit
def test_first_subword_label_alignment_and_iob2_repair() -> None:
    word_ids = [None, 0, 0, 1, 2, 2, 2, None, None]
    word_labels = [1, 2, 23]  # B-STORE_NAME, I-STORE_NAME, B-TOTAL
    aligned = align_word_labels_to_subwords(word_ids, word_labels)
    assert aligned == [-100, 1, -100, 2, 23, -100, -100, -100, -100]

    # Overflow chunk continuation guard skips split word at pos 1 if already seen
    overflow_wids = [None, 2, 2, 3, None]
    overflow_aligned = align_word_labels_to_subwords(
        overflow_wids,
        [1, 2, 23, 24],
        seen_words={0, 1, 2},
        chunk_idx=1,
    )
    assert overflow_aligned == [-100, -100, -100, 24, -100]

    assert repair_iob2_sequence(["I-TOTAL", "O", "I-TAX", "B-STORE_NAME", "I-DATE"]) == [
        "B-TOTAL",
        "O",
        "B-TAX",
        "B-STORE_NAME",
        "B-DATE",
    ]


@pytest.mark.unit
def test_layoutlmv3_fit_predict_chunking_and_save_load_roundtrip(tmp_path: Path) -> None:
    tagger = _tiny_tagger(max_length=12, stride=4)
    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    Image.new("RGB", (32, 32), color="white").save(img_a)
    Image.new("LA", (32, 32), color=(200, 255)).save(img_b)

    # Doc 1 exceeds max_length=12 after subword splitting -> verifies sliding-window reconstruction
    tokens_long = ["SAFEWAY", "SUPERMARKET", "INVOICE", "TOTAL", "$42.50", "CASH", "THANKYOU"]
    records = [
        {
            "sample_id": "doc_0",
            "image_path": str(img_a),
            "tokens": ["WALMART", "TAX", "$1.20"],
            "bboxes": [[10, 10, 100, 40], [10, 50, 80, 70], [100, 50, 200, 70]],
            "bio_tags": ["B-STORE_NAME", "O", "B-TAX"],
            "label_ids": [1, 0, 19],
        },
        {
            "sample_id": "doc_1_long",
            "image_path": str(img_b),
            "tokens": tokens_long,
            "bboxes": [[i * 100, 10, i * 100 + 80, 40] for i in range(len(tokens_long))],
            "bio_tags": ["B-STORE_NAME", "I-STORE_NAME", "O", "O", "B-TOTAL", "O", "O"],
            "label_ids": [1, 2, 0, 0, 23, 0, 0],
        },
    ]

    result = tagger.fit(
        train_records=records,
        val_records=records,
        test_records=records,
        split_mode="official",
        batch_size=2,
        grad_accum_steps=1,
        eval_batch_size=2,
        lr=1e-3,
        max_epochs=2,
        min_epochs=2,
        patience=2,
        fp16=False,
        device="cpu",
        checkpoint_dir=tmp_path / "ckpts",
        metrics_dir=tmp_path / "metrics",
    )

    ckpt_dir = Path(result["checkpoint_path"])
    metrics_file = Path(result["metrics_path"])
    assert ckpt_dir.exists()
    assert metrics_file.exists()
    assert result["test_metrics"]["model_name"] == "layoutlmv3"
    assert result["test_metrics"]["num_docs"] == 2
    assert result["test_metrics"]["param_count"] > 0

    preds_before = tagger.predict(
        [r["tokens"] for r in records],
        bboxes=[r["bboxes"] for r in records],
        image_paths=[r["image_path"] for r in records],
        device="cpu",
    )
    assert [len(p) for p in preds_before] == [len(r["tokens"]) for r in records]
    for seq in preds_before:
        assert seq == repair_iob2_sequence(seq)

    # Roundtrip save_pretrained / load parity
    reloaded = LayoutLMv3Tagger.load(
        ckpt_dir,
        device="cpu",
        processor=tagger.processor,
    )
    preds_after = reloaded.predict(
        [r["tokens"] for r in records],
        bboxes=[r["bboxes"] for r in records],
        image_paths=[r["image_path"] for r in records],
        device="cpu",
    )
    assert preds_after == preds_before


@pytest.mark.unit
def test_layoutlmv3_v2_param_groups_class_weights_and_ema_roundtrip(tmp_path: Path) -> None:
    tagger = _tiny_tagger(max_length=12, stride=4)
    tagger.head_lr_multiplier = 5.0
    tagger.lr_scheduler = "cosine"
    tagger.label_smoothing = 0.05
    tagger.class_weight_power = 0.35
    tagger.class_weight_max = 2.0
    tagger.ema_decay = 0.995

    # 1. Verify 4 differential optimizer parameter groups and expected LRs / decays
    groups = build_layoutlmv3_optimizer_param_groups(
        tagger.model,
        lr=4e-5,
        weight_decay=0.02,
        head_lr_multiplier=5.0,
    )
    assert len(groups) == 4
    lr_wd_pairs = {(round(g["lr"], 8), round(g["weight_decay"], 4)) for g in groups}
    assert lr_wd_pairs == {
        (round(4e-5, 8), 0.02),
        (round(4e-5, 8), 0.0),
        (round(2e-4, 8), 0.02),
        (round(2e-4, 8), 0.0),
    }

    # 2. Verify train-only capped class weights ("O"=1.0, rare clipped to [1.0, 2.0], safe on unseen)
    # Counts: O=20, label 1=10, label 3=10, label 21 (rare TIPS)=1; other entity IDs unseen (0)
    fake_labels = [[-100] + [0] * 20 + [1] * 10 + [3] * 10 + [21]]
    cw = compute_layoutlmv3_class_weights(
        fake_labels,
        num_labels=25,
        o_label_id=0,
        power=0.35,
        max_weight=2.0,
    )
    assert cw.dtype == torch.float32
    assert cw.shape == (25,)
    assert cw[0].item() == pytest.approx(1.0)
    assert cw[1].item() == pytest.approx(1.0)
    assert cw[21].item() == pytest.approx(2.0)  # (10 / 1)^0.35 = 2.2387 -> clipped to 2.0
    assert cw[2].item() == pytest.approx(1.0)  # unseen class stays 1.0
    assert torch.isfinite(cw).all()

    # Empty/all-ignored labels must not crash
    empty_cw = compute_layoutlmv3_class_weights([[-100, -100]], num_labels=25, power=0.35)
    assert torch.equal(empty_cw, torch.ones(25, dtype=torch.float32))

    # 3. Verify v2 training step with cosine + label_smoothing + class_weights + EMA + roundtrip
    img_a = tmp_path / "a.png"
    Image.new("RGB", (32, 32), color="white").save(img_a)
    records = [
        {
            "sample_id": "doc_0",
            "image_path": str(img_a),
            "tokens": ["WALMART", "TAX", "$1.20"],
            "bboxes": [[10, 10, 100, 40], [10, 50, 80, 70], [100, 50, 200, 70]],
            "bio_tags": ["B-STORE_NAME", "O", "B-TAX"],
            "label_ids": [1, 0, 19],
        },
        {
            "sample_id": "doc_1",
            "image_path": str(img_a),
            "tokens": ["TIP", "$2.00", "TOTAL", "$10.00"],
            "bboxes": [[10, 10, 80, 30], [100, 10, 180, 30], [10, 50, 80, 70], [100, 50, 190, 70]],
            "bio_tags": ["O", "B-TIPS", "O", "B-TOTAL"],
            "label_ids": [0, 21, 0, 23],
        },
    ]

    result = tagger.fit(
        train_records=records,
        val_records=records,
        test_records=records,
        split_mode="official",
        batch_size=2,
        grad_accum_steps=1,
        eval_batch_size=2,
        lr=4e-5,
        head_lr_multiplier=5.0,
        weight_decay=0.02,
        lr_scheduler="cosine",
        label_smoothing=0.05,
        class_weight_power=0.35,
        class_weight_max=2.0,
        ema_decay=0.995,
        max_epochs=2,
        min_epochs=2,
        patience=2,
        fp16=False,
        device="cpu",
        checkpoint_dir=tmp_path / "ckpts_v2",
        metrics_dir=tmp_path / "metrics_v2",
    )
    ckpt_dir = Path(result["checkpoint_path"])
    assert result["test_metrics"]["num_docs"] == 2

    reloaded = LayoutLMv3Tagger.load(ckpt_dir, device="cpu", processor=tagger.processor)
    assert reloaded.head_lr_multiplier == pytest.approx(5.0)
    assert reloaded.lr_scheduler == "cosine"
    assert reloaded.label_smoothing == pytest.approx(0.05)
    assert reloaded.class_weight_power == pytest.approx(0.35)
    assert reloaded.class_weight_max == pytest.approx(2.0)
    assert reloaded.ema_decay == pytest.approx(0.995)

    preds_before = tagger.predict(
        [r["tokens"] for r in records],
        bboxes=[r["bboxes"] for r in records],
        image_paths=[r["image_path"] for r in records],
        device="cpu",
    )
    preds_after = reloaded.predict(
        [r["tokens"] for r in records],
        bboxes=[r["bboxes"] for r in records],
        image_paths=[r["image_path"] for r in records],
        device="cpu",
    )
    assert preds_after == preds_before
