"""Frozen Apache-2.0 person/object detector (D-FINE-M COCO) in `online_lvc_pt/infra/` (AGENTS.md §3b.1).

Applied independently to each frame at full resolution, hence strictly causal by construction.
Pre-processing matches `preprocessor_config.json` of `ustc-community/dfine-medium-coco`
(640x640 bilinear resize, rescale 1/255, no ImageNet mean/std normalization) in pure torch so
Kaggle extraction and local live inference share identical preprocessing.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from online_lvc_pt.infra.provenance import ModelProvenance

DFINE_M_COCO = ModelProvenance(
    name="ustc-community/dfine-medium-coco",
    source="https://huggingface.co/ustc-community/dfine-medium-coco",
    revision="4ab9f5e466432f4fcf9a9a023da6aa5ecc9c9829",
    license="Apache-2.0 (https://github.com/Peterande/D-FINE/blob/master/LICENSE)",
    weights_sha256="5a53154fb87af91ad1ca3081599f21423a5681c46b613e15f2ff556837b02634",
    pretrain_data="COCO 2017 object detection (80 classes, person id=0; no MEVA/AVA/ActivityNet)",
)
INPUT_SIZE = 640
PERSON_CLASS_ID = 0

# Surveillance-relevant COCO-80 object IDs grouped into canonical R2/R3 object categories (Apache-2.0 D-FINE-M).
COCO_SURVEILLANCE_OBJECTS: dict[int, tuple[str, str]] = {
    1: ("bicycle", "bicycle"),
    2: ("car", "vehicle"),
    3: ("motorcycle", "vehicle"),
    5: ("bus", "vehicle"),
    7: ("truck", "vehicle"),
    24: ("backpack", "handheld_object"),
    25: ("umbrella", "handheld_object"),
    26: ("handbag", "handheld_object"),
    28: ("suitcase", "handheld_object"),
    39: ("bottle", "handheld_object"),
    41: ("cup", "handheld_object"),
    56: ("chair", "furniture"),
    63: ("laptop", "handheld_object"),
    67: ("cell_phone", "phone"),
    73: ("book", "handheld_object"),
}


def preprocess_detector_frames(
    frames_u8: np.ndarray, size: int = INPUT_SIZE, device: str | torch.device = "cpu"
) -> torch.Tensor:
    """[N, H, W, 3] uint8 RGB -> [N, 3, size, size] float32 in [0, 1] on `device`."""
    x = torch.from_numpy(np.ascontiguousarray(frames_u8)).to(device).permute(0, 3, 1, 2).float() / 255.0
    if x.shape[-2:] != (size, size):
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return x


def _cxcywh_to_xyxy_scaled(boxes_norm: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Normalized [Q, 4] (cx, cy, w, h) in [0, 1] -> pixel [Q, 4] (x1, y1, x2, y2) clamped to image."""
    cx, cy, bw, bh = boxes_norm.unbind(-1)
    x1 = ((cx - 0.5 * bw) * width).clamp_(0.0, float(width))
    y1 = ((cy - 0.5 * bh) * height).clamp_(0.0, float(height))
    x2 = ((cx + 0.5 * bw) * width).clamp_(0.0, float(width))
    y2 = ((cy + 0.5 * bh) * height).clamp_(0.0, float(height))
    return torch.stack([x1, y1, x2, y2], dim=-1)


class FrozenDFinePersonDetector(nn.Module):
    """Frozen D-FINE-M COCO detector returning per-frame person boxes [x1, y1, x2, y2] and scores."""

    def __init__(self, model: nn.Module, provenance: ModelProvenance = DFINE_M_COCO):
        super().__init__()
        self.model = model
        self.provenance = provenance
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> FrozenDFinePersonDetector:
        return super().train(False)

    @torch.no_grad()
    def detect_persons(
        self,
        frames_u8: np.ndarray,
        score_threshold: float = 0.25,
        batch_size: int = 16,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Detect COCO persons on [N, H, W, 3] uint8 RGB -> list of (boxes [K,4] float32, scores [K] float32)."""
        if len(frames_u8) == 0:
            return []
        p = next(self.parameters())
        device, dtype = p.device, p.dtype
        _, height, width, _ = frames_u8.shape
        results: list[tuple[np.ndarray, np.ndarray]] = []
        for i in range(0, len(frames_u8), batch_size):
            batch = frames_u8[i:i + batch_size]
            pix = preprocess_detector_frames(batch, INPUT_SIZE, device=device).to(dtype=dtype)
            out = self.model(pixel_values=pix)
            # D-FINE uses focal-loss sigmoid logits over 80 COCO classes; class 0 is person.
            person_scores = out.logits.float().sigmoid()[..., PERSON_CLASS_ID]  # [B, Q]
            pred_boxes = out.pred_boxes.float()  # [B, Q, 4] normalized cxcywh
            for b in range(len(batch)):
                keep = person_scores[b] >= score_threshold
                if not bool(keep.any()):
                    results.append((np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)))
                    continue
                sc = person_scores[b, keep]
                bx = _cxcywh_to_xyxy_scaled(pred_boxes[b, keep], height, width)
                order = torch.argsort(sc, descending=True)
                results.append((bx[order].cpu().numpy().astype(np.float32), sc[order].cpu().numpy().astype(np.float32)))
        return results

    @torch.no_grad()
    def detect_persons_and_objects(
        self,
        frames_u8: np.ndarray,
        person_threshold: float = 0.25,
        object_threshold: float = 0.25,
        batch_size: int = 16,
    ) -> list[dict[str, Any]]:
        """Detect COCO persons AND surveillance objects in a single forward pass (strictly per-frame causal).

        Returns one dict per frame with:
          - `person_boxes`: `[Kp, 4]` float32 xyxy, `person_scores`: `[Kp]` float32
          - `object_boxes`: `[Ko, 4]` float32 xyxy, `object_scores`: `[Ko]` float32
          - `object_class_ids`: `[Ko]` int64 COCO class IDs, `object_labels`: list[str], `object_groups`: list[str]
        """
        if len(frames_u8) == 0:
            return []
        p = next(self.parameters())
        device, dtype = p.device, p.dtype
        _, height, width, _ = frames_u8.shape
        obj_ids = sorted(COCO_SURVEILLANCE_OBJECTS)
        obj_ids_t = torch.tensor(obj_ids, device=device, dtype=torch.long)
        results: list[dict[str, Any]] = []
        for i in range(0, len(frames_u8), batch_size):
            batch = frames_u8[i:i + batch_size]
            pix = preprocess_detector_frames(batch, INPUT_SIZE, device=device).to(dtype=dtype)
            out = self.model(pixel_values=pix)
            probs = out.logits.float().sigmoid()  # [B, Q, 80]
            pred_boxes = out.pred_boxes.float()  # [B, Q, 4]
            for b in range(len(batch)):
                p_sc = probs[b, :, PERSON_CLASS_ID]
                p_keep = p_sc >= person_threshold
                if bool(p_keep.any()):
                    psc = p_sc[p_keep]
                    pbx = _cxcywh_to_xyxy_scaled(pred_boxes[b, p_keep], height, width)
                    pord = torch.argsort(psc, descending=True)
                    p_boxes_np = pbx[pord].cpu().numpy().astype(np.float32)
                    p_scores_np = psc[pord].cpu().numpy().astype(np.float32)
                else:
                    p_boxes_np = np.zeros((0, 4), dtype=np.float32)
                    p_scores_np = np.zeros((0,), dtype=np.float32)

                sub_probs = probs[b][:, obj_ids_t]  # [Q, M]
                o_sc, o_rel = sub_probs.max(dim=-1)
                o_keep = o_sc >= object_threshold
                if bool(o_keep.any()):
                    osc = o_sc[o_keep]
                    obx = _cxcywh_to_xyxy_scaled(pred_boxes[b, o_keep], height, width)
                    ocls = obj_ids_t[o_rel[o_keep]]
                    oord = torch.argsort(osc, descending=True)
                    o_boxes_np = obx[oord].cpu().numpy().astype(np.float32)
                    o_scores_np = osc[oord].cpu().numpy().astype(np.float32)
                    o_cls_np = ocls[oord].cpu().numpy().astype(np.int64)
                    o_labels = [COCO_SURVEILLANCE_OBJECTS[int(c)][0] for c in o_cls_np]
                    o_groups = [COCO_SURVEILLANCE_OBJECTS[int(c)][1] for c in o_cls_np]
                else:
                    o_boxes_np = np.zeros((0, 4), dtype=np.float32)
                    o_scores_np = np.zeros((0,), dtype=np.float32)
                    o_cls_np = np.zeros((0,), dtype=np.int64)
                    o_labels, o_groups = [], []

                results.append({
                    "person_boxes": p_boxes_np,
                    "person_scores": p_scores_np,
                    "object_boxes": o_boxes_np,
                    "object_scores": o_scores_np,
                    "object_class_ids": o_cls_np,
                    "object_labels": o_labels,
                    "object_groups": o_groups,
                })
        return results

    @torch.no_grad()
    def detect_persons_and_objects_sahi_2x2(
        self,
        frame_rgb: np.ndarray,
        person_threshold: float = 0.25,
        object_threshold: float = 0.30,
        overlap: float = 0.18,
        nms_iou: float = 0.55,
    ) -> dict[str, Any]:
        """Single 5-view batched forward pass: SAHI 2x2 persons + full-frame view-0 COCO surveillance objects.

        Returns the exact same per-frame dict schema as `detect_persons_and_objects(...)[0]`,
        strictly per-frame causal (zero temporal lookahead).
        """
        h, w = frame_rgb.shape[:2]
        tw = round(w * (0.5 + 0.5 * overlap))
        th = round(h * (0.5 + 0.5 * overlap))
        xs = [0, max(0, w - tw)]
        ys = [0, max(0, h - th)]
        views: list[np.ndarray] = [frame_rgb]
        offsets: list[tuple[int, int, int, int]] = [(0, 0, w, h)]
        for y0 in ys:
            for x0 in xs:
                crop = frame_rgb[y0 : y0 + th, x0 : x0 + tw]
                views.append(crop)
                offsets.append((x0, y0, crop.shape[1], crop.shape[0]))

        p = next(self.model.parameters())
        device, dtype = p.device, p.dtype
        obj_ids = sorted(COCO_SURVEILLANCE_OBJECTS)
        obj_ids_t = torch.tensor(obj_ids, device=device, dtype=torch.long)

        pix = torch.cat(
            [preprocess_detector_frames(v[None], INPUT_SIZE, device=device) for v in views],
            dim=0,
        ).to(dtype=dtype)
        out = self.model(pixel_values=pix)
        probs = out.logits.float().sigmoid()  # [5, Q, 80]
        pred_boxes = out.pred_boxes.float()  # [5, Q, 4]

        # 1. Fuse SAHI 2x2 + full-frame person detections across all 5 views via greedy NMS.
        p_probs = probs[:, :, PERSON_CLASS_ID]
        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        for bi, (ox, oy, vw, vh) in enumerate(offsets):
            keep = p_probs[bi] >= person_threshold
            if not bool(keep.any()):
                continue
            bx = _cxcywh_to_xyxy_scaled(pred_boxes[bi, keep], vh, vw).cpu().numpy().astype(np.float32)
            bx[:, [0, 2]] += float(ox)
            bx[:, [1, 3]] += float(oy)
            all_boxes.append(bx)
            all_scores.append(p_probs[bi, keep].cpu().numpy().astype(np.float32))

        if all_boxes:
            boxes = np.concatenate(all_boxes, axis=0)
            scores = np.concatenate(all_scores, axis=0)
            order = np.argsort(-scores)
            kept: list[int] = []
            areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
            for idx in order.tolist():
                b = boxes[idx]
                drop = False
                for k in kept:
                    kb = boxes[k]
                    ix1, iy1 = max(b[0], kb[0]), max(b[1], kb[1])
                    ix2, iy2 = min(b[2], kb[2]), min(b[3], kb[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    union = areas[idx] + areas[k] - inter
                    if union > 0.0 and (inter / union) >= nms_iou:
                        drop = True
                        break
                if not drop:
                    kept.append(idx)
            p_boxes_np = boxes[kept]
            p_scores_np = scores[kept]
        else:
            p_boxes_np = np.zeros((0, 4), dtype=np.float32)
            p_scores_np = np.zeros((0,), dtype=np.float32)

        # 2. Extract COCO surveillance objects from full-frame view 0 (zero extra forward pass).
        sub_probs = probs[0][:, obj_ids_t]  # [Q, M]
        o_sc, o_rel = sub_probs.max(dim=-1)
        o_keep = o_sc >= object_threshold
        if bool(o_keep.any()):
            osc = o_sc[o_keep]
            obx = _cxcywh_to_xyxy_scaled(pred_boxes[0, o_keep], h, w)
            ocls = obj_ids_t[o_rel[o_keep]]
            oord = torch.argsort(osc, descending=True)
            o_boxes_np = obx[oord].cpu().numpy().astype(np.float32)
            o_scores_np = osc[oord].cpu().numpy().astype(np.float32)
            o_cls_np = ocls[oord].cpu().numpy().astype(np.int64)
            o_labels = [COCO_SURVEILLANCE_OBJECTS[int(c)][0] for c in o_cls_np]
            o_groups = [COCO_SURVEILLANCE_OBJECTS[int(c)][1] for c in o_cls_np]
        else:
            o_boxes_np = np.zeros((0, 4), dtype=np.float32)
            o_scores_np = np.zeros((0,), dtype=np.float32)
            o_cls_np = np.zeros((0,), dtype=np.int64)
            o_labels, o_groups = [], []

        return {
            "person_boxes": p_boxes_np,
            "person_scores": p_scores_np,
            "object_boxes": o_boxes_np,
            "object_scores": o_scores_np,
            "object_class_ids": o_cls_np,
            "object_labels": o_labels,
            "object_groups": o_groups,
        }

    @torch.no_grad()
    def detect_persons_and_objects_adaptive_sahi(
        self,
        frame_rgb: np.ndarray,
        active_tiles: Sequence[int] = (0, 1, 2, 3),
        person_threshold: float = 0.25,
        object_threshold: float = 0.30,
        overlap: float = 0.18,
        nms_iou: float = 0.55,
    ) -> dict[str, Any]:
        """Single `(1 + len(active_tiles))`-view batched forward pass for Adaptive SAHI (Approach #4C).

        `active_tiles` selects a subset of quadrant indices `0..3` (`TL, TR, BL, BR`) alongside full-frame view 0.
        When `active_tiles == (0, 1, 2, 3)`, matches `detect_persons_and_objects_sahi_2x2` identically.
        """
        h, w = frame_rgb.shape[:2]
        tw = round(w * (0.5 + 0.5 * overlap))
        th = round(h * (0.5 + 0.5 * overlap))
        xs = [0, max(0, w - tw)]
        ys = [0, max(0, h - th)]
        all_tile_coords = [(x0, y0) for y0 in ys for x0 in xs]  # 0:TL, 1:TR, 2:BL, 3:BR

        views: list[np.ndarray] = [frame_rgb]
        offsets: list[tuple[int, int, int, int]] = [(0, 0, w, h)]
        for ti in active_tiles:
            x0, y0 = all_tile_coords[int(ti)]
            crop = frame_rgb[y0 : y0 + th, x0 : x0 + tw]
            views.append(crop)
            offsets.append((x0, y0, crop.shape[1], crop.shape[0]))

        p = next(self.model.parameters())
        device, dtype = p.device, p.dtype
        obj_ids = sorted(COCO_SURVEILLANCE_OBJECTS)
        obj_ids_t = torch.tensor(obj_ids, device=device, dtype=torch.long)

        pix = torch.cat(
            [preprocess_detector_frames(v[None], INPUT_SIZE, device=device) for v in views],
            dim=0,
        ).to(dtype=dtype)
        out = self.model(pixel_values=pix)
        probs = out.logits.float().sigmoid()
        pred_boxes = out.pred_boxes.float()

        p_probs = probs[:, :, PERSON_CLASS_ID]
        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        for bi, (ox, oy, vw, vh) in enumerate(offsets):
            keep = p_probs[bi] >= person_threshold
            if not bool(keep.any()):
                continue
            bx = _cxcywh_to_xyxy_scaled(pred_boxes[bi, keep], vh, vw).cpu().numpy().astype(np.float32)
            bx[:, [0, 2]] += float(ox)
            bx[:, [1, 3]] += float(oy)
            all_boxes.append(bx)
            all_scores.append(p_probs[bi, keep].cpu().numpy().astype(np.float32))

        if all_boxes:
            boxes = np.concatenate(all_boxes, axis=0)
            scores = np.concatenate(all_scores, axis=0)
            order = np.argsort(-scores)
            kept: list[int] = []
            areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
            for idx in order.tolist():
                b = boxes[idx]
                drop = False
                for k in kept:
                    kb = boxes[k]
                    ix1, iy1 = max(b[0], kb[0]), max(b[1], kb[1])
                    ix2, iy2 = min(b[2], kb[2]), min(b[3], kb[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    union = areas[idx] + areas[k] - inter
                    if union > 0.0 and (inter / union) >= nms_iou:
                        drop = True
                        break
                if not drop:
                    kept.append(idx)
            p_boxes_np = boxes[kept]
            p_scores_np = scores[kept]
        else:
            p_boxes_np = np.zeros((0, 4), dtype=np.float32)
            p_scores_np = np.zeros((0,), dtype=np.float32)

        sub_probs = probs[0][:, obj_ids_t]
        o_sc, o_rel = sub_probs.max(dim=-1)
        o_keep = o_sc >= object_threshold
        if bool(o_keep.any()):
            osc = o_sc[o_keep]
            obx = _cxcywh_to_xyxy_scaled(pred_boxes[0, o_keep], h, w)
            ocls = obj_ids_t[o_rel[o_keep]]
            oord = torch.argsort(osc, descending=True)
            o_boxes_np = obx[oord].cpu().numpy().astype(np.float32)
            o_scores_np = osc[oord].cpu().numpy().astype(np.float32)
            o_cls_np = ocls[oord].cpu().numpy().astype(np.int64)
            o_labels = [COCO_SURVEILLANCE_OBJECTS[int(c)][0] for c in o_cls_np]
            o_groups = [COCO_SURVEILLANCE_OBJECTS[int(c)][1] for c in o_cls_np]
        else:
            o_boxes_np = np.zeros((0, 4), dtype=np.float32)
            o_scores_np = np.zeros((0,), dtype=np.float32)
            o_cls_np = np.zeros((0,), dtype=np.int64)
            o_labels, o_groups = [], []

        return {
            "person_boxes": p_boxes_np,
            "person_scores": p_scores_np,
            "object_boxes": o_boxes_np,
            "object_scores": o_scores_np,
            "object_class_ids": o_cls_np,
            "object_labels": o_labels,
            "object_groups": o_groups,
            "num_views": len(views),
        }

    @torch.no_grad()
    def detect_persons_sahi_2x2(
        self,
        frame_rgb: np.ndarray,
        score_threshold: float = 0.25,
        overlap: float = 0.18,
        nms_iou: float = 0.55,
    ) -> dict[str, np.ndarray]:
        """SAHI 2x2 overlapping tiled + full-frame person detection (boosts small <64px recall on 1080p CCTV)."""
        h, w = frame_rgb.shape[:2]
        tw = round(w * (0.5 + 0.5 * overlap))
        th = round(h * (0.5 + 0.5 * overlap))
        xs = [0, max(0, w - tw)]
        ys = [0, max(0, h - th)]
        views: list[np.ndarray] = [frame_rgb]
        offsets: list[tuple[int, int, int, int]] = [(0, 0, w, h)]
        for y0 in ys:
            for x0 in xs:
                crop = frame_rgb[y0 : y0 + th, x0 : x0 + tw]
                views.append(crop)
                offsets.append((x0, y0, crop.shape[1], crop.shape[0]))

        device = next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype
        pix = torch.cat(
            [preprocess_detector_frames(v[None], INPUT_SIZE, device=device) for v in views],
            dim=0,
        ).to(dtype=dtype)
        out = self.model(pixel_values=pix)
        probs = out.logits.float().sigmoid()[:, :, PERSON_CLASS_ID]
        pred_boxes = out.pred_boxes.float()

        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        for bi, (ox, oy, vw, vh) in enumerate(offsets):
            keep = probs[bi] >= score_threshold
            if not bool(keep.any()):
                continue
            bx = _cxcywh_to_xyxy_scaled(pred_boxes[bi, keep], vh, vw).cpu().numpy().astype(np.float32)
            bx[:, [0, 2]] += float(ox)
            bx[:, [1, 3]] += float(oy)
            all_boxes.append(bx)
            all_scores.append(probs[bi, keep].cpu().numpy().astype(np.float32))

        if not all_boxes:
            return {"boxes": np.zeros((0, 4), dtype=np.float32), "scores": np.zeros((0,), dtype=np.float32)}
        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        order = np.argsort(-scores)
        kept: list[int] = []
        areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
        for idx in order.tolist():
            b = boxes[idx]
            drop = False
            for k in kept:
                kb = boxes[k]
                ix1, iy1 = max(b[0], kb[0]), max(b[1], kb[1])
                ix2, iy2 = min(b[2], kb[2]), min(b[3], kb[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = areas[idx] + areas[k] - inter
                if union > 0.0 and (inter / union) >= nms_iou:
                    drop = True
                    break
            if not drop:
                kept.append(idx)
        return {"boxes": boxes[kept], "scores": scores[kept]}

    @classmethod
    def from_pretrained(
        cls,
        provenance: ModelProvenance = DFINE_M_COCO,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        verify: bool = True,
    ) -> FrozenDFinePersonDetector:
        from huggingface_hub import hf_hub_download
        from transformers import DFineForObjectDetection

        weights = hf_hub_download(provenance.name, "model.safetensors", revision=provenance.revision)
        if verify:
            provenance.verify(Path(weights))
        model = DFineForObjectDetection.from_pretrained(provenance.name, revision=provenance.revision)
        model = model.to(device=device, dtype=dtype)
        return cls(model, provenance)

    def describe(self) -> dict[str, Any]:
        return {
            **self.provenance.as_record(),
            "input_size": INPUT_SIZE,
            "person_class_id": PERSON_CLASS_ID,
            "preprocess": f"bilinear resize {INPUT_SIZE}x{INPUT_SIZE}, rescale 1/255, no normalization",
        }
