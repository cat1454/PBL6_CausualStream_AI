"""Stage 3: End-to-end strictly causal live per-person recognition -> Event Table -> C2 + C1-Person v3 pipeline.

Connects frozen pretrained infrastructure (`online_lvc_pt/infra/`: Apache-2.0 D-FINE-M with optional SAHI 2x2,
clean 0-AGPL CausalByteTracker, MIT CLIP ViT-L/14, Apache-2.0 ViTPose+ Small, Apache-2.0 distilgpt2) with
self-trained causal modules (`R1 v2`, `R2`, `R3`, `R4`, `C2`, and `C1-Person-GPT2 v3`).
Zero VLM on the live path (DE_XUAT_HUONG_A_PRETRAIN.md §0.4). Zero demographic inference (§0.2).
All track state stays strictly in memory during the session.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from online_lvc_pt.c1_arch_loader import load_c1_person_checkpoint
from online_lvc_pt.c1_person_gpt2 import C1PersonGPT2Captioner
from online_lvc_pt.c1_person_model import (
    CLARITY_LABELS,
    COCO_OBJ_LIST,
    encode_coco_nearby_multihot,
)
from online_lvc_pt.c1_person_qwen25 import CausalPersonPrefixLM
from online_lvc_pt.c1_person_scratch import _ScratchPersonBase
from online_lvc_pt.c2_event_captioner import (
    C2Config,
    C2EvidenceCaptionDecoder,
    C2WordTokenizer,
    summarize_interval_from_event_table,
)
from online_lvc_pt.infra.clip_encoder import (
    CLIP_MEAN,
    CLIP_STD,
    INPUT_SIZE,
    FrozenClipImageEncoder,
)
from online_lvc_pt.infra.detector_dfine import FrozenDFinePersonDetector
from online_lvc_pt.infra.pose_vitpose import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    POSE_RAW_DIM,
    FrozenViTPoseEstimator,
    camera_invariant_pose_features,
    preprocess_pose_crop_gpu,
)
from online_lvc_pt.infra.track_identity import TrackIdentityRegistry
from online_lvc_pt.infra.tracker_causal import CausalByteTracker, zone_from_box
from online_lvc_pt.meva_crops import (
    DEFAULT_PAD_RATIO,
    box_iou,
    square_padded_box,
    trajectory_features,
)
from online_lvc_pt.r1_model import R1Config, R1PersonActionHead, apply_temperature
from online_lvc_pt.r2_interaction import (
    R2_INTERACTION_CLASSES,
    R2Config,
    R2ObjectInteractionHead,
    compute_person_object_context,
    pure_distance_interaction_rule,
)
from online_lvc_pt.r3_attributes import (
    PRIVACY_BANNED_TERMS,
    R3_CARRY_ATTRS,
    R3CarryAttributeHead,
    R3CarryConfig,
    extract_upper_clothing_color_from_crop,
)
from online_lvc_pt.r4_state_model import (
    EventTableRow,
    R4Config,
    R4StateBoundaryModel,
    build_r4_step_features,
    decode_r4_online,
    emit_event_table_causal,
)
from online_lvc_pt.scene_memory import (
    SMOOTH_4D_DIM,
    CameraMotionGuard,
    CausalSceneZoneHeatmap,
    SceneMemoryConfig,
    StaticObjectMap,
)
from online_lvc_pt.scene_summary import PersonTrack, summarize_scene

CTX_PAD_RATIO = 1.5  # total square side = 2.5x max(bw, bh) for C1-Person-GPT2 v3 local context
MAX_CONTIGUOUS_TICK_GAP_SEC = 2.0  # Recognition runs at ~1 Hz; gaps > 2.0 s start a new contiguous run
MIN_R4_CHUNK_LEN = 2
DEFAULT_R1_V2_CKPT = Path("output/pt_r1_v2_sahi_pose/r1_v2_dev_winner.pt")
DEFAULT_R1_V3_SCENE4D_CKPT = Path("output/pt_scene_memory_full/r1_v3_scene4d_dev_winner.pt")
DEFAULT_R1_BEST_CKPT = DEFAULT_R1_V3_SCENE4D_CKPT if DEFAULT_R1_V3_SCENE4D_CKPT.is_file() else DEFAULT_R1_V2_CKPT
SCENE_OBJECT_MIN_SCORE, SCENE_OBJECT_MIN_HITS, SCENE_OBJECT_MIN_SHARE = 0.5, 12, 0.3
DEFAULT_R4_V2_CKPT = Path("output/pt_r4_v2/r4_v2_causal_trained.pt")
DEFAULT_C1_REFINED_CKPT = Path("output/pt_c1_refined/kaggle_out/out/A_gru_s42_lr0.5_f1_T2.pt")
DEFAULT_C1_V5_CKPT = Path("output/pt_n4_v5/models/c1_person_v5_distilgpt2_s102.pt")
DEFAULT_C1_PERSON_CKPT = DEFAULT_C1_REFINED_CKPT if DEFAULT_C1_REFINED_CKPT.is_file() else DEFAULT_C1_V5_CKPT
LEGACY_C1_PERSON_V3_CKPT = Path("output/pt_n4_v3/c1_person_gpt2_v3/best.pt")
_PRIVACY_RX = re.compile(
    r"\b(" + "|".join(re.escape(term) for term in sorted(PRIVACY_BANNED_TERMS, key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)
_PRIVACY_NOUN_MAP: dict[str, str] = {
    "man": "person",
    "woman": "person",
    "male": "person",
    "female": "person",
    "boy": "person",
    "girl": "person",
    "gentleman": "person",
    "lady": "person",
    "child": "person",
    "kid": "person",
    "teen": "person",
    "black": "dark",
    "white": "light",
}


def _sync_cuda(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _preprocess_crop_gpu(
    frame_1: torch.Tensor,
    box: tuple[int, int, int, int],
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
) -> torch.Tensor:
    x1, y1, x2, y2 = box
    crop = frame_1[:, :, y1:y2, x1:x2]
    if crop.device.type == "mps":
        crop = crop.cpu()
    h, w = crop.shape[-2:]
    scale = INPUT_SIZE / min(h, w)
    nh, nw = max(INPUT_SIZE, round(h * scale)), max(INPUT_SIZE, round(w * scale))
    resized = F.interpolate(crop, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
    top, left = (nh - INPUT_SIZE) // 2, (nw - INPUT_SIZE) // 2
    return (resized[:, :, top : top + INPUT_SIZE, left : left + INPUT_SIZE].to(mean_t.device) - mean_t) / std_t


def nearby_coco_objects(person_box: list[float], det_out: dict[str, Any], min_score: float = 0.30) -> list[str]:
    """Return nearby COCO surveillance object labels within 1.6x person size or IoU > 0.02."""
    px1, py1, px2, py2 = person_box
    pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
    ph = max(20.0, py2 - py1, px2 - px1)
    hits: list[str] = []
    for ob, ol, osc in zip(det_out["object_boxes"], det_out["object_labels"], det_out["object_scores"]):
        if float(osc) < min_score:
            continue
        ocx, ocy = 0.5 * (float(ob[0]) + float(ob[2])), 0.5 * (float(ob[1]) + float(ob[3]))
        dist = float(np.hypot(ocx - pcx, ocy - pcy)) / ph
        if dist <= 1.6 or box_iou(person_box, ob) > 0.02:
            hits.append(str(ol))
    return hits


def steady_objects(static: StaticObjectMap) -> Counter[str]:
    """Objects that belong to the scene: seen clearly and for long, unlike a motorcycle passing in the street."""
    need = max(SCENE_OBJECT_MIN_HITS, SCENE_OBJECT_MIN_SHARE * static.step)
    return Counter(a.label for a in static.confirmed_anchors() if a.score >= SCENE_OBJECT_MIN_SCORE and a.hits >= need)


def sanitize_privacy_caption(caption: str) -> tuple[str, list[str]]:
    """Detect and neutralize demographic terms while preserving natural clothing/object color words."""
    hits = sorted({m.group(0).lower() for m in _PRIVACY_RX.finditer(caption)})
    if not hits:
        return caption, []

    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0).lower()
        return _PRIVACY_NOUN_MAP.get(tok, "")

    cleaned = " ".join(_PRIVACY_RX.sub(_repl, caption).split()).strip()
    cleaned = re.sub(
        r"\b(a|an)\s+(?=[aeiou])",
        lambda m: "An " if m.group(1)[0].isupper() else "an ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\b(an)\s+(?=[^aeiou\s])",
        lambda m: "A " if m.group(1)[0].isupper() else "a ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+([.,!?])", r"\1", cleaned)
    return cleaned, hits


@dataclass
class _TrackHistory:
    track_id: int
    timestamps: list[float] = field(default_factory=list)
    boxes: list[list[float]] = field(default_factory=list)
    clip_cls: list[np.ndarray] = field(default_factory=list)
    ctx_cls: list[np.ndarray] = field(default_factory=list)
    pose_raw: list[np.ndarray] = field(default_factory=list)
    scene_4d: list[np.ndarray] = field(default_factory=list)
    scene_4d_anchor: tuple[float, float, float] | None = None
    clothing_votes: Counter[str] = field(default_factory=Counter)
    zones: list[str] = field(default_factory=list)
    semantic_zones: list[str] = field(default_factory=list)
    r1_probs: list[np.ndarray] = field(default_factory=list)
    r2_probs: list[np.ndarray] = field(default_factory=list)
    r3_probs: list[np.ndarray] = field(default_factory=list)
    det_valid: list[float] = field(default_factory=list)
    coco_rule_objs: list[str] = field(default_factory=list)
    coco_nearby_counts: Counter[str] = field(default_factory=Counter)
    last_c1_caption: str = ""
    last_c1_clarity: str = "unclear"
    last_c1_tick: int = -999
    c1_history: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class LiveStreamState:
    """In-memory per-camera causal streaming state (zero disk persistence, zero future lookahead)."""

    tracker: CausalByteTracker = field(default_factory=CausalByteTracker)
    identities: TrackIdentityRegistry = field(default_factory=TrackIdentityRegistry)
    histories: dict[int, _TrackHistory] = field(default_factory=dict)
    timings: dict[str, list[float]] = field(
        default_factory=lambda: {
            "det_ms": [],
            "tracker_ms": [],
            "clip_crop_ms": [],
            "pose_ms": [],
            "r123_ms": [],
            "c1_person_ms": [],
            "r4_ms": [],
            "c2_ms": [],
            "scene_mem_ms": [],
        }
    )
    crops_per_tick: list[int] = field(default_factory=list)
    coco_obj_counts: Counter[str] = field(default_factory=Counter)
    motion_guard: CameraMotionGuard = field(default_factory=CameraMotionGuard)
    static_objects: StaticObjectMap = field(default_factory=lambda: StaticObjectMap(SceneMemoryConfig()))
    scene_heatmap: CausalSceneZoneHeatmap = field(default_factory=CausalSceneZoneHeatmap)
    seen_track_births: set[int] = field(default_factory=set)
    prev_active_centers: dict[int, tuple[float, float]] = field(default_factory=dict)
    occlusion_rescued_4a: int = 0
    zone_upgraded_4a: int = 0
    zone_total_4a: int = 0
    det_tick: int = 0
    clip_tick: int = 0
    img_w: int = 0
    img_h: int = 0
    last_ts: float = 0.0
    c1_privacy_sanitized: int = 0
    place: str = ""  # name of the place this camera watches, set by the user
    object_seen: dict[str, list[tuple[float, int]]] = field(default_factory=dict)  # static label -> (second, count) at each rise


def _current_run_start(timestamps: list[float], max_gap_sec: float = MAX_CONTIGUOUS_TICK_GAP_SEC) -> int:
    """Return the first index of the latest contiguous run (adjacent gaps <= `max_gap_sec`)."""
    for i in range(len(timestamps) - 1, 0, -1):
        if timestamps[i] - timestamps[i - 1] > max_gap_sec:
            return i
    return 0


def _contiguous_run_spans(
    timestamps: list[float], max_gap_sec: float = MAX_CONTIGUOUS_TICK_GAP_SEC
) -> list[tuple[int, int]]:
    """Split `timestamps` into `[start, end)` contiguous runs where adjacent gaps <= `max_gap_sec`."""
    n = len(timestamps)
    if n == 0:
        return []
    starts = [0] + [i for i in range(1, n) if timestamps[i] - timestamps[i - 1] > max_gap_sec]
    return list(zip(starts, starts[1:] + [n], strict=True))


def _split_run_chunks(start: int, end: int, max_len: int) -> list[tuple[int, int]]:
    """Split `[start, end)` into consecutive chunks of length <= `max_len`, never leaving a 1-tick tail."""
    chunks: list[tuple[int, int]] = []
    cur = start
    while cur < end:
        rem = end - cur
        if rem <= max_len:
            chunks.append((cur, end))
            break
        step = max_len - 1 if (rem - max_len) == 1 else max_len
        chunks.append((cur, cur + step))
        cur += step
    return chunks


def _left_pad_window(seq: list[np.ndarray], win_len: int = 8) -> np.ndarray:
    """Strictly causal left-pad repeating `seq[0]` when `len(seq) < win_len` (zero future info)."""
    arr = np.stack(seq[-win_len:], axis=0)
    if arr.shape[0] < win_len:
        pad = np.repeat(arr[:1], win_len - arr.shape[0], axis=0)
        arr = np.concatenate([pad, arr], axis=0)
    return arr


def _left_pad_boxes(boxes: list[list[float]], win_len: int = 8) -> list[list[float]]:
    sub = boxes[-win_len:]
    if len(sub) < win_len:
        sub = [sub[0]] * (win_len - len(sub)) + sub
    return sub


VALID_C1_DECODERS = ("hf", "fast_greedy", "fast_beam", "scratch")
# Four beams caption better and cost ~15 ms more on the fast decoder; HF `generate` is too slow for that live.
DEFAULT_C1_BEAMS_FAST = 4
DEFAULT_C1_BEAMS_HF = 2


def validate_c1_decoder(c1_decoder: str) -> str:
    """Validate the C1-Person decoder mode ('hf', 'fast_greedy', 'fast_beam', or 'scratch')."""
    if c1_decoder not in VALID_C1_DECODERS:
        raise ValueError(f"Invalid c1_decoder={c1_decoder!r}; expected one of {VALID_C1_DECODERS}.")
    return c1_decoder


def supports_c1_fast_decoder(model: Any) -> bool:
    """True for the GPT-2 based v5/v6 captioners; Qwen, scratch, and legacy v3/v4 models use their own decoders."""
    from transformers import GPT2LMHeadModel

    return isinstance(model, CausalPersonPrefixLM) and isinstance(model.lm, GPT2LMHeadModel)


def resolve_c1_beams(requested: int | None, model: Any, c1_decoder: str) -> int:
    """Explicit beam count if given, otherwise the default for the decoder this model will actually use."""
    if requested is not None:
        return max(1, int(requested))
    if isinstance(model, _ScratchPersonBase):
        return DEFAULT_C1_BEAMS_FAST
    uses_fast = c1_decoder not in ("hf", "scratch") and supports_c1_fast_decoder(model)
    return DEFAULT_C1_BEAMS_FAST if uses_fast else DEFAULT_C1_BEAMS_HF


def build_c1_fast_decoder(
    model: Any, c1_decoder: str, num_beams: int, *, dtype: torch.dtype, use_cuda_graph: bool
) -> Any | None:
    """Build the static-cache decoder, or None when HF `generate` or scratch beam search must be used."""
    if c1_decoder in ("hf", "scratch") or not supports_c1_fast_decoder(model):
        return None
    from online_lvc_pt.fast_gpt2_decoder import (
        FastBeamGPT2Decoder,
        FastGreedyGPT2Decoder,
    )

    if c1_decoder == "fast_greedy" or num_beams < 2:
        return FastGreedyGPT2Decoder(model.lm, dtype=dtype, use_cuda_graph=use_cuda_graph)
    return FastBeamGPT2Decoder(model.lm, num_beams=num_beams, dtype=dtype, use_cuda_graph=use_cuda_graph)


def c1_needs_context_crop(model: Any) -> bool:
    """Return whether the loaded C1-Person model requires the 2.5x context CLIP crop."""
    if model is None:
        return False
    if isinstance(model, (CausalPersonPrefixLM, _ScratchPersonBase)):
        return bool(getattr(model, "use_ctx", True))
    return True


class LivePerPersonPipeline:
    """Strictly causal live surveillance pipeline.

    Supports:
      - `use_sahi=False` (standard D-FINE-M 640) or `use_sahi=True` (5-view SAHI 2x2 persons + view-0 COCO objects)
      - Apache-2.0 `ViTPose+ Small` (`FrozenViTPoseEstimator`) -> 93-dim camera-invariant causal pose kinematics
      - `R1 v2` (`r1_v2_dev_winner.pt`, 61.35% Top-1 / 48.36% Macro-F1 on MEVA `test_new_camera`, 4-fold ensemble)
        with automatic fallback to legacy `part_a_dir` dual OOF blend when `r1_v2_ckpt=None`
      - `R2`, `R3`, `R4`, `C2` verified evidence-table captioner (0% hallucination)
      - Optional `C1-Person-GPT2 v3 (+ ViTPose)` (`c1_person_ckpt`) for natural per-person open-vocabulary captions
    """

    def __init__(
        self,
        part_a_dir: Path = Path("output/pt_n1_part_a"),
        n2_dir: Path = Path("output/pt_n2"),
        n3_dir: Path = Path("output/pt_n3"),
        stage3_dir: Path = Path("output/pt_stage3"),
        device: str = "cuda",
        max_active_tracks: int = 8,
        use_sahi: bool = False,
        sahi_overlap: float = 0.18,
        sahi_nms_iou: float = 0.55,
        r1_v2_ckpt: Path | None = DEFAULT_R1_BEST_CKPT,
        r1_unknown_thresh: float | None = None,
        r4_ckpt: Path | None = None,
        c1_person_ckpt: Path | None = DEFAULT_C1_PERSON_CKPT,
        c1_person_beams: int | None = None,
        c1_person_every_n_ticks: int = 2,
        c1_no_repeat_ngram: int = 3,
        use_vitpose: bool | None = None,
        use_scene_memory: bool = True,
        verify_provenance: bool = True,
        c1_decoder: str = "fast_beam",
    ) -> None:
        self.c1_decoder = validate_c1_decoder(c1_decoder)
        self.c1_no_repeat_ngram = max(0, int(c1_no_repeat_ngram))
        self.device = device
        self.heads_device = "cpu" if device.startswith("mps") else device
        self.max_active_tracks = max(1, int(max_active_tracks))
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.use_sahi = bool(use_sahi)
        self.sahi_overlap = float(sahi_overlap)
        self.sahi_nms_iou = float(sahi_nms_iou)
        self.c1_person_every_n_ticks = max(1, int(c1_person_every_n_ticks))
        self.use_scene_memory = bool(use_scene_memory)

        # 1. Frozen infrastructure (strictly inside online_lvc_pt/infra/)
        self.detector = FrozenDFinePersonDetector.from_pretrained(
            device=device, dtype=self.dtype, verify=verify_provenance
        )
        self.clip_enc = FrozenClipImageEncoder.from_pretrained(
            device=device, dtype=self.dtype, verify=verify_provenance
        )
        self.mean_t = torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std_t = torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

        # 2. Load locked self-trained R1 (R1 v2/v3 SAHI+ViTPose[+Scene4D] ensemble by default; legacy Part A fallback)
        self.r1_mode = "r1_part_a_legacy"
        self.r1_pose_dim = 0
        self.r1_scene_dim = 0
        self.r1_v2_folds: list[dict[str, Any]] = []
        self.r1_v2_temp = 1.0
        self.r1_app_folds: list[dict[str, Any]] = []
        self.r1_tr_folds: list[dict[str, Any]] = []

        r1_v2_path = Path(r1_v2_ckpt) if r1_v2_ckpt is not None else None
        if r1_v2_path is not None and r1_v2_path.is_file():
            r1_raw = torch.load(r1_v2_path, map_location="cpu", weights_only=False)
            r1_cfg = R1Config(**r1_raw["config"])
            self.r1_scene_dim = int(r1_cfg.scene_dim)
            self.r1_mode = "r1_v3_sahi_pose_scene4d" if self.r1_scene_dim > 0 else "r1_v2_sahi_pose"
            self.r1_pose_dim = int(r1_cfg.pose_dim)
            self.r1_v2_temp = float(r1_raw.get("oof_temperature", 1.0))
            self.action_names = list(r1_raw["classes"])
            self.r1_unknown_thresh = float(r1_unknown_thresh) if r1_unknown_thresh is not None else 0.45
            for f in r1_raw["folds"]:
                m = R1PersonActionHead(r1_cfg).to(self.heads_device).eval()
                m.load_state_dict({k: v.to(self.heads_device) for k, v in f["state_dict"].items()})
                entry: dict[str, Any] = {
                    "model": m,
                    "mean": torch.tensor(np.asarray(f["clip_mean"], dtype=np.float32).reshape(1, 1, -1), device=self.heads_device),
                    "std": torch.tensor(np.asarray(f["clip_std"], dtype=np.float32).reshape(1, 1, -1), device=self.heads_device),
                }
                if self.r1_pose_dim > 0 and f.get("pose_mean") is not None and f.get("pose_std") is not None:
                    entry["pose_mean"] = torch.tensor(
                        np.asarray(f["pose_mean"], dtype=np.float32).reshape(1, 1, -1), device=self.heads_device
                    )
                    entry["pose_std"] = torch.tensor(
                        np.asarray(f["pose_std"], dtype=np.float32).reshape(1, 1, -1), device=self.heads_device
                    )
                self.r1_v2_folds.append(entry)
        else:
            part_a_rep = json.loads((part_a_dir / "N1_PART_A_REPORT.json").read_text(encoding="utf-8"))
            b_info = part_a_rep["variants"]["r1a_dual_oof_blend_det"]
            self.r1_w = float(b_info["blend_weight_oof"])
            self.r1_t_app = float(b_info["app_temp_oof"])
            self.r1_t_tr = float(b_info["traj_temp_oof"])
            self.r1_t_bl = float(b_info["temperature_oof"])
            self.r1_unknown_thresh = (
                float(r1_unknown_thresh)
                if r1_unknown_thresh is not None
                else float(b_info["abstention_oof_selected"]["target_60"]["threshold"])
            )
            self.r1_app_folds, self.action_names = self._load_ensemble(
                part_a_dir / "r1a_app_temporal_causal.pt", R1PersonActionHead, R1Config
            )
            self.r1_tr_folds, _ = self._load_ensemble(
                part_a_dir / "r1a_traj_only_ema.pt", R1PersonActionHead, R1Config
            )

        # 3. Load locked self-trained R2 & R3
        r2_raw = torch.load(n2_dir / "r2_late_gated_det.pt", map_location="cpu", weights_only=False)
        self.r2_temp = float(r2_raw.get("temperature_oof", 1.0))
        self.r2_unknown_thresh = float(r2_raw.get("abstention_target_75", {}).get("threshold", 0.55))
        self.r2_folds, _ = self._load_ensemble(n2_dir / "r2_late_gated_det.pt", R2ObjectInteractionHead, R2Config)

        r3_raw = torch.load(n2_dir / "r3_causal_temporal_det.pt", map_location="cpu", weights_only=False)
        self.r3_thresholds = [float(x) for x in r3_raw["thresholds_oof"]]
        self.r3_folds, _ = self._load_ensemble(n2_dir / "r3_causal_temporal_det.pt", R3CarryAttributeHead, R3CarryConfig)

        # 4. Load self-trained R4 (auto-select R4 v2 matched to R1 v3 OOF when using R1 v3 Scene 4D)
        if r4_ckpt is not None:
            r4_path = Path(r4_ckpt)
        elif self.r1_mode == "r1_v3_sahi_pose_scene4d" and DEFAULT_R4_V2_CKPT.is_file():
            r4_path = DEFAULT_R4_V2_CKPT
        else:
            r4_path = n3_dir / "r4_causal_trained.pt"
        self.r4_ckpt_name = r4_path.name
        r4_raw = torch.load(r4_path, map_location="cpu", weights_only=False)
        self.r4_boundary_thresh = float(r4_raw["boundary_thresh_oof"])
        self.r4_min_dwell = int(r4_raw.get("min_dwell", 4))
        self.r4_cfg = R4Config(**r4_raw["config"])
        self.r4_models = []
        for f in r4_raw["folds"]:
            m = R4StateBoundaryModel(self.r4_cfg).to(self.heads_device).eval()
            m.load_state_dict({k: v.to(self.heads_device) for k, v in f["state_dict"].items()})
            self.r4_models.append(m)

        # 5. Load self-trained C2 verified captioner
        c2_raw = torch.load(stage3_dir / "c2_event_captioner.pt", map_location="cpu", weights_only=False)
        self.c2_tok = C2WordTokenizer(c2_raw["vocab"])
        self.c2_model = C2EvidenceCaptionDecoder(C2Config(**c2_raw["config"])).to(self.heads_device).eval()
        self.c2_model.load_state_dict({k: v.to(self.heads_device) for k, v in c2_raw["state_dict"].items()})

        # 6. Load optional self-trained C1-Person v5 (Stratified 32B-distilled, DistilGPT-2 or Qwen2.5-0.5B)
        #    with automatic backward-compatible support for legacy v3 C1PersonGPT2Captioner checkpoints
        self.c1_person_model: C1PersonGPT2Captioner | CausalPersonPrefixLM | _ScratchPersonBase | None = None
        self.c1_person_ckpt_name: str | None = None
        self.c1_person_arch: str | None = None
        self.c1_person_tok: Any = None
        self.c1_person_stats: dict[str, torch.Tensor | None] = {}
        self.c1_pose_dim = 0
        self.c1_coco_dim = len(COCO_OBJ_LIST)
        c1_path = Path(c1_person_ckpt) if c1_person_ckpt is not None else None
        if c1_path is not None and not c1_path.is_file() and c1_path == DEFAULT_C1_PERSON_CKPT:
            if DEFAULT_C1_V5_CKPT.is_file():
                c1_path = DEFAULT_C1_V5_CKPT
            elif LEGACY_C1_PERSON_V3_CKPT.is_file():
                c1_path = LEGACY_C1_PERSON_V3_CKPT
        if c1_path is not None and c1_path.is_file():
            loaded_c1 = load_c1_person_checkpoint(c1_path, device=self.heads_device, verify_provenance=verify_provenance)
            for p in loaded_c1.model.parameters():
                p.requires_grad_(False)
            self.c1_person_model = loaded_c1.model  # type: ignore[assignment]
            self.c1_person_ckpt_name = loaded_c1.name
            self.c1_person_arch = loaded_c1.arch
            self.c1_person_tok = loaded_c1.tokenizer
            self.c1_person_stats = loaded_c1.norm_stats
            self.c1_pose_dim = loaded_c1.pose_dim
            self.c1_coco_dim = loaded_c1.coco_dim
            if loaded_c1.is_scratch:
                self.c1_decoder = "scratch"
        self.c1_needs_ctx = c1_needs_context_crop(self.c1_person_model)
        self.c1_person_beams = resolve_c1_beams(c1_person_beams, self.c1_person_model, self.c1_decoder)
        # Fast decoders are cached per beam count because `c1_person_beams` may change at runtime.
        self._c1_fast_decoders: dict[int, Any] = {}
        self._fast_c1_decoder()  # capture CUDA graphs now, not on the first live frame

        # 7. Load frozen Apache-2.0 ViTPose+ Small whenever R1 v2 or C1-Person v3 requires pose (or explicitly enabled)
        needs_pose = (self.r1_pose_dim > 0) or (self.c1_pose_dim > 0)
        self.use_vitpose = bool(needs_pose if use_vitpose is None else (use_vitpose or needs_pose))
        self.pose_est: FrozenViTPoseEstimator | None = None
        self.pose_mean_t: torch.Tensor | None = None
        self.pose_std_t: torch.Tensor | None = None
        if self.use_vitpose:
            self.pose_est = FrozenViTPoseEstimator.from_pretrained(
                device=self.heads_device, dtype=torch.float32, verify=verify_provenance
            )
            self.pose_mean_t = torch.tensor(IMAGENET_MEAN, device=self.heads_device, dtype=torch.float32).view(1, 3, 1, 1)
            self.pose_std_t = torch.tensor(IMAGENET_STD, device=self.heads_device, dtype=torch.float32).view(1, 3, 1, 1)

    def describe_config(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "use_sahi": self.use_sahi,
            "sahi_overlap": self.sahi_overlap,
            "sahi_nms_iou": self.sahi_nms_iou,
            "use_vitpose": self.use_vitpose,
            "r1_mode": self.r1_mode,
            "r1_pose_dim": self.r1_pose_dim,
            "r1_scene_dim": self.r1_scene_dim,
            "use_scene_memory": self.use_scene_memory,
            "r1_unknown_thresh": self.r1_unknown_thresh,
            "c1_person_enabled": self.c1_person_model is not None,
            "c1_person_ckpt": self.c1_person_ckpt_name,
            "c1_person_arch": self.c1_person_arch,
            "c1_decoder": (
                "scratch"
                if isinstance(self.c1_person_model, _ScratchPersonBase)
                else (self.c1_decoder if self._fast_c1_decoder() is not None else "hf")
            ),
            "c1_needs_ctx": self.c1_needs_ctx,
            "c1_pose_dim": self.c1_pose_dim,
            "c1_person_beams": self.c1_person_beams,
            "c1_no_repeat_ngram": self.c1_no_repeat_ngram,
            "c1_person_every_n_ticks": self.c1_person_every_n_ticks,
            "max_active_tracks": self.max_active_tracks,
        }

    def _load_ensemble(
        self, path: Path, model_cls: type[torch.nn.Module], cfg_cls: type[Any]
    ) -> tuple[list[dict[str, Any]], list[str]]:
        raw = torch.load(path, map_location="cpu", weights_only=False)
        cfg = cfg_cls(**raw["config"])
        folds = []
        for f in raw["folds"]:
            m = model_cls(cfg).to(self.heads_device).eval()
            m.load_state_dict({k: v.to(self.heads_device) for k, v in f["state_dict"].items()})
            folds.append({
                "model": m,
                "mean": torch.tensor(np.asarray(f["clip_mean"], dtype=np.float32).reshape(1, 1, -1), device=self.heads_device),
                "std": torch.tensor(np.asarray(f["clip_std"], dtype=np.float32).reshape(1, 1, -1), device=self.heads_device),
            })
        return folds, list(raw.get("classes", []))

    def create_stream_state(self) -> LiveStreamState:
        """Create a fresh per-camera causal streaming state."""
        return LiveStreamState()

    def _encode_clip_crops(
        self,
        frame_gpu: torch.Tensor,
        boxes: list[Any],
        img_w: int,
        img_h: int,
        *,
        include_ctx: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Encode tight (and optional 2.5x context) person crops with the frozen CLIP encoder."""
        tight_batch = [
            _preprocess_crop_gpu(
                frame_gpu,
                square_padded_box(box, img_w, img_h, pad_ratio=DEFAULT_PAD_RATIO),
                self.mean_t,
                self.std_t,
            )
            for box in boxes
        ]
        ctx_batch = (
            [
                _preprocess_crop_gpu(
                    frame_gpu,
                    square_padded_box(box, img_w, img_h, pad_ratio=CTX_PAD_RATIO),
                    self.mean_t,
                    self.std_t,
                )
                for box in boxes
            ]
            if include_ctx
            else []
        )
        all_pix = torch.cat(tight_batch + ctx_batch, dim=0).to(dtype=self.dtype)
        cls_all = self.clip_enc.encode(all_pix)["cls"].float().cpu().numpy()
        k = len(boxes)
        return cls_all[:k], (cls_all[k:] if include_ctx else None)

    @torch.no_grad()
    def _infer_r1_r2_r3_batch(
        self, hists: list[_TrackHistory], img_w: int, img_h: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batched strictly causal R1+R2+R3 for all `K` active tracks in one GPU pass (bit-identical to per-track).

        Because every head (and `camera_invariant_pose_features`) is strictly causal, reading `seq_logits[i, last_idx[i]]`
        on a zero-right-padded `[K, 8, ...]` batch is mathematically identical to unbatched inference on `0..last_idx[i]`.
        """
        k = len(hists)
        c_np = np.zeros((k, 8, 1024), dtype=np.float32)
        t_np = np.zeros((k, 8, 8), dtype=np.float32)
        p_raw_np = np.zeros((k, 8, POSE_RAW_DIM), dtype=np.float32)
        sc_np = np.zeros((k, 8, self.r1_scene_dim), dtype=np.float32) if self.r1_scene_dim > 0 else None
        v_np = np.zeros((k, 8), dtype=np.float32)
        last_idx = np.zeros((k,), dtype=np.int64)
        for i, hist in enumerate(hists):
            run_start = _current_run_start(hist.timestamps) if len(hist.timestamps) == len(hist.clip_cls) else 0
            win = min(8, len(hist.clip_cls) - run_start)
            c_np[i, :win] = np.stack(hist.clip_cls[-win:], axis=0)
            t_np[i, :win] = trajectory_features(hist.boxes[-win:], img_w, img_h)
            if self.r1_pose_dim > 0 and hist.pose_raw:
                p_raw_np[i, :win] = np.stack(hist.pose_raw[-win:], axis=0)
            if sc_np is not None and hist.scene_4d:
                sc_np[i, :win] = np.stack(hist.scene_4d[-win:], axis=0)
            v_np[i, :win] = 1.0
            last_idx[i] = win - 1

        c_seq = torch.from_numpy(c_np).to(self.heads_device)
        t_seq = torch.from_numpy(t_np).to(self.heads_device)
        sc_seq = torch.from_numpy(sc_np).to(self.heads_device) if sc_np is not None else None
        v_seq = torch.from_numpy(v_np).to(self.heads_device)
        rows = torch.arange(k, device=self.heads_device)
        cols = torch.from_numpy(last_idx).to(self.heads_device)

        use_amp = self.heads_device.startswith("cuda") and torch.cuda.is_available()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp, cache_enabled=True):
            if self.r1_mode in ("r1_v2_sahi_pose", "r1_v3_sahi_pose_scene4d"):
                p_kin = (
                    camera_invariant_pose_features(torch.from_numpy(p_raw_np).to(self.heads_device))
                    if self.r1_pose_dim > 0
                    else None
                )
                r1_acc = torch.zeros((k, len(self.action_names)), device=self.heads_device)
                for f in self.r1_v2_folds:
                    c_in = (c_seq - f["mean"]) / f["std"]
                    p_in = None
                    if p_kin is not None:
                        p_in = (p_kin - f["pose_mean"]) / f["pose_std"] if "pose_mean" in f else p_kin
                    lg = f["model"].forward_sequence(
                        c_in, t_seq, p_in, valid_mask=v_seq, scene_seq=sc_seq
                    )["logits"].float()
                    r1_acc += lg[rows, cols]
                r1_p = apply_temperature((r1_acc / len(self.r1_v2_folds)).cpu().numpy(), self.r1_v2_temp)
            else:
                app_acc = torch.zeros((k, len(self.action_names)), device=self.heads_device)
                for f in self.r1_app_folds:
                    lg = f["model"].forward_sequence((c_seq - f["mean"]) / f["std"], None, valid_mask=v_seq)["logits"].float()
                    app_acc += lg[rows, cols]
                app_l = (app_acc / len(self.r1_app_folds)).cpu().numpy()

                tr_acc = torch.zeros((k, len(self.action_names)), device=self.heads_device)
                for f in self.r1_tr_folds:
                    lg = f["model"].forward_sequence(None, t_seq, valid_mask=v_seq)["logits"].float()
                    tr_acc += lg[rows, cols]
                tr_l = (tr_acc / len(self.r1_tr_folds)).cpu().numpy()
                r1_p = apply_temperature((app_l / self.r1_t_app) + self.r1_w * (tr_l / self.r1_t_tr), self.r1_t_bl)

            r2_acc = torch.zeros((k, len(R2_INTERACTION_CLASSES)), device=self.heads_device)
            for f in self.r2_folds:
                lg = f["model"].forward_sequence((c_seq - f["mean"]) / f["std"], t_seq, valid_mask=v_seq)["logits"].float()
                r2_acc += lg[rows, cols]
            r2_p = apply_temperature((r2_acc / len(self.r2_folds)).cpu().numpy(), self.r2_temp)

            r3_acc = torch.zeros((k, len(R3_CARRY_ATTRS)), device=self.heads_device)
            for f in self.r3_folds:
                lg = f["model"].forward_sequence((c_seq - f["mean"]) / f["std"])["logits"].float()
                r3_acc += torch.sigmoid(lg[rows, cols])
            r3_p = (r3_acc / len(self.r3_folds)).cpu().numpy()
        return r1_p, r2_p, r3_p

    @torch.no_grad()
    def _fast_c1_decoder(self) -> Any | None:
        """Decoder matching the current `c1_decoder` / `c1_person_beams`; None means HF `generate`."""
        if self.c1_decoder in ("hf", "scratch"):
            return None
        beams = self.c1_person_beams if self.c1_decoder == "fast_beam" else 1
        if beams not in self._c1_fast_decoders:
            self._c1_fast_decoders[beams] = build_c1_fast_decoder(
                self.c1_person_model,
                self.c1_decoder,
                beams,
                dtype=self.dtype,
                use_cuda_graph=self.device.startswith("cuda") and torch.cuda.is_available(),
            )
        return self._c1_fast_decoders[beams]

    def _infer_c1_person_batch(
        self, hists: list[_TrackHistory], img_w: int, img_h: int
    ) -> list[tuple[str, str, int]]:
        """Batched strictly causal `C1-Person-GPT2 v3 (+ ViTPose)` inference across active tracks.

        Returns list of `(caption, clarity_label, n_privacy_sanitized)` aligned with `hists`.
        """
        if self.c1_person_model is None or not hists:
            return []
        k = len(hists)
        tight_np = np.zeros((k, 8, 1024), dtype=np.float32)
        ctx_np = np.zeros((k, 8, 1024), dtype=np.float32)
        traj_np = np.zeros((k, 8, 8), dtype=np.float32)
        pose_raw_np = np.zeros((k, 8, POSE_RAW_DIM), dtype=np.float32)
        coco_np = np.zeros((k, self.c1_coco_dim), dtype=np.float32)

        for i, hist in enumerate(hists):
            run_start = _current_run_start(hist.timestamps) if len(hist.timestamps) == len(hist.clip_cls) else 0
            tight_run = hist.clip_cls[run_start:]
            ctx_run = hist.ctx_cls[run_start:] if len(hist.ctx_cls) == len(hist.clip_cls) else (hist.ctx_cls or tight_run)
            tight_np[i] = _left_pad_window(tight_run, 8)
            ctx_np[i] = _left_pad_window(ctx_run, 8)
            traj_np[i] = trajectory_features(_left_pad_boxes(hist.boxes[run_start:], 8), img_w, img_h)
            if self.c1_pose_dim > 0 and hist.pose_raw:
                pose_run = hist.pose_raw[run_start:] if len(hist.pose_raw) == len(hist.clip_cls) else hist.pose_raw
                pose_raw_np[i] = _left_pad_window(pose_run, 8)
            coco_np[i] = encode_coco_nearby_multihot(list(hist.coco_nearby_counts.keys()))

        st = self.c1_person_stats
        tight_t = (torch.from_numpy(tight_np).to(self.heads_device) - st["tight_mean"]) / st["tight_std"]
        ctx_t = (torch.from_numpy(ctx_np).to(self.heads_device) - st["ctx_mean"]) / st["ctx_std"]
        traj_t = torch.from_numpy(traj_np).to(self.heads_device)
        coco_t = torch.from_numpy(coco_np).to(self.heads_device)

        pose_t: torch.Tensor | None = None
        if self.c1_pose_dim > 0:
            p_kin = camera_invariant_pose_features(torch.from_numpy(pose_raw_np).to(self.heads_device))
            if st.get("pose_mean") is not None and st.get("pose_std") is not None:
                pose_t = (p_kin - st["pose_mean"]) / st["pose_std"]
            else:
                pose_t = p_kin

        use_amp = self.heads_device.startswith("cuda") and torch.cuda.is_available()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp, cache_enabled=True):
            if isinstance(self.c1_person_model, (CausalPersonPrefixLM, _ScratchPersonBase)):
                pref, cl_lg = self.c1_person_model.encode_prefix(tight_t, ctx_t, traj_t, coco_t, pose_t)
            else:
                pref, cl_lg = self.c1_person_model.encode_prefix(tight_t, ctx_t, traj_t, coco_t, pose_seq=pose_t)
            fast_decoder = self._fast_c1_decoder()
            if fast_decoder is not None:
                tok_rows = fast_decoder.decode(
                    pref,
                    eos_token_id=int(self.c1_person_tok.eos_token_id),
                )
                raw_caps = [fast_decoder.postprocess(self.c1_person_tok, row) for row in tok_rows]
            elif isinstance(self.c1_person_model, _ScratchPersonBase):
                raw_caps = self.c1_person_model.generate_captions(
                    pref,
                    self.c1_person_tok,
                    num_beams=self.c1_person_beams,
                    no_repeat_ngram_size=self.c1_no_repeat_ngram,
                )
            else:
                raw_caps = self.c1_person_model.generate_captions(
                    pref,
                    self.c1_person_tok,
                    num_beams=self.c1_person_beams,
                )
        cl_ids = cl_lg.argmax(dim=-1).cpu().tolist()
        out: list[tuple[str, str, int]] = []
        for cap, cid in zip(raw_caps, cl_ids):
            clean_cap, leaks = sanitize_privacy_caption(cap)
            out.append((clean_cap, CLARITY_LABELS[int(cid)], len(leaks)))
        return out

    @torch.no_grad()
    def step_frame(
        self,
        state: LiveStreamState,
        rgb: np.ndarray,
        ts_sec: float,
        run_recognition: bool = True,
        run_c1_person: bool | None = None,
        person_threshold: float = 0.25,
        object_threshold: float = 0.30,
    ) -> dict[str, Any]:
        """Process one full-resolution RGB uint8 frame strictly causally and update `state` in place."""
        img_h, img_w = rgb.shape[:2]
        state.img_h, state.img_w = img_h, img_w
        state.last_ts = float(ts_sec)

        _sync_cuda(self.device)
        t0 = time.perf_counter()
        if self.use_sahi:
            det_out = self.detector.detect_persons_and_objects_sahi_2x2(
                rgb,
                person_threshold=person_threshold,
                object_threshold=object_threshold,
                overlap=self.sahi_overlap,
                nms_iou=self.sahi_nms_iou,
            )
        else:
            det_out = self.detector.detect_persons_and_objects(
                rgb[None],
                person_threshold=person_threshold,
                object_threshold=object_threshold,
                batch_size=1,
            )[0]
        _sync_cuda(self.device)
        det_ms = (time.perf_counter() - t0) * 1000.0
        state.timings["det_ms"].append(det_ms)
        for ol in det_out["object_labels"]:
            state.coco_obj_counts[ol] += 1

        frame_gpu_cache: list[torch.Tensor] = []

        def _get_frame_gpu() -> torch.Tensor:
            if not frame_gpu_cache:
                frame_gpu_cache.append(
                    torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                )
            return frame_gpu_cache[0]

        def _embed_tight(boxes: list[np.ndarray]) -> np.ndarray:
            tight_embs, _ = self._encode_clip_crops(_get_frame_gpu(), boxes, img_w, img_h, include_ctx=False)
            return tight_embs

        t1 = time.perf_counter()
        active = state.tracker.update(det_out["person_boxes"], det_out["person_scores"], ts_sec)
        active = state.identities.assign(active, ts_sec, img_w, img_h, embed_fn=_embed_tight)
        tracker_ms = (time.perf_counter() - t1) * 1000.0
        state.timings["tracker_ms"].append(tracker_ms)

        # Strictly causal Approach #4 Scene-Zone Memory (4A StaticObjectMap + 4D CausalSceneZoneHeatmap + CameraMotionGuard)
        scene_mem_ms = 0.0
        cur_active_centers: dict[int, tuple[float, float]] = {}
        if self.use_scene_memory:
            tsm0 = time.perf_counter()
            if state.motion_guard.update(rgb):
                state.static_objects.reset()
                state.object_seen.clear()
                state.scene_heatmap.reset()
                state.seen_track_births.clear()
                state.prev_active_centers.clear()
            state.static_objects.update(
                det_out["object_boxes"], det_out["object_labels"], det_out["object_scores"]
            )
            for label, n in steady_objects(state.static_objects).items():
                seen = state.object_seen.setdefault(label, [])
                if not seen or n > seen[-1][1]:
                    seen.append((float(ts_sec), n))
            w_inv = 1.0 / max(1.0, float(img_w))
            h_inv = 1.0 / max(1.0, float(img_h))
            for tr in active:
                bx = tr["box_xyxy"]
                cur_active_centers[int(tr["track_id"])] = (
                    float(np.clip(0.5 * (float(bx[0]) + float(bx[2])) * w_inv, 0.0, 1.0)),
                    float(np.clip(0.5 * (float(bx[1]) + float(bx[3])) * h_inv, 0.0, 1.0)),
                )
            # Register disappeared tracks as strictly past death points BEFORE querying active tracks
            for prev_tid, (pcx, pcy) in list(state.prev_active_centers.items()):
                if prev_tid not in cur_active_centers:
                    state.scene_heatmap.update_point_death(pcx, pcy, smooth=True)
            scene_mem_ms += (time.perf_counter() - tsm0) * 1000.0

        clip_crop_ms = 0.0
        pose_ms = 0.0
        r123_ms = 0.0
        c1_person_ms = 0.0
        tick_hists: list[_TrackHistory] = []

        if run_recognition and active:
            chosen = sorted(active, key=lambda r: -r["score"])[: self.max_active_tracks]
            _sync_cuda(self.device)
            tc0 = time.perf_counter()
            frame_gpu = _get_frame_gpu()
            k_ch = len(chosen)
            tight_np, ctx_np = self._encode_clip_crops(
                frame_gpu,
                [tr["box_xyxy"] for tr in chosen],
                img_w,
                img_h,
                include_ctx=self.c1_needs_ctx,
            )
            _sync_cuda(self.device)
            clip_crop_ms = (time.perf_counter() - tc0) * 1000.0
            state.timings["clip_crop_ms"].append(clip_crop_ms)
            state.crops_per_tick.append(k_ch)

            pose_raw_np: np.ndarray | None = None
            if self.pose_est is not None and self.pose_mean_t is not None and self.pose_std_t is not None:
                _sync_cuda(self.device)
                tp0 = time.perf_counter()
                pose_pix = torch.cat(
                    [
                        preprocess_pose_crop_gpu(frame_gpu, tr["box_xyxy"], self.pose_mean_t, self.pose_std_t)
                        for tr in chosen
                    ],
                    dim=0,
                )
                pose_raw_np = self.pose_est.encode_crops(pose_pix).float().cpu().numpy()
                _sync_cuda(self.device)
                pose_ms = (time.perf_counter() - tp0) * 1000.0
                state.timings["pose_ms"].append(pose_ms)

            _sync_cuda(self.device)
            tr0 = time.perf_counter()
            for bi, tr in enumerate(chosen):
                tid = tr["track_id"]
                h = state.histories.setdefault(tid, _TrackHistory(track_id=tid))
                h.timestamps.append(float(ts_sec))
                h.boxes.append([float(x) for x in tr["box_xyxy"]])
                h.clip_cls.append(tight_np[bi])
                if ctx_np is not None:
                    h.ctx_cls.append(ctx_np[bi])
                if pose_raw_np is not None:
                    h.pose_raw.append(pose_raw_np[bi])
                h.det_valid.append(1.0)
                base_zone = zone_from_box(tr["box_xyxy"], img_w, img_h)
                h.zones.append(base_zone)
                cur_near_objs = nearby_coco_objects(tr["box_xyxy"], det_out)
                if self.use_scene_memory:
                    sem_zone, anc_labels = state.static_objects.semantic_zone(tr["box_xyxy"], img_w, img_h)
                    h.semantic_zones.append(sem_zone)
                    state.zone_total_4a += 1
                    if sem_zone != base_zone:
                        state.zone_upgraded_4a += 1
                    # Read smooth 4D odds strictly BEFORE updating heatmap with current tick
                    cx_n, cy_n = cur_active_centers.get(tid, (0.5, 0.5))
                    bo, do, wo, po, conf = state.scene_heatmap.query_smooth_odds(cx_n, cy_n)
                    if h.scene_4d_anchor is None:
                        h.scene_4d_anchor = (bo, do, wo)
                    b0, d0, w0 = h.scene_4d_anchor
                    h.scene_4d.append(
                        np.array([bo, do, wo, po, bo - b0, do - d0, wo - w0, conf], dtype=np.float32)
                    )
                    # Occlusion rescue: add persistent 4A static anchors missed by single-frame view-0
                    cur_set = set(cur_near_objs)
                    for albl in anc_labels:
                        if albl not in cur_set:
                            cur_near_objs.append(albl)
                            state.occlusion_rescued_4a += 1
                else:
                    h.semantic_zones.append(base_zone)
                    h.scene_4d.append(np.zeros((SMOOTH_4D_DIM,), dtype=np.float32))

                x1, y1, x2, y2 = [max(0, round(float(v))) for v in tr["box_xyxy"]]
                col, _ = extract_upper_clothing_color_from_crop(rgb[y1 : max(y1 + 1, y2), x1 : max(x1 + 1, x2)])
                if col != "unknown":
                    h.clothing_votes[col] += 1
                ctx = compute_person_object_context(
                    tr["box_xyxy"], det_out["object_boxes"], det_out["object_scores"], det_out["object_groups"]
                )
                rule_obj, _ = pure_distance_interaction_rule(ctx)
                h.coco_rule_objs.append(rule_obj)
                for lbl in cur_near_objs:
                    h.coco_nearby_counts[lbl] += 1
                tick_hists.append(h)

            r1_b, r2_b, r3_b = self._infer_r1_r2_r3_batch(tick_hists, img_w, img_h)
            for bi, h in enumerate(tick_hists):
                h.r1_probs.append(r1_b[bi])
                h.r2_probs.append(r2_b[bi])
                h.r3_probs.append(r3_b[bi])
                state.identities.observe_embedding(h.track_id, tight_np[bi])
            _sync_cuda(self.device)
            r123_ms = (time.perf_counter() - tr0) * 1000.0
            state.timings["r123_ms"].append(r123_ms)

            # Run C1-Person-GPT2 v3 (+ ViTPose) on due tracks (always on track's first tick, then every N ticks)
            should_run_c1 = (self.c1_person_model is not None) if run_c1_person is None else (
                bool(run_c1_person) and self.c1_person_model is not None
            )
            if should_run_c1:
                due_hists = [
                    h
                    for h in tick_hists
                    if (not h.last_c1_caption) or ((state.clip_tick - h.last_c1_tick) >= self.c1_person_every_n_ticks)
                ]
                if due_hists:
                    _sync_cuda(self.device)
                    tc1 = time.perf_counter()
                    c1_out = self._infer_c1_person_batch(due_hists, img_w, img_h)
                    _sync_cuda(self.device)
                    c1_person_ms = (time.perf_counter() - tc1) * 1000.0
                    state.timings["c1_person_ms"].append(c1_person_ms)
                    for h, (cap, clar, n_san) in zip(due_hists, c1_out):
                        h.last_c1_caption = cap
                        h.last_c1_clarity = clar
                        h.last_c1_tick = state.clip_tick
                        state.c1_privacy_sanitized += n_san
                        h.c1_history.append({
                            "t_sec": round(float(ts_sec), 2),
                            "caption": cap,
                            "clarity": clar,
                        })
            state.clip_tick += 1

        state.det_tick += 1

        # Update 4D birth & dwell strictly AFTER inference on current frame (0 future leakage)
        if self.use_scene_memory:
            tsm1 = time.perf_counter()
            for tid, (cx_n, cy_n) in cur_active_centers.items():
                if tid not in state.seen_track_births:
                    state.seen_track_births.add(tid)
                    state.scene_heatmap.update_point_birth(cx_n, cy_n, smooth=True)
                prev_c = state.prev_active_centers.get(tid)
                spd = float(np.hypot(cx_n - prev_c[0], cy_n - prev_c[1])) if prev_c is not None else 0.0
                state.scene_heatmap.update_point_dwell(cx_n, cy_n, weight=1.0 if spd < 0.015 else 0.25, smooth=True)
            state.prev_active_centers = cur_active_centers
            scene_mem_ms += (time.perf_counter() - tsm1) * 1000.0
            state.timings["scene_mem_ms"].append(scene_mem_ms)

        # Build live per-person snapshot for streaming UI / REST / WS consumers
        persons_snapshot: list[dict[str, Any]] = []
        w_f = max(1.0, float(img_w))
        h_f = max(1.0, float(img_h))
        for tr in active:
            tid = int(tr["track_id"])
            bx = [float(v) for v in tr["box_xyxy"]]
            box_norm = [
                round(bx[0] / w_f, 4),
                round(bx[1] / h_f, 4),
                round(bx[2] / w_f, 4),
                round(bx[3] / h_f, 4),
            ]
            h = state.histories.get(tid)
            r1_act, r1_conf = "unknown", 0.0
            r2_obj, r2_conf = "unknown", 0.0
            r3_carry: list[str] = []
            clothing = "unknown"
            zone = zone_from_box(bx, img_w, img_h)
            sem_zone = (
                state.static_objects.semantic_zone(bx, img_w, img_h)[0] if self.use_scene_memory else zone
            )
            c1_cap = ""
            c1_clar = "unclear"
            coco_near: list[str] = []
            if h is not None:
                if h.r1_probs:
                    p1 = h.r1_probs[-1]
                    idx1 = int(np.argmax(p1))
                    r1_conf = float(p1[idx1])
                    r1_act = self.action_names[idx1] if r1_conf >= self.r1_unknown_thresh else "unknown"
                if h.r2_probs:
                    p2 = h.r2_probs[-1]
                    idx2 = int(np.argmax(p2))
                    r2_conf = float(p2[idx2])
                    r2_obj = R2_INTERACTION_CLASSES[idx2] if r2_conf >= self.r2_unknown_thresh else "unknown"
                if h.r3_probs:
                    p3 = h.r3_probs[-1]
                    r3_carry = [
                        R3_CARRY_ATTRS[j] for j, th in enumerate(self.r3_thresholds) if float(p3[j]) >= th
                    ]
                if h.clothing_votes:
                    clothing = h.clothing_votes.most_common(1)[0][0]
                c1_cap = h.last_c1_caption
                c1_clar = h.last_c1_clarity
                coco_near = [lbl for lbl, _ in h.coco_nearby_counts.most_common(4)]
            persons_snapshot.append({
                "person_id": tid,
                "track_id": tid,
                "first_seen_sec": float(tr["first_seen_sec"]),
                "reacquired": bool(tr["reacquired"]),
                "box_xyxy": [round(v, 1) for v in bx],
                "box": box_norm,
                "score": round(float(tr["score"]), 3),
                "zone": zone,
                "semantic_zone": sem_zone,
                "clothing": clothing,
                "r1_action": r1_act,
                "r1_conf": round(r1_conf, 3),
                "r2_object": r2_obj,
                "r2_conf": round(r2_conf, 3),
                "r3_carry": r3_carry,
                "caption": c1_cap or (
                    f"Person #{tid}: {r1_act.replace('person_', '').replace('_', ' ')}"
                    if r1_act != "unknown"
                    else f"Person #{tid}: activity unclear"
                ),
                "person_caption": c1_cap,
                "person_clarity": c1_clar,
                "coco_nearby": coco_near,
            })

        return {
            "t_sec": round(float(ts_sec), 2),
            "recognized": bool(run_recognition and active),
            "persons": persons_snapshot,
            "n_persons": len(persons_snapshot),
            "roster": state.identities.roster(float(ts_sec)),
            "coco_objects": list(det_out["object_labels"]),
            "timings_ms": {
                "det_ms": round(det_ms, 2),
                "tracker_ms": round(tracker_ms, 2),
                "clip_crop_ms": round(clip_crop_ms, 2),
                "pose_ms": round(pose_ms, 2),
                "r123_ms": round(r123_ms, 2),
                "c1_person_ms": round(c1_person_ms, 2),
            },
        }

    @torch.no_grad()
    def _finalize_track_rows(self, hist: _TrackHistory) -> list[EventTableRow]:
        """Run R4 over a track's causal tick sequence and emit evidence-backed Event Table rows."""
        max_len = int(self.r4_cfg.max_seq_len)
        rows: list[EventTableRow] = []
        for start, end in _contiguous_run_spans(hist.timestamps, MAX_CONTIGUOUS_TICK_GAP_SEC):
            if end - start < MIN_R4_CHUNK_LEN:
                continue
            for c_start, c_end in _split_run_chunks(start, end, max_len):
                rows.extend(self._recognition_segment(hist, slice(c_start, c_end)))
        return rows

    def _recognition_segment(self, hist: _TrackHistory, segment: slice) -> list[EventTableRow]:
        p1 = np.stack(hist.r1_probs[segment], axis=0)
        p2 = np.stack(hist.r2_probs[segment], axis=0)
        p3 = np.stack(hist.r3_probs[segment], axis=0)
        vm = np.array(hist.det_valid[segment], dtype=np.float32)
        obs = torch.from_numpy(build_r4_step_features(p1, p2, p3, vm)[None]).to(self.heads_device)
        st_p = np.mean([F.softmax(m(obs)["state_logits"][0], dim=-1).cpu().numpy() for m in self.r4_models], axis=0)
        bn_p = np.mean([torch.sigmoid(m(obs)["boundary_logits"][0]).cpu().numpy() for m in self.r4_models], axis=0)
        _, bnds = decode_r4_online(
            st_p, bn_p, boundary_thresh=self.r4_boundary_thresh, min_dwell=self.r4_min_dwell, segment_pool=True
        )
        clothing = hist.clothing_votes.most_common(1)[0][0] if hist.clothing_votes else "unknown"
        zone = Counter(hist.zones[segment]).most_common(1)[0][0] if hist.zones else "scene"
        return emit_event_table_causal(
            track_id=hist.track_id,
            timestamps_sec=hist.timestamps[segment],
            r4_state_probs=st_p,
            r4_boundaries=bnds,
            r2_probs=p2,
            r3_probs=p3,
            action_names=self.action_names,
            object_names=list(R2_INTERACTION_CLASSES),
            carry_names=list(R3_CARRY_ATTRS),
            clothing=clothing,
            zone=zone,
            action_unknown_thresh=self.r1_unknown_thresh,
            object_unknown_thresh=self.r2_unknown_thresh,
            carry_thresholds=self.r3_thresholds,
        )

    @staticmethod
    def scene_summary(state: LiveStreamState, start_sec: float, end_sec: float) -> dict[str, Any]:
        """One paragraph that joins what each person did with the scene (rules over C1 captions, strictly causal)."""
        tracks = [PersonTrack(tid, tuple(h.c1_history), tuple(h.timestamps)) for tid, h in sorted(state.histories.items())]
        counts = {label: [n for t, n in seen if t <= end_sec] for label, seen in state.object_seen.items()}
        objects = {label: ns[-1] for label, ns in counts.items() if ns}
        return summarize_scene(tracks, float(start_sec), float(end_sec), place=state.place, objects=objects)

    @torch.no_grad()
    def summarize_window(
        self,
        state: LiveStreamState,
        start_sec: float,
        end_sec: float,
    ) -> dict[str, Any]:
        """Strictly causal verified C2 + C1-Person v3 summary for already-observed window `[start_sec, end_sec]`."""
        win_rows: list[EventTableRow] = []
        highlights: list[str] = []
        for tid in sorted(state.histories):
            hist = state.histories[tid]
            if not hist.timestamps or hist.timestamps[-1] < start_sec or hist.timestamps[0] > end_sec:
                continue
            rows_t = self._finalize_track_rows(hist)
            win_rows.extend(rows_t)
            # Pick latest C1-Person v3 caption emitted inside or overlapping this window
            in_win = [c["caption"] for c in hist.c1_history if start_sec <= float(c["t_sec"]) <= end_sec]
            cap_pick = in_win[-1] if in_win else hist.last_c1_caption
            if cap_pick:
                highlights.append(f"P{tid}: {cap_pick}")

        def _c2_fn(row: EventTableRow) -> str:
            txt, _ = self.c2_model.generate_caption(row, self.c2_tok, verify=True)
            return txt

        summ = summarize_interval_from_event_table(win_rows, float(start_sec), float(end_sec), caption_fn=_c2_fn)
        return {
            **summ,
            "scene_summary": self.scene_summary(state, start_sec, end_sec),
            "c1_highlights": highlights[:4],
            "n_highlights": len(highlights),
        }

    @torch.no_grad()
    def flush_stream(
        self,
        state: LiveStreamState,
        source_name: str = "live_stream",
        det_fps: float = 4.0,
        clip_hz: float = 1.0,
        summary_window_sec: float = 15.0,
    ) -> dict[str, Any]:
        """Finalize R4 + C2 verified Event Table, interval summaries, C1-Person captions & latency profile."""
        all_rows: list[EventTableRow] = []
        person_captions: list[dict[str, Any]] = []
        for tid in sorted(state.histories):
            hist = state.histories[tid]
            _sync_cuda(self.device)
            t4 = time.perf_counter()
            rows_t = self._finalize_track_rows(hist)
            _sync_cuda(self.device)
            if rows_t:
                state.timings["r4_ms"].append((time.perf_counter() - t4) * 1000.0)
                all_rows.extend(rows_t)
            if hist.last_c1_caption:
                person_captions.append({
                    "track_id": tid,
                    "start_sec": round(float(hist.timestamps[0]), 2),
                    "end_sec": round(float(hist.timestamps[-1]), 2),
                    "n_ticks": len(hist.timestamps),
                    "clothing": hist.clothing_votes.most_common(1)[0][0] if hist.clothing_votes else "unknown",
                    "zone": Counter(hist.zones).most_common(1)[0][0] if hist.zones else "scene",
                    "semantic_zone": (
                        Counter(hist.semantic_zones).most_common(1)[0][0]
                        if hist.semantic_zones
                        else (Counter(hist.zones).most_common(1)[0][0] if hist.zones else "scene")
                    ),
                    "caption": hist.last_c1_caption,
                    "clarity": hist.last_c1_clarity,
                    "history": list(hist.c1_history),
                })

        captioned_rows: list[dict[str, Any]] = []
        unsup_total = priv_total = fallback_total = 0
        for r in all_rows:
            _sync_cuda(self.device)
            tc2 = time.perf_counter()
            cap_txt, aud = self.c2_model.generate_caption(r, self.c2_tok, verify=True)
            _sync_cuda(self.device)
            state.timings["c2_ms"].append((time.perf_counter() - tc2) * 1000.0)
            unsup_total += len(aud["unsupported_details"])
            priv_total += len(aud["privacy_violations"])
            fallback_total += int(aud.get("fallback_used", False))
            h = state.histories.get(r.track_id)
            captioned_rows.append({
                "row": r.to_dict(),
                "caption": cap_txt,
                "person_caption_c1_v3": h.last_c1_caption if h is not None else "",
                "faithful": aud["faithful"],
            })

        def _c2_fn(row: EventTableRow) -> str:
            txt, _ = self.c2_model.generate_caption(row, self.c2_tok, verify=True)
            return txt

        summaries: list[dict[str, Any]] = []
        t_cur = 0.0
        end_lim = max(state.last_ts, summary_window_sec)
        while t_cur < end_lim - 0.1:
            t_end = min(t_cur + summary_window_sec, end_lim)
            summaries.append({
                **summarize_interval_from_event_table(all_rows, t_cur, t_end, caption_fn=_c2_fn),
                "scene_summary": self.scene_summary(state, t_cur, t_end),
            })
            t_cur += summary_window_sec

        def _stat(vals: list[float]) -> dict[str, float]:
            if not vals:
                return {"median_ms": 0.0, "p95_ms": 0.0, "n": 0}
            v = vals[1:] if len(vals) >= 3 else vals
            return {
                "median_ms": round(float(np.median(v)), 2),
                "p95_ms": round(float(np.percentile(v, 95)), 2),
                "n": len(vals),
            }

        lat = {k: _stat(v) for k, v in state.timings.items()}
        c1_hz = (clip_hz / float(self.c1_person_every_n_ticks)) if self.c1_person_model is not None else 0.0
        ms_per_video_sec = (
            det_fps * (lat["det_ms"]["median_ms"] + lat["tracker_ms"]["median_ms"] + lat["scene_mem_ms"]["median_ms"])
            + clip_hz * (lat["clip_crop_ms"]["median_ms"] + lat["pose_ms"]["median_ms"] + lat["r123_ms"]["median_ms"])
            + c1_hz * lat["c1_person_ms"]["median_ms"]
            + lat["r4_ms"]["median_ms"]
            + lat["c2_ms"]["median_ms"]
        )
        return {
            "video": source_name,
            "config": self.describe_config(),
            "resolution": [state.img_w, state.img_h],
            "duration_processed_sec": round(state.last_ts, 2),
            "det_fps": det_fps,
            "clip_hz": clip_hz,
            "n_tracks_total": len(state.histories),
            "n_event_rows": len(all_rows),
            "n_unclear_rows": sum(1 for r in all_rows if r.action == "unknown"),
            "mean_crops_per_sec": round(float(np.mean(state.crops_per_tick)), 2) if state.crops_per_tick else 0.0,
            "coco_objects_top5": state.coco_obj_counts.most_common(5),
            "scene_memory": {
                "enabled": self.use_scene_memory,
                "static_anchors_4a": len(state.static_objects.confirmed_anchors()),
                "zone_upgraded_pct_4a": (
                    round(100.0 * state.zone_upgraded_4a / state.zone_total_4a, 2) if state.zone_total_4a > 0 else 0.0
                ),
                "occlusion_rescued_4a": state.occlusion_rescued_4a,
                "heatmap_events_4d": state.scene_heatmap.total_events,
                "camera_motion_resets": state.motion_guard.resets,
            },
            "faithfulness": {
                "unsupported_details_total": unsup_total,
                "privacy_violations_total": priv_total,
                "c1_privacy_sanitized_count": state.c1_privacy_sanitized,
                "c2_fallback_count": fallback_total,
                "verified_faithful_pct": 100.0 if unsup_total == 0 and priv_total == 0 else 0.0,
            },
            "latency": {
                **lat,
                "compute_ms_per_1s_video": round(ms_per_video_sec, 1),
                "realtime_factor": round(ms_per_video_sec / 1000.0, 3),
                "realtime_ok": ms_per_video_sec < 1000.0,
            },
            "person_captions": person_captions,
            "event_table": captioned_rows,
            "interval_summaries": summaries,
        }

    @torch.no_grad()
    def process_video_stream(
        self,
        video_path: Path,
        max_seconds: float = 30.0,
        det_fps: float = 4.0,
        clip_hz: float = 1.0,
        summary_window_sec: float = 15.0,
    ) -> dict[str, Any]:
        """Stream a local video strictly causally and return Event Table, C2 + C1-Person captions, summaries & latency."""
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        step = max(1, round(src_fps / det_fps))
        clip_every_n = max(1, round(det_fps / clip_hz))

        state = self.create_stream_state()
        frame_idx = 0
        try:
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                ts = frame_idx / src_fps
                if ts > max_seconds:
                    break
                if frame_idx % step == 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    run_rec = (state.det_tick % clip_every_n) == 0
                    self.step_frame(state, rgb, ts, run_recognition=run_rec)
                frame_idx += 1
        finally:
            cap.release()

        return self.flush_stream(
            state,
            source_name=video_path.name,
            det_fps=det_fps,
            clip_hz=clip_hz,
            summary_window_sec=summary_window_sec,
        )
