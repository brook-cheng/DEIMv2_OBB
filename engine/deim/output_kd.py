"""Direction-A1 output-level knowledge distillation for DEIMv2-OBB.

The module is a training-only auxiliary attached to ``DEIMCriterion``.  It
distils the final student queries matched to ground truth from a YOLO11-OBB
teacher's best TAL-positive cell for the same ground-truth object:

* classification: soft Bernoulli KL on the ground-truth class only;
* geometry: soft ProbIoU + normalized coordinate L1 on pixel xywhr boxes;
* weight: teacher class/confidence/box-quality gate times a small-object
  soft weight, normalized to mean one over the valid pairs of a batch.

The teacher is loaded lazily on the first active epoch, runs in eval/no_grad
mode in FP32, and is deliberately kept outside the student/criterion module
trees so it never enters an optimizer, EMA, or checkpoint state.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .obb_ops import normalized_xywhr_to_pixel, probiou

__all__ = ["OutputKD", "YOLOOBBTeacher"]


DOTA15_CLASS_NAMES: Tuple[str, ...] = (
    "plane",
    "baseball-diamond",
    "bridge",
    "ground-track-field",
    "small-vehicle",
    "large-vehicle",
    "ship",
    "tennis-court",
    "basketball-court",
    "storage-tank",
    "soccer-ball-field",
    "roundabout",
    "harbor",
    "swimming-pool",
    "helicopter",
    "container-crane",
)

# The student dataset normalizes RGB inputs with the ImageNet statistics.  The
# Ultralytics teacher expects RGB images in [0, 1], so apply the exact inverse.
_STUDENT_MEAN = (0.485, 0.456, 0.406)
_STUDENT_STD = (0.229, 0.224, 0.225)


class YOLOOBBTeacher:
    """Thin inference-only wrapper around an Ultralytics YOLO11-OBB model."""

    def __init__(self, model: torch.nn.Module, names: Sequence[str], tal: Any):
        self.model = model
        self.names = tuple(names)
        self.tal = tal
        self.head = model.model[-1]
        self.stride_list = [float(s) for s in self.head.stride.tolist()]
        self.device = next(model.parameters()).device

    def to(self, device: torch.device) -> "YOLOOBBTeacher":
        self.model.to(device)
        self.device = next(self.model.parameters()).device
        return self

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        self.model.eval()
        out = self.model(images.float())
        raw = out[-1] if isinstance(out, (tuple, list)) else out
        if isinstance(raw, dict) and "one2many" in raw:
            raw = raw["one2many"]
        if not isinstance(raw, dict) or "boxes" not in raw or "angle" not in raw:
            raise RuntimeError(
                "Expected raw YOLO OBB prediction dict with boxes/scores/angle/feats; "
                f"got {type(raw)}"
            )

        boxes_raw = raw["boxes"]  # [m, 4 * reg_max, N]
        scores_raw = raw["scores"]  # [m, nc, N]
        angle_raw = raw["angle"]  # [m, 1, N], physical angle [-pi/4, 3pi/4)
        feats = raw["feats"]
        if not isinstance(feats, (list, tuple)) or len(feats) == 0:
            raise RuntimeError("Teacher raw predictions do not contain level features")

        m = boxes_raw.shape[0]
        anchors, strides = self.tal.make_anchors(feats, self.head.stride, 0.5)
        # DFL returns [m, 4, N]; dist2rbox expects [m, N, 4] with dim=-1.
        dist = self.head.dfl(boxes_raw).permute(0, 2, 1).contiguous()
        angle = angle_raw.permute(0, 2, 1).contiguous()
        boxes_grid = self.tal.dist2rbox(dist, angle, anchors, dim=-1)  # [m, N, 4]
        boxes_px = boxes_grid * strides.reshape(1, -1, 1)
        boxes_px = torch.cat((boxes_px, angle), dim=-1)  # [m, N, 5], xywhr pixels
        anchors_px = anchors * strides.reshape(-1, 1)  # [N, 2]
        probs = scores_raw.sigmoid().permute(0, 2, 1).contiguous()  # [m, N, nc]
        if boxes_px.shape[0] != m or probs.shape[0] != m:
            raise RuntimeError("Unexpected teacher prediction shapes")
        return {"boxes": boxes_px, "probs": probs, "anchors_px": anchors_px}


class OutputKD:
    """Output-level KD criterion helper (plain object, not an nn.Module).

    Keeping the teacher off the module tree is intentional: ``DEIMCriterion.to``
    and state_dict never see teacher parameters.
    """

    def __init__(self, cfg: Optional[Dict[str, Any]], num_classes: int = 16):
        self.num_classes = int(num_classes)
        params = self._as_dict(cfg)
        self.cfg = params
        self.enabled = bool(params.get("enabled", False))
        self.teacher_ckpt = str(params.get("teacher_ckpt", ""))
        self.teacher_source = str(params.get("teacher_source", ""))
        teacher_names = params.get("teacher_class_names")
        if teacher_names is None:
            # Legacy DOTA configs omit this key; keep their 16-class contract.
            self.teacher_class_names: Tuple[str, ...] = DOTA15_CLASS_NAMES
        else:
            if not isinstance(teacher_names, (list, tuple)) or not teacher_names:
                raise ValueError(
                    "teacher_class_names must be a non-empty list when set"
                )
            cleaned_names = tuple(str(name).strip() for name in teacher_names)
            if any(not name for name in cleaned_names):
                raise ValueError("teacher_class_names entries must be non-empty")
            if len(set(cleaned_names)) != len(cleaned_names):
                raise ValueError("teacher_class_names entries must be unique")
            self.teacher_class_names = cleaned_names
        self.teacher_batch_size = int(params.get("teacher_batch_size", 2))
        self.start_epoch = int(params.get("start_epoch", 41))
        self.warmup_epochs = int(params.get("warmup_epochs", 5))
        self.end_epoch = int(params.get("end_epoch", 90))
        self.lambda_cls = float(params.get("lambda_cls", 2.0))
        self.lambda_geo = float(params.get("lambda_geo", 1.0))
        self.tau = float(params.get("tau", 2.0))
        self.probiou_power = float(params.get("probiou_power", 1.0))
        self.lambda_l1 = float(params.get("lambda_l1", 0.5))
        self.lambda_angle = float(params.get("lambda_angle", 0.0))
        self.weight_size = bool(params.get("weight_size", True))
        self.size_ref_px = float(params.get("size_ref_px", 16.0))
        self.size_alpha = float(params.get("size_alpha", 1.0))
        self.size_max = float(params.get("size_max", 4.0))
        self.require_teacher_class = bool(params.get("require_teacher_class", True))
        self.teacher_quality_gamma = float(params.get("teacher_quality_gamma", 1.0))
        self.soft_weight_norm = bool(params.get("soft_weight_norm", True))
        self.eps = float(params.get("eps", 1e-4))
        self.max_targets_per_gt = int(params.get("max_targets_per_gt", 1))
        self.diag_interval = int(params.get("diag_interval", 50))
        self.use_angle_loss = bool(params.get("use_angle_loss", False))
        # Optional switch used by the planned C4 ablation (gate removed).
        self.use_teacher_gate = bool(params.get("use_teacher_gate", True))

        self._teacher: Optional[YOLOOBBTeacher] = None
        self._assigner: Any = None
        self.last_diag: Optional[Dict[str, Any]] = None

        if self.enabled:
            self._validate()

    @staticmethod
    def _as_dict(cfg: Any) -> Dict[str, Any]:
        if cfg is None:
            return {}
        if isinstance(cfg, OutputKD):
            return dict(cfg.cfg)
        if isinstance(cfg, dict):
            return dict(cfg)
        raise TypeError(f"output_kd config must be a mapping or None, got {type(cfg)}")

    def _validate(self) -> None:
        if not self.teacher_ckpt:
            raise ValueError("output_kd.teacher_ckpt must be set when enabled")
        if not self.teacher_source:
            raise ValueError("output_kd.teacher_source must be set when enabled")
        if self.teacher_batch_size < 1:
            raise ValueError("teacher_batch_size must be >= 1")
        if self.start_epoch < 0 or self.warmup_epochs < 0:
            raise ValueError("start_epoch and warmup_epochs must be >= 0")
        if self.end_epoch <= self.start_epoch:
            raise ValueError("end_epoch must be greater than start_epoch")
        if len(self.teacher_class_names) != self.num_classes:
            raise ValueError(
                f"teacher_class_names length {len(self.teacher_class_names)} "
                f"!= num_classes {self.num_classes}"
            )
        if self.lambda_cls < 0 or self.lambda_geo < 0 or self.lambda_l1 < 0 or self.lambda_angle < 0:
            raise ValueError("KD loss coefficients must be non-negative")
        if self.tau <= 0 or self.probiou_power <= 0:
            raise ValueError("tau and probiou_power must be > 0")
        if self.size_ref_px <= 0 or self.size_alpha < 0 or self.size_max < 1.0:
            raise ValueError("invalid size weight configuration")
        if self.teacher_quality_gamma < 0:
            raise ValueError("teacher_quality_gamma must be >= 0")
        if self.eps <= 0:
            raise ValueError("eps must be > 0")
        if self.max_targets_per_gt != 1:
            raise ValueError("A1 currently supports exactly one teacher target per GT")
        if self.diag_interval < 1:
            raise ValueError("diag_interval must be >= 1")

    # ------------------------------------------------------------------ epoch
    def factor(self, epoch: int) -> float:
        if not self.enabled:
            return 0.0
        e = int(epoch)
        if e < self.start_epoch or e >= self.end_epoch:
            return 0.0
        if self.warmup_epochs > 0 and e < self.start_epoch + self.warmup_epochs:
            return float(min(1.0, max(0.0, (e - self.start_epoch + 1) / self.warmup_epochs)))
        return 1.0

    def is_active(self, epoch: int) -> bool:
        return self.factor(epoch) > 0.0

    # ---------------------------------------------------------------- teacher
    def _load_teacher(self, device: torch.device) -> None:
        ckpt = Path(self.teacher_ckpt)
        if not ckpt.is_file():
            raise FileNotFoundError(f"output_kd teacher checkpoint not found: {ckpt}")
        source = Path(self.teacher_source).resolve()
        if not source.is_dir():
            raise FileNotFoundError(f"output_kd.teacher_source directory not found: {source}")

        # Make sure ``ultralytics`` resolves to the user-provided source tree.
        source_prefix = str(source)
        if source_prefix not in sys.path:
            sys.path.insert(0, source_prefix)
        loaded = sys.modules.get("ultralytics")
        if loaded is not None:
            loaded_file = Path(getattr(loaded, "__file__", "")).resolve()
            try:
                loaded_file.relative_to(source)
            except ValueError as exc:
                raise RuntimeError(
                    "ultralytics is already imported from a different source "
                    f"({loaded_file}); teacher_source is {source}"
                ) from exc

        from ultralytics import YOLO
        from ultralytics.utils import tal

        yolo = YOLO(str(ckpt))
        model = yolo.model
        names = yolo.names
        name_list = ([names[i] for i in range(len(names))] if isinstance(names, dict) else list(names))
        expected_names = tuple(self.teacher_class_names)
        if tuple(name_list) != expected_names:
            raise ValueError(
                "Teacher class names/order do not match output_kd.teacher_class_names: "
                f"teacher={name_list}, expected={list(expected_names)}"
            )
        head = model.model[-1]
        if type(head).__name__ != "OBB":
            raise ValueError(f"Expected a YOLO11 OBB head, got {type(head).__name__}")
        if int(getattr(head, "ne", 0)) != 1:
            raise ValueError("Expected single-angle YOLO OBB head")
        if int(getattr(head, "nc", -1)) != self.num_classes:
            raise ValueError(
                f"Teacher num_classes={getattr(head, 'nc', None)} != criterion {self.num_classes}"
            )
        if str(getattr(yolo, "task", "")).lower() != "obb":
            raise ValueError(f"Teacher task must be obb, got {getattr(yolo, 'task', None)}")

        model = model.float().eval()
        for p in model.parameters():
            p.requires_grad_(False)
        model.to(device)
        self._teacher = YOLOOBBTeacher(model, name_list, tal)
        self._assigner = tal.RotatedTaskAlignedAssigner(
            topk=10,
            num_classes=self.num_classes,
            alpha=0.5,
            beta=6.0,
            stride=self._teacher.stride_list,
            topk2=None,
        )

    def _ensure_teacher(self, device: torch.device) -> YOLOOBBTeacher:
        if self._teacher is None:
            self._load_teacher(device)
        else:
            self._teacher.to(device)
        return self._teacher

    @torch.no_grad()
    def _teacher_images(self, samples: torch.Tensor) -> torch.Tensor:
        mean = samples.new_tensor(_STUDENT_MEAN).view(1, 3, 1, 1)
        std = samples.new_tensor(_STUDENT_STD).view(1, 3, 1, 1)
        return (samples.float() * std + mean).clamp(0.0, 1.0).detach()

    # -------------------------------------------------------- teacher targets
    @torch.no_grad()
    def prepare_targets(
        self, samples: torch.Tensor, targets: Sequence[Dict[str, torch.Tensor]], epoch: int
    ) -> Optional[Dict[str, Any]]:
        """Run teacher + TAL once per active step and return per-GT landmarks.

        The student matching is deliberately not used here: the criterion only
        knows its main Hungarian indices after the model forward.  ``compute``
        intersects these teacher records with those indices.
        """
        if not self.is_active(epoch):
            return None
        device = samples.device
        teacher = self._ensure_teacher(device)
        b, _, h, w = samples.shape
        scale = torch.tensor(
            [float(w), float(h), float(w), float(h), 1.0], device=device, dtype=torch.float32
        )
        teacher_images = self._teacher_images(samples)
        pairs_by_image: List[List[Dict[str, Any]]] = [[] for _ in range(b)]
        stats: Dict[str, Any] = {
            "N_gt": 0,
            "N_teacher_pairs": 0,
            "N_teacher_positive_cells": 0,
            "N_no_teacher_candidate": 0,
            "N_teacher_class_wrong": 0,
        }
        eps = self.eps
        gamma = self.teacher_quality_gamma
        size_ref = self.size_ref_px
        size_max = self.size_max

        for start in range(0, b, self.teacher_batch_size):
            end = min(b, start + self.teacher_batch_size)
            tout = teacher(teacher_images[start:end])
            boxes_px = tout["boxes"].to(device=device, dtype=torch.float32)
            probs = tout["probs"].to(device=device, dtype=torch.float32)
            anchors_px = tout["anchors_px"].to(device=device, dtype=torch.float32)
            for local in range(end - start):
                bi = start + local
                t = targets[bi]
                labels = t["labels"].reshape(-1).long().to(device)
                gt_norm = t["boxes"].reshape(-1, 5).to(device=device, dtype=torch.float32)
                g_count = int(labels.numel())
                if gt_norm.shape[0] != g_count:
                    raise ValueError(
                        f"target boxes/labels mismatch at image {bi}: {gt_norm.shape[0]} vs {g_count}"
                    )
                stats["N_gt"] += g_count
                if g_count == 0:
                    continue
                gt_px = gt_norm.clone()
                gt_px[:, 0] *= float(w)
                gt_px[:, 1] *= float(h)
                gt_px[:, 2] *= float(w)
                gt_px[:, 3] *= float(h)

                probs_i = probs[local]  # [N, C]
                boxes_i = boxes_px[local]  # [N, 5]
                # Ultralytics TAL expects [B, max_gt, 1] labels/mask and
                # [B, max_gt, 5] rotated boxes for its per-image loop.
                tal_labels = labels.reshape(1, g_count, 1)
                mask_gt = torch.ones((1, g_count, 1), dtype=torch.bool, device=device)
                result = self._assigner(
                    probs_i.unsqueeze(0),
                    boxes_i.unsqueeze(0),
                    anchors_px,
                    tal_labels,
                    gt_px.unsqueeze(0),
                    mask_gt,
                )
                fg_mask = result[3][0].bool()
                target_gt_idx = result[4][0].long()
                stats["N_teacher_positive_cells"] += int(fg_mask.sum().item())

                pairs = pairs_by_image[bi]
                for gi in range(g_count):
                    candidates = torch.nonzero(
                        fg_mask & (target_gt_idx == gi), as_tuple=False
                    ).flatten()
                    if candidates.numel() == 0:
                        stats["N_no_teacher_candidate"] += 1
                        continue
                    bc = boxes_i[candidates]  # [M, 5]
                    q_all = probiou(
                        bc, gt_px[gi].unsqueeze(0).expand(candidates.numel(), -1)
                    ).squeeze(-1).clamp(0.0, 1.0)
                    label = int(labels[gi].item())
                    p_all = probs_i[candidates, label].clamp(0.0, 1.0)
                    align = p_all.pow(0.5) * q_all.pow(6.0)
                    winner = int(torch.argmax(align).item())  # ties -> lowest anchor index
                    anchor = int(candidates[winner].item())
                    beta_vec = probs_i[anchor]
                    beta_y = beta_vec[label]
                    class_correct = int(torch.argmax(beta_vec).item()) == label
                    q_t = q_all[winner]
                    if self.use_teacher_gate:
                        class_gate = torch.zeros((), device=device, dtype=torch.float32)
                        if class_correct or not self.require_teacher_class:
                            class_gate = torch.ones((), device=device, dtype=torch.float32)
                        gate = class_gate * beta_y * q_t.pow(gamma)
                    else:
                        gate = torch.ones((), device=device, dtype=torch.float32)

                    if self.weight_size:
                        side_px = torch.sqrt((gt_px[gi, 2] * gt_px[gi, 3]).clamp(min=eps * eps))
                        w_size = torch.clamp(
                            (size_ref / side_px.clamp(min=eps)).pow(self.size_alpha),
                            1.0,
                            size_max,
                        )
                    else:
                        w_size = torch.ones((), device=device, dtype=torch.float32)
                    u = gate * w_size
                    t_px = boxes_i[anchor]
                    t_norm = t_px.clone()
                    t_norm[:4] = t_norm[:4] / scale[:4]
                    pairs.append(
                        {
                            "gt_index": gi,
                            "label": label,
                            "teacher_anchor": anchor,
                            "teacher_box_px": t_px,
                            "teacher_box_norm": t_norm,
                            "beta_y": beta_y,
                            "q_T": q_t,
                            "class_correct": bool(class_correct),
                            "w_size": w_size,
                            "gate": gate,
                            "u": u,
                        }
                    )
                    stats["N_teacher_pairs"] += 1
                    if not class_correct:
                        stats["N_teacher_class_wrong"] += 1
        return {
            "pairs_by_image": pairs_by_image,
            "stats": stats,
            "image_hw": (int(h), int(w)),
            "teacher_batch_size": self.teacher_batch_size,
        }

    # ------------------------------------------------------------------- loss
    def compute(
        self,
        outputs: Dict[str, torch.Tensor],
        indices: Any,
        epoch: int,
        kd_targets: Optional[Dict[str, Any]] = None,
    ) -> Optional[torch.Tensor]:
        """Compute L_kd from final student outputs and prepared teacher records."""
        factor = self.factor(epoch)
        if factor <= 0.0 or kd_targets is None:
            return None
        pred_logits = outputs["pred_logits"]
        pred_boxes = outputs["pred_boxes"]
        if pred_logits.ndim != 3 or pred_boxes.ndim != 3 or pred_boxes.shape[-1] < 5:
            raise ValueError("A1 expects pred_logits [B,Q,C] and pred_boxes [B,Q,5+]")
        logits = pred_logits.float()
        boxes = pred_boxes.float()
        b_size, q_count, c_count = logits.shape
        if c_count != self.num_classes:
            raise ValueError(f"pred_logits has {c_count} classes, expected {self.num_classes}")
        pairs_by_image: List[List[Dict[str, Any]]] = kd_targets["pairs_by_image"]
        h, w = kd_targets["image_hw"]
        l_geo_size = 0.5 * float(h + w)
        eps = self.eps
        device = logits.device

        u_list: List[torch.Tensor] = []
        w_hat_list: List[torch.Tensor] = []
        w_size_list: List[torch.Tensor] = []
        gate_list: List[torch.Tensor] = []
        beta_list: List[torch.Tensor] = []
        q_list: List[torch.Tensor] = []
        cls_list: List[torch.Tensor] = []
        geo_list: List[torch.Tensor] = []
        prob_list: List[torch.Tensor] = []
        l1_list: List[torch.Tensor] = []
        angle_list: List[torch.Tensor] = []

        n_no_student = 0
        n_u_zero = 0
        n_student_matched = 0
        for bi in range(b_size):
            pairs = pairs_by_image[bi] if bi < len(pairs_by_image) else []
            if not pairs:
                continue
            src_idx, tgt_idx = indices[bi]
            mapping = {
                int(ti): int(si)
                for si, ti in zip(src_idx.reshape(-1).tolist(), tgt_idx.reshape(-1).tolist())
            }
            for rec in pairs:
                gi = int(rec["gt_index"])
                if gi not in mapping:
                    n_no_student += 1
                    continue
                n_student_matched += 1
                u = rec["u"].to(device=device, dtype=boxes.dtype).detach()
                if float(u.item()) <= 0.0:
                    n_u_zero += 1
                    continue
                qi = mapping[gi]
                if qi < 0 or qi >= q_count:
                    raise IndexError(f"student query index {qi} out of range 0..{q_count - 1}")

                z = logits[bi, qi, int(rec["label"])]
                beta = rec["beta_y"].to(device=device, dtype=z.dtype).detach().clamp(eps, 1.0 - eps)
                p = torch.sigmoid(z / self.tau).clamp(eps, 1.0 - eps)
                l_cls = (self.tau * self.tau) * (
                    beta * torch.log(beta / p)
                    + (1.0 - beta) * torch.log((1.0 - beta) / (1.0 - p))
                )

                s_box = boxes[bi, qi]
                t_px = rec["teacher_box_px"].to(device=device, dtype=boxes.dtype).detach()
                t_norm = rec["teacher_box_norm"].to(device=device, dtype=boxes.dtype).detach()
                s_px = normalized_xywhr_to_pixel(s_box.unsqueeze(0), (h, w)).squeeze(0)
                p_i = probiou(s_px.unsqueeze(0), t_px.unsqueeze(0)).reshape(-1)[0]
                p_safe = p_i.clamp(0.0, 1.0)
                l_prob = 1.0 - p_safe.pow(self.probiou_power)
                d_l1 = (s_box[:4] - t_norm[:4]).abs().sum() / l_geo_size
                l1_term = self.lambda_l1 * d_l1
                l_geo = l_prob + l1_term
                l_ang: Optional[torch.Tensor] = None
                if self.use_angle_loss and self.lambda_angle > 0.0:
                    delta = s_box[4] - t_norm[4]
                    tw = t_norm[2].clamp(min=eps)
                    th = t_norm[3].clamp(min=eps)
                    short_weight = torch.exp(-((torch.log(tw / th) / 3.0) ** 2))
                    l_ang = self.lambda_angle * short_weight * torch.sin(delta).pow(2)
                    l_geo = l_geo + l_ang

                u_list.append(u)
                w_size_list.append(rec["w_size"].to(device=device, dtype=boxes.dtype).detach())
                gate_list.append(rec["gate"].to(device=device, dtype=boxes.dtype).detach())
                beta_list.append(beta)
                q_list.append(rec["q_T"].to(device=device, dtype=boxes.dtype).detach())
                cls_list.append(l_cls.reshape(()))
                geo_list.append(l_geo.reshape(()))
                prob_list.append(l_prob.reshape(()))
                l1_list.append(l1_term.reshape(()))
                angle_list.append(
                    (l_ang.detach() if l_ang is not None else torch.zeros((), device=device, dtype=boxes.dtype)).reshape(())
                )

        stats = dict(kd_targets.get("stats", {}))
        zero = (logits.sum() * 0.0 + boxes.sum() * 0.0)
        if not u_list:
            diag = self._zero_diag(factor, stats, n_no_student, n_u_zero, n_student_matched)
            self.last_diag = diag
            return zero

        u_vec = torch.stack(u_list)
        sum_u = u_vec.sum()
        if float(sum_u.detach().item()) <= eps:
            diag = self._zero_diag(factor, stats, n_no_student, n_u_zero, n_student_matched)
            self.last_diag = diag
            return zero

        n_valid = len(u_list)
        if self.soft_weight_norm:
            w_hat = (float(n_valid) * u_vec / sum_u)
        else:
            w_hat = u_vec
        cls_vec = torch.stack(cls_list)
        geo_vec = torch.stack(geo_list)
        if self.soft_weight_norm:
            cls_mean = (w_hat * cls_vec).sum() / float(n_valid)
            geo_mean = (w_hat * geo_vec).sum() / float(n_valid)
            prob_mean = (w_hat * torch.stack(prob_list)).sum() / float(n_valid)
            l1_mean = (w_hat * torch.stack(l1_list)).sum() / float(n_valid)
            angle_mean = (w_hat * torch.stack(angle_list)).sum() / float(n_valid)
        else:
            cls_mean = cls_vec.mean()
            geo_mean = geo_vec.mean()
            prob_mean = torch.stack(prob_list).mean()
            l1_mean = torch.stack(l1_list).mean()
            angle_mean = torch.stack(angle_list).mean()

        loss = factor * (self.lambda_cls * cls_mean + self.lambda_geo * geo_mean)
        diag = {
            "factor": float(factor),
            "N_valid": n_valid,
            "N_student_matched": n_student_matched,
            "N_no_student_match": n_no_student,
            "N_u_zero": n_u_zero,
            "sum_u": float(sum_u.detach().item()),
            "sum_w_hat": float(w_hat.detach().sum().item()),
            "w_hat_mean": float(w_hat.detach().mean().item()),
            "w_hat_min": float(w_hat.detach().min().item()),
            "w_hat_max": float(w_hat.detach().max().item()),
            "u_mean": float(u_vec.detach().mean().item()),
            "u_min": float(u_vec.detach().min().item()),
            "u_max": float(u_vec.detach().max().item()),
            "w_size_mean": float(torch.stack(w_size_list).mean().item()),
            "w_size_min": float(torch.stack(w_size_list).min().item()),
            "w_size_max": float(torch.stack(w_size_list).max().item()),
            "gate_mean": float(torch.stack(gate_list).mean().item()),
            "gate_min": float(torch.stack(gate_list).min().item()),
            "gate_max": float(torch.stack(gate_list).max().item()),
            "teacher_conf_mean": float(torch.stack(beta_list).mean().item()),
            "teacher_quality_mean": float(torch.stack(q_list).mean().item()),
            "teacher_class_acc": (
                (stats.get("N_teacher_pairs", 0) - stats.get("N_teacher_class_wrong", 0))
                / max(1, int(stats.get("N_teacher_pairs", 0)))
            ),
            "cls_mean": float(cls_mean.detach().item()),
            "geo_mean": float(geo_mean.detach().item()),
            "probiou_mean": float(prob_mean.detach().item()),
            "l1_mean": float(l1_mean.detach().item()),
            "angle_mean": float(angle_mean.detach().item()),
            "loss_kd_cls": float((factor * self.lambda_cls * cls_mean).detach().item()),
            "loss_kd_geo": float((factor * self.lambda_geo * geo_mean).detach().item()),
            "loss_kd": float(loss.detach().item()),
        }
        diag.update(stats)
        self.last_diag = diag
        return loss

    def _zero_diag(
        self,
        factor: float,
        stats: Dict[str, Any],
        n_no_student: int,
        n_u_zero: int,
        n_student_matched: int,
    ) -> Dict[str, Any]:
        diag = {
            "factor": float(factor),
            "N_valid": 0,
            "N_student_matched": n_student_matched,
            "N_no_student_match": n_no_student,
            "N_u_zero": n_u_zero,
            "sum_u": 0.0,
            "sum_w_hat": 0.0,
            "w_hat_mean": 0.0,
            "w_hat_min": 0.0,
            "w_hat_max": 0.0,
            "u_mean": 0.0,
            "u_min": 0.0,
            "u_max": 0.0,
            "w_size_mean": 0.0,
            "w_size_min": 0.0,
            "w_size_max": 0.0,
            "gate_mean": 0.0,
            "gate_min": 0.0,
            "gate_max": 0.0,
            "teacher_conf_mean": 0.0,
            "teacher_quality_mean": 0.0,
            "teacher_class_acc": (
                (stats.get("N_teacher_pairs", 0) - stats.get("N_teacher_class_wrong", 0))
                / max(1, int(stats.get("N_teacher_pairs", 0)))
            ),
            "cls_mean": 0.0,
            "geo_mean": 0.0,
            "probiou_mean": 0.0,
            "l1_mean": 0.0,
            "angle_mean": 0.0,
            "loss_kd_cls": 0.0,
            "loss_kd_geo": 0.0,
            "loss_kd": 0.0,
        }
        diag.update(stats)
        return diag

    # ------------------------------------------------------------------- log
    def maybe_write_diag(
        self,
        output_dir: Optional[str] = None,
        epoch: int = 0,
        step: int = 0,
        global_step: int = 0,
    ) -> Optional[Dict[str, Any]]:
        """Append a diagnostic record to ``output_kd_diag.jsonl`` on main rank."""
        if not self.enabled or not self.is_active(epoch) or self.last_diag is None:
            return None
        if output_dir is None:
            return None
        if self.diag_interval > 0 and int(global_step) % self.diag_interval != 0:
            return None
        record = dict(self.last_diag)
        record.update({"epoch": int(epoch), "step": int(step), "global_step": int(global_step)})
        path = Path(output_dir)
        try:
            path.mkdir(parents=True, exist_ok=True)
            with (path / "output_kd_diag.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        except OSError:
            # Diagnostics must never abort training (e.g. read-only output dir).
            return None
        return record
