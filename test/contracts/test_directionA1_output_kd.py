"""Contract tests for direction-A1 output-level KD (YOLO11-OBB -> DEIMv2-OBB)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from engine.deim.deim_criterion import DEIMCriterion
from engine.deim.obb_ops import normalized_xywhr_to_pixel, probiou
from engine.deim.output_kd import OutputKD
from engine.solver.det_engine import _get_output_kd, _prepare_output_kd, train_one_epoch

REPO_ROOT = Path(__file__).resolve().parents[2]


def _kd_cfg(**overrides):
    cfg = dict(
        enabled=True,
        teacher_ckpt="dummy.pt",
        teacher_source="dummy_source",
        teacher_batch_size=2,
        start_epoch=0,
        warmup_epochs=0,
        end_epoch=10,
        lambda_cls=2.0,
        lambda_geo=1.0,
        tau=2.0,
        probiou_power=1.0,
        lambda_l1=0.5,
        lambda_angle=0.0,
        use_angle_loss=False,
        weight_size=False,
        size_ref_px=16.0,
        size_alpha=1.0,
        size_max=4.0,
        require_teacher_class=True,
        teacher_quality_gamma=1.0,
        soft_weight_norm=True,
        eps=1e-4,
        max_targets_per_gt=1,
        diag_interval=1,
    )
    cfg.update(overrides)
    return cfg


def _make_records(image_hw=(80, 100)):
    h, w = image_hw
    t_px = torch.tensor(
        [[30.0, 25.0, 10.0, 6.0, 0.20], [65.0, 48.0, 8.0, 12.0, -0.35]]
    )
    t_norm = t_px.clone()
    t_norm[:, 0] /= w
    t_norm[:, 1] /= h
    t_norm[:, 2] /= w
    t_norm[:, 3] /= h
    pairs = []
    for gi, (u, beta, gate, q, ws) in enumerate(
        [(1.2, 0.75, 0.6, 0.8, 1.5), (0.4, 0.40, 0.2, 0.6, 1.0)]
    ):
        pairs.append(
            {
                "gt_index": gi,
                "label": [2, 5][gi],
                "teacher_anchor": gi,
                "teacher_box_px": t_px[gi].clone(),
                "teacher_box_norm": t_norm[gi].clone(),
                "beta_y": torch.tensor(beta),
                "q_T": torch.tensor(q),
                "class_correct": True,
                "w_size": torch.tensor(ws),
                "gate": torch.tensor(gate),
                "u": torch.tensor(u),
            }
        )
    return {"pairs_by_image": [pairs], "stats": {"N_gt": 2, "N_teacher_pairs": 2}, "image_hw": image_hw}


def _make_outputs(seed=1):
    g = torch.Generator().manual_seed(seed)
    logits0 = torch.randn(1, 4, 16, generator=g) * 2.0
    boxes0 = torch.tensor(
        [
            [0.52, 0.51, 0.20, 0.16, 0.10],
            [0.31, 0.29, 0.14, 0.12, 0.30],
            [0.32, 0.31, 0.16, 0.12, 0.35],
            [0.63, 0.60, 0.10, 0.14, -0.20],
        ]
    ).unsqueeze(0)
    logits = logits0.clone().requires_grad_(True)
    boxes = boxes0.clone().requires_grad_(True)
    return logits, boxes


def test_schedule_factor_and_validation():
    kd = OutputKD(_kd_cfg(start_epoch=41, warmup_epochs=5, end_epoch=90))
    got = [kd.factor(e) for e in range(40, 92)]
    expected = [0.0] + [0.2, 0.4, 0.6, 0.8, 1.0] + [1.0] * 44 + [0.0, 0.0]
    assert got == expected
    assert not kd.is_active(40) and kd.is_active(41) and not kd.is_active(90)
    off = OutputKD(_kd_cfg(enabled=False, teacher_ckpt="", teacher_source=""))
    assert off.factor(50) == 0.0
    for bad in (
        dict(teacher_ckpt=""),
        dict(teacher_source=""),
        dict(end_epoch=0),
        dict(lambda_cls=-1.0),
        dict(tau=0.0),
        dict(max_targets_per_gt=2),
    ):
        try:
            OutputKD(_kd_cfg(**bad))
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")
    assert not hasattr(kd, "_teacher") or kd._teacher is None


def test_compute_closed_form_weighting_and_gradients():
    torch.manual_seed(7)
    kd = OutputKD(_kd_cfg())
    logits, boxes = _make_outputs()
    kd_targets = _make_records()
    loss = kd.compute(
        {"pred_logits": logits, "pred_boxes": boxes},
        indices=[(torch.tensor([2, 0]), torch.tensor([0, 1]))],
        epoch=0,
        kd_targets=kd_targets,
    )
    assert loss is not None and loss.ndim == 0 and torch.isfinite(loss)

    # Independent per-pair calculation of the documented formulas.
    pairs = kd_targets["pairs_by_image"][0]
    h, w = kd_targets["image_hw"]
    us = torch.stack([p["u"] for p in pairs])
    ws = us / us.sum() * len(pairs)
    cls_terms, geo_terms = [], []
    for p, q_idx in zip(pairs, [2, 0]):
        z = logits[0, q_idx, p["label"]]
        beta = p["beta_y"].clamp(1e-4, 1.0 - 1e-4)
        prob = torch.sigmoid(z / 2.0).clamp(1e-4, 1.0 - 1e-4)
        kl = 4.0 * (
            beta * torch.log(beta / prob)
            + (1.0 - beta) * torch.log((1.0 - beta) / (1.0 - prob))
        )
        sb = boxes[0, q_idx]
        sb_px = normalized_xywhr_to_pixel(sb.unsqueeze(0), (h, w)).squeeze(0)
        p_i = probiou(
            sb_px.unsqueeze(0), p["teacher_box_px"].unsqueeze(0)
        ).reshape(-1)[0].clamp(0.0, 1.0)
        l1 = (sb[:4] - p["teacher_box_norm"][:4]).abs().sum() / (0.5 * (h + w))
        geo_terms.append((1.0 - p_i) + 0.5 * l1)
        cls_terms.append(kl)
    cls_vec = torch.stack(cls_terms)
    geo_vec = torch.stack(geo_terms)
    expected = 2.0 * (ws * cls_vec).sum() / len(pairs) + 1.0 * (ws * geo_vec).sum() / len(pairs)
    assert torch.allclose(loss, expected, atol=1e-5, rtol=1e-5), (loss, expected)
    assert abs(float(kd.last_diag["sum_w_hat"]) - 2.0) < 1e-5
    assert kd.last_diag["w_hat_mean"] == 1.0

    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert boxes.grad is not None and torch.isfinite(boxes.grad).all()
    # Only the GT class logit of each matched query receives classification gradient.
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[0, 2, 2] = True
    mask[0, 0, 5] = True
    assert (logits.grad[~mask].abs() == 0).all()
    assert logits.grad[mask].abs().sum() > 0
    # ProbIoU is orientation-aware even though the explicit angle term is off.
    # The extra lambda_angle term is disabled by default (diag angle_mean == 0).
    assert boxes.grad[..., 4].abs().sum() > 0
    assert kd.last_diag["angle_mean"] == 0.0
    assert boxes.grad[..., :4].abs().sum() > 0
    # Soft-weight normalization makes a common rescaling of all u weights invariant.
    kd2 = OutputKD(_kd_cfg())
    scaled = _make_records()
    for p in scaled["pairs_by_image"][0]:
        p["u"] = p["u"] * 3.7
    l2 = kd2.compute(
        {"pred_logits": logits.detach(), "pred_boxes": boxes.detach()},
        indices=[(torch.tensor([2, 0]), torch.tensor([0, 1]))],
        epoch=0,
        kd_targets=scaled,
    )
    assert torch.allclose(l2, loss.detach(), atol=1e-6)


class _FakeTeacher:
    def __init__(self, out):
        self.out = out
        self.calls = []
        self.to_calls = []

    def to(self, device):
        self.to_calls.append(str(device))
        return self

    def __call__(self, images):
        self.calls.append(tuple(images.shape))
        return self.out


class _FakeAssigner:
    def __init__(self, fg, target_gt_idx):
        self.fg = fg
        self.target_gt_idx = target_gt_idx
        self.calls = []

    def __call__(self, *args):
        self.calls.append([tuple(a.shape) for a in args])
        return (None, None, None, self.fg, self.target_gt_idx)


def test_prepare_targets_uses_tal_alignment_and_quality_gate():
    kd = OutputKD(
        _kd_cfg(
            weight_size=True,
            size_ref_px=16.0,
            teacher_quality_gamma=1.0,
            teacher_batch_size=2,
        )
    )
    # 32x32 image, 5 anchors, two GTs.  gt0 has two TAL-positive candidates;
    # gt1's only candidate has the wrong argmax class and must be gated to u=0.
    boxes = torch.tensor(
        [
            [
                [8.0, 8.0, 8.0, 8.0, 0.0],
                [8.0, 8.0, 8.0, 8.0, 0.0],
                [10.0, 8.0, 8.0, 8.0, 0.0],
                [24.0, 24.0, 4.0, 4.0, 0.0],
                [2.0, 2.0, 2.0, 2.0, 0.0],
            ]
        ]
    )
    probs = torch.zeros(1, 5, 16)
    probs[0, 1, 2] = 0.80  # candidate A: lower confidence, perfect box
    probs[0, 2, 2] = 0.99  # candidate B: higher confidence, shifted box
    probs[0, 3, 3] = 0.95  # wrong argmax class for gt1 (GT class is 5)
    probs[0, 3, 5] = 0.80
    anchors_px = torch.tensor([[8.0, 8.0], [24.0, 24.0], [10.0, 8.0], [2.0, 2.0], [12.0, 12.0]])
    teacher = _FakeTeacher(
        {"boxes": boxes, "probs": probs, "anchors_px": anchors_px}
    )
    assigner = _FakeAssigner(
        fg=torch.tensor([[False, True, True, True, False]]),
        target_gt_idx=torch.tensor([[0, 0, 0, 1, 0]]),
    )
    kd._teacher = teacher
    kd._assigner = assigner
    samples = torch.zeros(1, 3, 32, 32)
    targets = [
        {
            "labels": torch.tensor([2, 5]),
            "boxes": torch.tensor(
                [
                    [0.25, 0.25, 0.25, 0.25, 0.0],
                    [0.75, 0.75, 0.125, 0.125, 0.0],
                ]
            ),
        }
    ]
    prepared = kd.prepare_targets(samples, targets, epoch=0)
    assert prepared is not None and prepared["image_hw"] == (32, 32)
    pairs = prepared["pairs_by_image"][0]
    assert len(pairs) == 2
    assert len(teacher.calls) == 1 and teacher.calls[0] == (1, 3, 32, 32)
    assert len(assigner.calls) == 1
    # Real Ultralytics RotatedTaskAlignedAssigner requires [B,G,1] labels/mask.
    assert assigner.calls[0] == [
        (1, 5, 16),
        (1, 5, 5),
        (5, 2),
        (1, 2, 1),
        (1, 2, 5),
        (1, 2, 1),
    ]
    assert prepared["stats"]["N_gt"] == 2
    assert prepared["stats"]["N_teacher_pairs"] == 2
    assert prepared["stats"]["N_teacher_positive_cells"] == 3
    assert prepared["stats"]["N_teacher_class_wrong"] == 1
    assert prepared["stats"]["N_no_teacher_candidate"] == 0

    # Winner must maximize p_y^0.5 * ProbIoU^6 among the two positive cells.
    gt0 = targets[0]["boxes"][0].unsqueeze(0).clone()
    gt0[:, :4] *= 32.0
    q = probiou(boxes[0, [1, 2]], gt0.expand(2, -1)).reshape(-1).clamp(0, 1)
    align = torch.tensor([0.8, 0.99]).pow(0.5) * q.pow(6.0)
    win = 1 if float(align[0]) > float(align[1]) else 2
    rec0 = pairs[0]
    assert rec0["teacher_anchor"] == win
    assert rec0["label"] == 2 and rec0["class_correct"] is True
    assert torch.allclose(rec0["q_T"], q[0 if win == 1 else 1], atol=1e-6)
    assert torch.allclose(rec0["w_size"], torch.tensor(2.0), atol=1e-6)
    assert torch.allclose(
        rec0["u"],
        torch.tensor([0.8, 0.99][0 if win == 1 else 1]) * rec0["q_T"] * 2.0,
        atol=1e-6,
    )
    rec1 = pairs[1]
    assert rec1["gt_index"] == 1 and rec1["class_correct"] is False
    assert float(rec1["gate"]) == 0.0 and float(rec1["u"]) == 0.0
    assert torch.allclose(rec1["w_size"], torch.tensor(4.0), atol=1e-6)

    logits, out_boxes = _make_outputs()
    # Use 32x32 geometry for the prepared records to check zero-u handling.
    out_boxes2 = torch.tensor(
        [
            [
                [0.25, 0.25, 0.25, 0.25, 0.0],
                [0.31, 0.29, 0.14, 0.12, 0.30],
                [0.25, 0.25, 0.25, 0.25, 0.0],
                [0.75, 0.75, 0.125, 0.125, 0.0],
            ]
        ],
        requires_grad=True,
    )
    loss = kd.compute(
        {"pred_logits": logits, "pred_boxes": out_boxes2},
        indices=[(torch.tensor([2, 3]), torch.tensor([0, 1]))],
        epoch=0,
        kd_targets=prepared,
    )
    assert loss is not None and torch.isfinite(loss)
    assert kd.last_diag["N_valid"] == 1 and kd.last_diag["N_u_zero"] == 1
    assert kd.last_diag["N_no_student_match"] == 0
    assert kd.last_diag["N_student_matched"] == 2

    # A teacher pair whose GT is absent from the student's main Hungarian
    # match is skipped and counted separately (not as "student matched").
    kd.compute(
        {"pred_logits": logits, "pred_boxes": out_boxes2},
        indices=[(torch.tensor([2]), torch.tensor([0]))],
        epoch=0,
        kd_targets=prepared,
    )
    assert kd.last_diag["N_valid"] == 1
    assert kd.last_diag["N_no_student_match"] == 1
    assert kd.last_diag["N_u_zero"] == 0
    assert kd.last_diag["N_student_matched"] == 1


def test_criterion_injects_kd_only_when_active_and_keeps_teacher_off_module_tree():
    class _Matcher:
        def __call__(self, outputs, targets, epoch=0):
            return {"indices": [(torch.tensor([2, 0]), torch.tensor([0, 1]))]}

    targets = [
        {
            "labels": torch.tensor([2, 5]),
            "boxes": torch.tensor([[0.3, 0.3, 0.2, 0.2, 0.0], [0.6, 0.6, 0.1, 0.1, 0.0]]),
        }
    ]
    logits, boxes = _make_outputs()
    outputs = {
        "pred_logits": logits,
        "pred_boxes": boxes,
        "aux_outputs": [],
        "enc_aux_outputs": [],
        "enc_meta": {"class_agnostic": False},
    }
    kd = OutputKD(_kd_cfg())
    kd._teacher = _FakeTeacher({})
    crit = DEIMCriterion(
        matcher=_Matcher(),
        weight_dict={},
        losses=[],
        num_classes=16,
        box_mode="obb",
        img_size=32,
        output_kd=kd,
    )
    losses = crit(outputs, targets, epoch=0, kd_targets=_make_records())
    assert set(losses) == {"loss_output_kd"}
    assert losses["loss_output_kd"].requires_grad
    assert kd.last_diag["det_loss"] == 0.0
    # The teacher object is never registered as a child module/parameter.
    assert "output_kd" not in dict(crit.named_children())
    assert all("teacher" not in k for k in crit.state_dict())
    # Inactive or absent KD must leave the loss dict exactly as the baseline.
    off = DEIMCriterion(
        matcher=_Matcher(),
        weight_dict={},
        losses=[],
        num_classes=16,
        box_mode="obb",
        img_size=32,
        output_kd=_kd_cfg(enabled=False, teacher_ckpt="", teacher_source=""),
    )
    assert off(outputs, targets, epoch=0) == {}
    base = DEIMCriterion(
        matcher=_Matcher(), weight_dict={}, losses=[], num_classes=16, box_mode="obb", img_size=32
    )
    assert base.output_kd is None
    assert base(outputs, targets, epoch=0) == {}


def test_a1_config_and_baseline_isolation():
    from engine.core import YAMLConfig, create

    a1 = YAMLConfig(
        str(REPO_ROOT / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_dA1_outkd.yml")
    ).global_cfg
    base = YAMLConfig(
        str(REPO_ROOT / "configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml")
    ).global_cfg
    c1 = a1["DEIMCriterion"]
    c0 = base["DEIMCriterion"]
    assert c1["output_kd"]["enabled"] is True
    assert c1["output_kd"]["teacher_source"] == "/mnt/d/cx/thired/ultralytics_update"
    assert c1["output_kd"]["teacher_ckpt"].endswith(
        "yolo11x_teacher_small_cls6_16cls_100ep_b6_ddp2_seed0/weights/best.pt"
    )
    for key in ("teacher_batch_size", "start_epoch", "warmup_epochs", "end_epoch", "lambda_cls", "lambda_geo", "tau"):
        assert key in c1["output_kd"]
    # Registry fills the new optional argument with its default on baseline.
    assert c0["output_kd"] is None
    assert c1["weight_dict"] == c0["weight_dict"]
    assert c1["losses"] == c0["losses"]
    assert c1["matcher"] == c0["matcher"]
    # Other model/data components stay baseline-equivalent.
    for key in ("DEIMTransformer", "HybridEncoder", "DINOv3STAsResAtten"):
        assert a1[key] == base[key]
    assert a1["output_dir"] != base["output_dir"]
    crit = create("DEIMCriterion", a1)
    assert isinstance(crit.output_kd, OutputKD) and crit.output_kd.enabled
    assert crit.output_kd._teacher is None
    base_crit = create("DEIMCriterion", base)
    assert base_crit.output_kd is None
    assert not any("teacher" in k for k in crit.state_dict())


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))
        self.register_buffer("base_logits", torch.zeros(1, 4, 16))
        self.register_buffer(
            "base_boxes",
            torch.tensor(
                [
                    [
                        [0.52, 0.51, 0.20, 0.16, 0.10],
                        [0.31, 0.29, 0.14, 0.12, 0.30],
                        [0.32, 0.31, 0.16, 0.12, 0.35],
                        [0.63, 0.60, 0.10, 0.14, -0.20],
                    ]
                ]
            ),
        )

    def forward(self, samples, targets=None):
        return {
            "pred_logits": self.base_logits + self.bias,
            "pred_boxes": self.base_boxes + self.bias,
            "aux_outputs": [],
            "enc_aux_outputs": [],
            "enc_meta": {"class_agnostic": False},
        }


class _Matcher:
    def __call__(self, outputs, targets, epoch=0):
        return {"indices": [(torch.tensor([2, 0]), torch.tensor([0, 1]))]}


def _run_engine_one_step(use_amp):
    import engine.solver.det_engine as de_mod

    kd = OutputKD(_kd_cfg())
    prepared = _make_records()
    calls = []

    def fake_prepare(samples, targets, epoch):
        calls.append((tuple(samples.shape), len(targets), int(epoch)))
        return prepared

    kd.prepare_targets = fake_prepare
    crit = DEIMCriterion(
        matcher=_Matcher(),
        weight_dict={},
        losses=[],
        num_classes=16,
        box_mode="obb",
        img_size=128,
        output_kd=kd,
    )
    model = _TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    samples = torch.zeros(1, 3, 128, 128)
    targets = [
        {
            "labels": torch.tensor([2, 5]),
            "boxes": torch.tensor([[0.3, 0.3, 0.2, 0.2, 0.0], [0.6, 0.6, 0.1, 0.1, 0.0]]),
        }
    ]
    loader = [(samples, targets)]
    with tempfile.TemporaryDirectory() as td:
        train_one_epoch(
            False,
            None,
            model,
            crit,
            loader,
            optimizer,
            torch.device("cpu"),
            epoch=0,
            max_optimizer_steps=1,
            output_dir=td,
            use_amp=use_amp,
        )
        diag_path = Path(td) / "output_kd_diag.jsonl"
        assert diag_path.is_file()
        recs = [json.loads(line) for line in diag_path.read_text(encoding="utf-8").splitlines() if line]
        assert len(recs) == 1
        assert recs[0]["epoch"] == 0 and recs[0]["N_valid"] == 2
        assert recs[0]["loss_kd"] > 0.0
        assert "det_loss" in recs[0]
    assert calls == [((1, 3, 128, 128), 1, 0)]
    assert model.bias.detach().abs().item() > 0.0
    assert _get_output_kd(crit) is kd


def test_engine_non_amp_calls_kd_and_writes_diag():
    _run_engine_one_step(use_amp=False)


def test_engine_amp_calls_kd_and_writes_diag():
    _run_engine_one_step(use_amp=True)


def test_prepare_helper_is_inactive_until_start_epoch():
    kd = OutputKD(_kd_cfg(start_epoch=5, warmup_epochs=0, end_epoch=10))
    called = []
    kd.prepare_targets = lambda samples, targets, epoch: called.append(epoch) or _make_records()
    crit = nn.Module()
    crit.output_kd = kd
    assert _prepare_output_kd(crit, torch.zeros(1, 3, 8, 8), [{}], epoch=4) == {}
    assert called == []
    assert kd._teacher is None
    assert set(_prepare_output_kd(crit, torch.zeros(1, 3, 8, 8), [{}], epoch=5)) == {"kd_targets"}
    assert called == [5]
