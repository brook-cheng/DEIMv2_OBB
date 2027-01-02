#!/usr/bin/env python3
"""Structural contract checks for configs/custom_obb/work_cls5.

Usage (from repo root):
    python tools/analysis/jyz/verify_work_cls5_configs.py

Checks:
  * baseline loads through engine.core.yaml_utils.load_config and keeps the
    DOTA small_cls6 baseline recipe on the business 5-class / 960 data;
  * every ablation inherits the baseline and changes only its own parameters;
  * no 1024 pixel-scale overrides remain in the expanded work_cls5 configs;
  * dA1 output_kd keeps the DOTA loss/geometry hyper-parameters, while its
    60-epoch KD window is scaled to start 27 / warmup 3 / end 60 and its
    teacher class names follow work_cls5 classes.txt;
  * hosts/{168,165,local}.yml resolve all three host-specific data/teacher
    paths without leaving the 168 data path behind on 165 or local.
"""

import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from engine.core.yaml_utils import load_config  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_work_cls5_configs as prep  # noqa: E402

CFG_DIR = REPO / "configs/custom_obb/work_cls5"
BASE_NAME = "wcls5_baseline.yml"
CLASS_NAMES = [
    "jyz_pin",
    "jyz_shackle",
    "drop_outfuse",
    "surgearreste_outfuse",
    "surgearreste",
]
REMOTE_DATA = (
    "/data/lyj_dir/yolo_train/train_dataset/ShiGongYanShou/"
    "绝缘子熔断器隔离开关避雷器合并_5类消融_surgearreste1500_20261231_obb"
)
HOST_EXPECTED = {
    "168": {
        "data_root": REMOTE_DATA,
        "teacher_source": "/home/cx/cx_dir/projects/model_research/yolo11_teacher/ultralytics_update",
    },
    "165": {
        "data_root": "/mnt/disk8t/cx_dir/data/datasets/绝缘子熔断器隔离开关避雷器合并_5类消融_surgearreste1500_20261231_obb",
        "teacher_source": "/mnt/disk8t/cx_dir/third/ultralytics_update_work_cls5",
    },
    "local": {
        "data_root": "/mnt/d/project_data/model_test/deimv2_obb_train_data/绝缘子熔断器隔离开关避雷器合并_5类消融_surgearreste1500_20261231_obb",
        "teacher_source": "/mnt/d/cx/thired/ultralytics_update",
    },
}

# 每条派生配置的 output_dir 与相对公共基线的精确差异（扁平点号路径）。
EXPECTED = {
    "wcls5_d1_sch1.yml": {
        "output_dir": "./outputs/work_cls5_d1_sch1_960_90ep",
        "DEIM.resampler": "ResizerNet",
        "ResizerNet.out_size": 960,
        "ResizerNet.filters": 16,
        "ResizerNet.num_repvgg_blocks": 1,
    },
    "wcls5_d1_sch2.yml": {
        "output_dir": "./outputs/work_cls5_d1_sch2_960_90ep",
        "DEIM.resampler": "ResamplerNet",
        "ResamplerNet.out_size": 960,
        "ResamplerNet.density_size": 256,
        "ResamplerNet.filters": 24,
        "ResamplerNet.sigma_k": 16.0,
        "ResamplerNet.prior": "gaussian",
        "ResamplerNet.prior_beta": 0.5,
        "ResamplerNet.prior_raster_size": 512,
        "ResamplerNet.boundary_blur_sigma": 1.0,
        "ResamplerNet.box_iters": 10,
        "DEIMCriterion.weight_dict.loss_density": 100.0,
    },
    "wcls5_d2_tinyformer.yml": {
        "output_dir": "./outputs/work_cls5_d2_tinyformer_960_90ep",
        "DINOv3STAsResAtten.return_4scale": True,
        "DEIM.encoder": "PBMHybridEncoder",
        "DEIM.resampler": None,
        "PBMHybridEncoder.in_channels": [64, 192, 192, 192],
        "PBMHybridEncoder.feat_strides": [4, 8, 16, 32],
        "PBMHybridEncoder.out_indices": [1, 2, 3],
        "PBMHybridEncoder.hidden_dim": 192,
        "PBMHybridEncoder.dim_feedforward": 512,
        "PBMHybridEncoder.nhead": 8,
        "PBMHybridEncoder.num_encoder_layers": 1,
        "PBMHybridEncoder.use_encoder_idx": [3],
        "PBMHybridEncoder.depth_mult": 0.67,
        "PBMHybridEncoder.expansion": 0.34,
        "PBMHybridEncoder.fuse_op": "sum",
    },
    "wcls5_d2_redhf.yml": {
        "output_dir": "./outputs/work_cls5_d2_redhf_960_90ep",
        "DINOv3STAsResAtten.return_4scale": True,
        "DEIM.resampler": None,
        "DEIM.redhf": "ReDHF",
        "DEIMTransformer.mem_num_levels": 4,
        "DEIMTransformer.mem_num_points": [8, 4, 4, 4],
        "DEIMCriterion.weight_dict.loss_egss": 1.0,
        "DEIMCriterion.egss_stride": 8,
        "DEIMCriterion.egss_r_min": 0.0,
        "DEIMCriterion.egss_r_max": 8.0,
        "DEIMCriterion.egss_cls_weight": 1.0,
        "DEIMCriterion.egss_reg_weight": 0.1,
        "DEIMCriterion.egss_cls_alpha": 0.25,
        "DEIMCriterion.egss_cls_gamma": 2.0,
        "ReDHF.hidden_dim": 192,
        "ReDHF.c1_channels": 64,
        "ReDHF.num_heads": 8,
        "ReDHF.num_points": 8,
        "ReDHF.p1_expansion": 1.0,
        "ReDHF.p1_depth_mult": 1.0,
        "ReDHF.residual": True,
        "ReDHF.act": "silu",
        "ReDHF.egss_enabled": True,
        "ReDHF.fsqi_enabled": True,
        "ReDHF.egss_num_convs": 2,
        "ReDHF.egss_cls_prior_prob": 0.01,
    },
    "wcls5_d3_qrefiner.yml": {
        "output_dir": "./outputs/work_cls5_d3_qrefiner_960_90ep",
        "DEIMTransformer.query_refiner": True,
        "DEIMTransformer.query_refiner_act": "silu",
    },
    "wcls5_d4_gauss.yml": {
        "output_dir": "./outputs/work_cls5_d4_gauss_960_90ep",
        "DEIMCriterion.weight_dict.loss_gaussian": 2,
        "DEIMCriterion.use_gaussian_loss": True,
        "DEIMCriterion.gaussian_size_norm": 0.03,
        "DEIMCriterion.matcher.cost_gaussian": 2.0,
        "DEIMCriterion.matcher.gaussian_size_norm": 0.03,
    },
    "wcls5_d5_dpgs.yml": {
        "output_dir": "./outputs/work_cls5_d5_dpgs_960_90ep",
        "DEIMTransformer.tiny_query_quota": True,
        "DEIMTransformer.tiny_query_ratio": 0.25,
        "DEIMTransformer.tiny_query_size_threshold": 0.08,
    },
    "wcls5_d6_tasi.yml": {
        "output_dir": "./outputs/work_cls5_d6_tasi_960_90ep",
        "DEIMTransformer.tiny_patch_inject": True,
        "DEIMTransformer.tiny_patch_level": 0,
        "DEIMTransformer.tiny_patch_kernel": 3,
        "DEIMTransformer.tiny_patch_act": "silu",
    },
    "wcls5_d7_hfsp.yml": {
        "output_dir": "./outputs/work_cls5_d7_hfsp_960_90ep",
        "DEIM.hfsp": "HFSPAdapter",
        "HFSPAdapter.hidden_dim": 192,
        "HFSPAdapter.num_levels": 3,
        "HFSPAdapter.kernel_size": 5,
        "HFSPAdapter.reduction": 4,
        "HFSPAdapter.act": "silu",
        "HFSPAdapter.zero_init": True,
        "HFSPAdapter.use_fusion": True,
        "HFSPAdapter.use_sdp": True,
    },
    "wcls5_d8_fbrt.yml": {
        "output_dir": "./outputs/work_cls5_d8_fbrt_960_90ep",
        "DEIM.fbrt": "FBRTAdapter",
        "FBRTAdapter.hidden_dim": 192,
        "FBRTAdapter.num_levels": 3,
        "FBRTAdapter.kernel_sizes": [1, 3, 5],
        "FBRTAdapter.reduction": 4,
        "FBRTAdapter.act": "silu",
        "FBRTAdapter.zero_init": True,
        "FBRTAdapter.use_complement": True,
        "FBRTAdapter.use_fusion": True,
    },
}

EXPECTED_DA1 = {
    "enabled": True,
    "teacher_source": "/home/cx/cx_dir/projects/model_research/yolo11_teacher/ultralytics_update",
    "teacher_class_names": CLASS_NAMES,
    "teacher_batch_size": 2,
    "start_epoch": 27,
    "warmup_epochs": 3,
    "end_epoch": 60,
    "lambda_cls": 2.0,
    "lambda_geo": 1.0,
    "tau": 2.0,
    "probiou_power": 1.0,
    "lambda_l1": 0.5,
    "lambda_angle": 0.0,
    "use_angle_loss": False,
    "weight_size": True,
    "size_ref_px": 16.0,
    "size_alpha": 1.0,
    "size_max": 4.0,
    "require_teacher_class": True,
    "teacher_quality_gamma": 1.0,
    "soft_weight_norm": True,
    "eps": 0.0001,
    "max_targets_per_gt": 1,
    "diag_interval": 50,
}


def flatten(value, prefix=""):
    out = {}
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "__include__":
                continue
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(item, dict):
                out.update(flatten(item, path))
            else:
                out[path] = item
    else:
        out[prefix] = value
    return out


def find_scalar(value, target, prefix=""):
    hits = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "__include__":
                continue
            path = f"{prefix}.{key}" if prefix else key
            hits.extend(find_scalar(item, target, path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            hits.extend(find_scalar(item, target, f"{prefix}[{index}]"))
    elif isinstance(value, str) and value == str(target):
        hits.append(prefix)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == target:
            hits.append(prefix)
    return hits


class Checker:
    def __init__(self):
        self.failures = []
        self.passed = 0

    def check(self, cond, msg):
        if cond:
            self.passed += 1
        else:
            self.failures.append(msg)

    def equal(self, actual, expected, msg):
        self.check(actual == expected, f"{msg}: got {actual!r}, expected {expected!r}")


def main():
    ck = Checker()
    base_path = CFG_DIR / BASE_NAME
    ck.check(base_path.is_file(), f"missing {BASE_NAME}")
    base = load_config(str(base_path))
    flat_base = flatten(base)

    # 1) classes
    classes = (CFG_DIR / "classes.txt").read_text(encoding="utf-8").splitlines()
    ck.equal([c.strip() for c in classes if c.strip()], CLASS_NAMES, "classes.txt")

    # 2) baseline constants
    expected_base = {
        "comet_project_name": "deimv2_obb_work_cls5",
        "eval_spatial_size": [960, 960],
        "checkpoint_freq": 10,
        "num_classes": 5,
        "epoches": 60,
        "warmup_iter": 6,
        "flat_epoch": 30,
        "no_aug_epoch": 12,
        "early_stopping.enabled": False,
        "early_stopping.metric": "mAP50_95",
        "early_stopping.restore_best": True,
        "train_dataloader.total_batch_size": 4,
        "train_dataloader.num_workers": 2,
        "train_dataloader.dataset.type": "DotaDataset",
        "train_dataloader.dataset.cache_images": "none",
        "train_dataloader.dataset.cache_ram": 0,
        "train_dataloader.dataset.img_folder": REMOTE_DATA + "/images/train",
        "train_dataloader.dataset.ann_folder": REMOTE_DATA + "/labels/train",
        "train_dataloader.dataset.classes_file": "./configs/custom_obb/work_cls5/classes.txt",
        "train_dataloader.dataset.format": "YOLO-OBB",
        "train_dataloader.collate_fn.base_size": 960,
        "train_dataloader.collate_fn.mixup_prob": 0.5,
        "train_dataloader.collate_fn.mixup_epochs": [6, 12],
        "train_dataloader.collate_fn.stop_epoch": 26,
        "train_dataloader.collate_fn.copyblend_prob": 0.5,
        "train_dataloader.collate_fn.copyblend_epochs": [12, 26],
        "train_dataloader.collate_fn.base_size_repeat": None,
        "val_dataloader.total_batch_size": 2,
        "val_dataloader.num_workers": 2,
        "val_dataloader.dataset.type": "DotaDataset",
        "val_dataloader.dataset.cache_images": "none",
        "val_dataloader.dataset.cache_ram": 0,
        "val_dataloader.dataset.img_folder": REMOTE_DATA + "/images/val",
        "val_dataloader.dataset.ann_folder": REMOTE_DATA + "/labels/val",
        "val_dataloader.dataset.classes_file": "./configs/custom_obb/work_cls5/classes.txt",
        "val_dataloader.dataset.format": "YOLO-OBB",
        "val_dataloader.shuffle": False,
        "DINOv3STAsResAtten.name": "dinov3_vits16",
        "DINOv3STAsResAtten.weights_path": "./ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
        "DINOv3STAsResAtten.interaction_indexes": [],
        "DINOv3STAsResAtten.finetune": False,
        "DINOv3STAsResAtten.conv_inplane": 64,
        "DINOv3STAsResAtten.hidden_dim": 192,
        "DINOv3STAsResAtten.adapter_type": "sta",
        "DEIM.backbone": "DINOv3STAsResAtten",
        "DEIM.encoder": "HybridEncoder",
        "DEIM.decoder": "DEIMTransformer",
        "HybridEncoder.in_channels": [192, 192, 192],
        "HybridEncoder.hidden_dim": 192,
        "HybridEncoder.dim_feedforward": 512,
        "DEIMTransformer.feat_channels": [192, 192, 192],
        "DEIMTransformer.hidden_dim": 192,
        "DEIMTransformer.dim_feedforward": 512,
        "DEIMTransformer.box_mode": "obb",
        "DEIMTransformer.angle_rep": 3,
        "PostProcessor.box_mode": "obb",
        "PostProcessor.aug_size": 960,
        "optimizer.type": "AdamW",
        "optimizer.lr": 0.0005,
        "optimizer.betas": [0.9, 0.999],
        "optimizer.weight_decay": 0.000125,
        "DEIMCriterion.weight_dict.loss_mal": 2,
        "DEIMCriterion.weight_dict.loss_bbox": 5,
        "DEIMCriterion.weight_dict.loss_probiou": 5,
        "DEIMCriterion.weight_dict.loss_angle": 3,
        "DEIMCriterion.weight_dict.loss_kld": 2,
        "DEIMCriterion.weight_dict.loss_fgl": 0.15,
        "DEIMCriterion.weight_dict.loss_ddf": 1.5,
        "DEIMCriterion.losses": ["mal", "boxes", "local"],
        "DEIMCriterion.use_yolo_probiou": True,
        "DEIMCriterion.use_yolo_angle": True,
        "DEIMCriterion.keep_kld": True,
        "DEIMCriterion.angle_lambda": 3.0,
        "DEIMCriterion.gamma": 1.0,
        "DEIMCriterion.alpha": 0.75,
        "DEIMCriterion.reg_max": 32,
        "DEIMCriterion.box_mode": "obb",
        "DEIMCriterion.obbox_rep_dim": 5,
        "DEIMCriterion.img_size": 960,
        "DEIMCriterion.matcher.type": "HungarianMatcher",
        "DEIMCriterion.matcher.weight_dict.cost_class": 2,
        "DEIMCriterion.matcher.weight_dict.cost_bbox": 5,
        "DEIMCriterion.matcher.weight_dict.cost_probiou": 5,
        "DEIMCriterion.matcher.weight_dict.cost_angle": 3,
        "DEIMCriterion.matcher.weight_dict.cost_chamfer": 2,
        "DEIMCriterion.matcher.weight_dict.late_cost_bbox": 0.25,
        "DEIMCriterion.matcher.angle_order_alpha": 1.0,
        "DEIMCriterion.matcher.alpha": 0.25,
        "DEIMCriterion.matcher.gamma": 2.0,
        "DEIMCriterion.matcher.change_matcher": False,
        "DEIMCriterion.matcher.iou_order_alpha": 4.0,
        "DEIMCriterion.matcher.matcher_change_epoch": 112,
        "DEIMCriterion.matcher.box_mode": "obb",
        "DEIMCriterion.matcher.img_size": 960,
    }
    for key, want in expected_base.items():
        ck.equal(flat_base.get(key), want, f"baseline {key}")
    ck.equal(flat_base.get("output_dir"), "./outputs/work_cls5_baseline_960_90ep", "baseline output_dir")
    ck.check("ResizerNet" not in base and "ResamplerNet" not in base, "baseline must not carry resampler configs")
    ck.check("PBMHybridEncoder" not in base and "ReDHF" not in base, "baseline must not carry D2 configs")
    train_ops = base["train_dataloader"]["dataset"]["transforms"]["ops"]
    val_ops = base["val_dataloader"]["dataset"]["transforms"]["ops"]
    for label, ops in (("train", train_ops), ("val", val_ops)):
        resize = [op for op in ops if op.get("type") == "OBBResize"]
        boxes = [op for op in ops if op.get("type") == "OBBConvertBoxes"]
        ck.check(len(resize) == 1 and resize[0].get("size") == [960, 960], f"{label} OBBResize must be [960,960]")
        ck.check(len(boxes) == 1 and boxes[0].get("img_size") == [960, 960], f"{label} OBBConvertBoxes img_size must be [960,960]")
        ck.check(not any(op.get("type") == "Mosaic" for op in ops), f"{label} must not include Mosaic")
    ck.equal(
        base["train_dataloader"]["dataset"]["transforms"]["policy"],
        {"name": "stop_epoch", "epoch": [6, 12, 26], "ops": ["RandomPhotometricDistort", "OBBZoomOut", "OBBIoUCrop"]},
        "train policy",
    )
    ck.check(len([op for op in train_ops if op.get("type") == "OBBSanitize"]) == 2, "train has two OBBSanitize ops")
    ck.check(len(base["optimizer"]["params"]) == 3, "optimizer must keep three parameter groups")
    ck.check(
        base["optimizer"]["params"][0].get("lr") == 1e-5
        and base["optimizer"]["params"][1].get("weight_decay") == 0.0
        and base["optimizer"]["params"][2].get("weight_decay") == 0.0,
        "optimizer group lr/weight_decay contract",
    )

    # 3) variants: inheritance, raw keys, exact diff
    allowed_top = {
        "wcls5_d1_sch1.yml": {"__include__", "output_dir", "DEIM", "ResizerNet"},
        "wcls5_d1_sch2.yml": {"__include__", "output_dir", "DEIM", "ResamplerNet", "DEIMCriterion"},
        "wcls5_d2_tinyformer.yml": {"__include__", "output_dir", "DINOv3STAsResAtten", "DEIM", "PBMHybridEncoder"},
        "wcls5_d2_redhf.yml": {"__include__", "output_dir", "DINOv3STAsResAtten", "DEIM", "DEIMTransformer", "DEIMCriterion", "ReDHF"},
        "wcls5_d3_qrefiner.yml": {"__include__", "output_dir", "DEIMTransformer"},
        "wcls5_d4_gauss.yml": {"__include__", "output_dir", "DEIMCriterion"},
        "wcls5_d5_dpgs.yml": {"__include__", "output_dir", "DEIMTransformer"},
        "wcls5_d6_tasi.yml": {"__include__", "output_dir", "DEIMTransformer"},
        "wcls5_d7_hfsp.yml": {"__include__", "output_dir", "DEIM", "HFSPAdapter"},
        "wcls5_d8_fbrt.yml": {"__include__", "output_dir", "DEIM", "FBRTAdapter"},
        "wcls5_dA1_outkd.yml": {"__include__", "output_dir", "DEIMCriterion"},
    }
    loaded = {}
    warnings = []
    for name, expected in EXPECTED.items():
        path = CFG_DIR / name
        ck.check(path.is_file(), f"missing {name}")
        if not path.is_file():
            continue
        raw = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.Loader)
        ck.equal(raw.get("__include__"), ["wcls5_baseline.yml"], f"{name} include")
        ck.equal(set(raw.keys()), allowed_top[name], f"{name} top-level override keys")
        cfg = load_config(str(path))
        loaded[name] = cfg
        flat = flatten(cfg)
        actual_diff = {
            key: flat.get(key)
            for key in set(flat_base) | set(flat)
            if (key in flat) != (key in flat_base)
            or (key in flat and flat[key] != flat_base.get(key))
        }
        if actual_diff != expected:
            missing = {k: expected.get(k) for k in set(expected) - set(actual_diff)}
            extra = {k: actual_diff.get(k) for k in set(actual_diff) - set(expected)}
            wrong = {
                k: {"got": actual_diff.get(k), "want": expected.get(k)}
                for k in set(actual_diff) & set(expected)
                if actual_diff.get(k) != expected.get(k)
            }
            ck.check(False, f"{name} effective diff mismatch missing={missing} extra={extra} wrong={wrong}")
        else:
            ck.check(True, f"{name} effective diff")
        ck.equal(cfg.get("num_classes"), 5, f"{name} num_classes")
        ck.equal(cfg.get("eval_spatial_size"), [960, 960], f"{name} eval_spatial_size")
        ck.equal(cfg.get("epoches"), 60, f"{name} epoches")
        ck.equal(cfg["PostProcessor"].get("aug_size"), 960, f"{name} PostProcessor.aug_size")
        ck.equal(cfg["DEIMCriterion"].get("img_size"), 960, f"{name} criterion img_size")
        ck.equal(cfg["DEIMCriterion"]["matcher"].get("img_size"), 960, f"{name} matcher img_size")
        ck.equal(
            flatten(cfg).get("train_dataloader.collate_fn.base_size"), 960, f"{name} collate base_size"
        )
    ck.equal(set(EXPECTED) | {"wcls5_dA1_outkd.yml"}, {p.name for p in CFG_DIR.glob("wcls5_*.yml") if p.name != BASE_NAME}, "variant file set")

    # 4) dA1: scaled 60-epoch KD window + work_cls5 teacher class contract
    da1_path = CFG_DIR / "wcls5_dA1_outkd.yml"
    da1_ready = False
    if da1_path.is_file():
        raw = yaml.load(da1_path.read_text(encoding="utf-8"), Loader=yaml.Loader)
        ck.equal(raw.get("__include__"), ["wcls5_baseline.yml"], "dA1 include")
        ck.equal(set(raw.keys()), allowed_top["wcls5_dA1_outkd.yml"], "dA1 top-level override keys")
        cfg = load_config(str(da1_path))
        loaded["wcls5_dA1_outkd.yml"] = cfg
        okd = cfg["DEIMCriterion"]["output_kd"]
        reference = load_config(
            str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_dA1_outkd.yml")
        )["DEIMCriterion"]["output_kd"]
        ck.equal(reference.get("start_epoch"), 41, "DOTA dA1 reference start_epoch")
        ck.equal(reference.get("warmup_epochs"), 5, "DOTA dA1 reference warmup_epochs")
        ck.equal(reference.get("end_epoch"), 90, "DOTA dA1 reference end_epoch")
        for key, want in reference.items():
            if key in ("teacher_ckpt", "teacher_source", "start_epoch", "warmup_epochs", "end_epoch"):
                continue
            ck.equal(okd.get(key), want, f"dA1 output_kd.{key} vs DOTA reference")
        ck.equal(okd.get("start_epoch"), 27, "dA1 60ep start_epoch")
        ck.equal(okd.get("warmup_epochs"), 3, "dA1 60ep warmup_epochs")
        ck.equal(okd.get("end_epoch"), 60, "dA1 60ep end_epoch")
        ck.check(okd["end_epoch"] == cfg["epoches"], "dA1 end_epoch equals baseline epoches")
        ck.equal(okd.get("start_epoch"), okd["end_epoch"] // 2 - 3, "dA1 start_epoch is 27 for 60ep")
        ck.equal(okd.get("teacher_ckpt"), "./ckpts/work_cls5_yolo11x_obb_teacher_best.pt", "dA1 teacher_ckpt placeholder")
        ck.equal(
            okd.get("teacher_source"),
            "/home/cx/cx_dir/projects/model_research/yolo11_teacher/ultralytics_update",
            "dA1 teacher_source (168)",
        )
        ck.equal(okd.get("teacher_class_names"), CLASS_NAMES, "dA1 teacher_class_names")
        ck.check(
            set(okd) == set(reference) | {"teacher_class_names"},
            "dA1 output_kd key set equals DOTA reference + teacher_class_names",
        )
        da1_ready = (REPO / okd["teacher_ckpt"]).is_file()
        if not da1_ready:
            warnings.append(
                "dA1 blocked: ckpts/work_cls5_yolo11x_obb_teacher_best.pt does not exist; "
                "copy the 165 5-class 960 YOLO11x-OBB teacher best.pt before launch"
            )

    # 5) no leftover 1024 pixel-scale values in any expanded config
    for name, cfg in loaded.items():
        hits = find_scalar(cfg, 1024)
        ck.check(not hits, f"{name} has leftover 1024 values at {hits}")

    # 6) hosts: all three machines resolve to their own data and teacher paths
    ck.equal(set(prep.available_config_names()), set(EXPECTED) | {BASE_NAME, "wcls5_dA1_outkd.yml"}, "config file set")
    for host, want in HOST_EXPECTED.items():
        host_path = CFG_DIR / "hosts" / f"{host}.yml"
        ck.check(host_path.is_file(), f"missing host config {host}.yml")
        if not host_path.is_file():
            continue
        host_info = prep.load_host(host)
        ck.equal(host_info.get("data_root"), want["data_root"], f"{host} data_root")
        ck.equal(host_info.get("teacher_source"), want["teacher_source"], f"{host} teacher_source")
        for name in prep.available_config_names():
            cfg = prep.resolve_config(name, host, host_info=host_info)
            flat = flatten(cfg)
            for split in ("train", "val"):
                ck.equal(
                    flat.get(f"{split}_dataloader.dataset.img_folder"),
                    want["data_root"] + f"/images/{split}",
                    f"{host} {name} {split} img_folder",
                )
                ck.equal(
                    flat.get(f"{split}_dataloader.dataset.ann_folder"),
                    want["data_root"] + f"/labels/{split}",
                    f"{host} {name} {split} ann_folder",
                )
            ck.equal(cfg.get("num_classes"), 5, f"{host} {name} num_classes")
            ck.equal(cfg.get("epoches"), 60, f"{host} {name} epoches")
            ck.check("__include__" not in cfg, f"{host} {name} expanded config is standalone")
            if name == "wcls5_dA1_outkd.yml":
                okd = cfg["DEIMCriterion"]["output_kd"]
                ck.equal(okd.get("teacher_source"), want["teacher_source"], f"{host} {name} teacher_source")
                ck.equal(okd.get("teacher_ckpt"), "./ckpts/work_cls5_yolo11x_obb_teacher_best.pt", f"{host} {name} teacher_ckpt")
                ck.equal(okd.get("teacher_class_names"), CLASS_NAMES, f"{host} {name} teacher_class_names")
                ck.equal(okd.get("start_epoch"), 27, f"{host} {name} start_epoch")
                ck.equal(okd.get("warmup_epochs"), 3, f"{host} {name} warmup_epochs")
                ck.equal(okd.get("end_epoch"), 60, f"{host} {name} end_epoch")
            else:
                ck.check("output_kd" not in cfg["DEIMCriterion"], f"{host} {name} must not carry output_kd")
            if host != "168":
                ck.check(
                    all(not (isinstance(v, str) and REMOTE_DATA in v) for v in flat.values()),
                    f"{host} {name} must not keep 168 data path",
                )

    if ck.failures:
        print(f"WORK_CLS5_CONFIG_CHECK_FAILED passed={ck.passed} failed={len(ck.failures)}")
        for failure in ck.failures:
            print(" -", failure)
        return 1
    # ``loaded`` holds the 10 EXPECTED variants plus dA1; baseline is the 12th.
    total_configs = len(loaded) + 1
    runnable = len(loaded) + int(da1_ready)
    blocked = 0 if da1_ready else 1
    print(
        f"WORK_CLS5_CONFIG_CHECK_OK passed={ck.passed} configs={total_configs} "
        f"runnable={runnable} blocked={blocked}"
    )
    for warning in warnings:
        print("WARNING:", warning)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
