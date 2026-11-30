"""Head-only training entry: freeze everything except decoder.dec_bbox_head[0..5].

Usage (on the training server, GPU 1 only):
  CUDA_VISIBLE_DEVICES=1 python tools/analysis/dota_study/head_only/train_head_only.py \
    --tuning outputs/dota15_sp_ft_rep3/best_stg2.pth \
    --output-dir outputs/head_only_rep3 \
    --epoches 20

Key design:
  * Load base config sp_ft_rep3.yml, override epoches / output_dir / lr via -u style dict.
  * Build the DetSolver, which loads the tuning checkpoint inside BaseSolver.__init__
    (before freezing), so ALL weights start from the given checkpoint.
  * After solver construction, freeze every parameter EXCEPT those whose name
    contains "dec_bbox_head". The optimizer is built later in solver.train() via
    YAMLConfig.get_optim_params, which only collects requires_grad=True params,
    so it will contain ONLY the bbox heads.
  * EMA would still track all params, but frozen params never change, so it is
    harmless; we leave EMA as-is for checkpoint compatibility.
  * dec_angle_head / dec_score_head / pre_bbox_head / query heads stay frozen,
    so any val change is attributable purely to the box regression heads.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

# scripts live at tools/analysis/dota_study/head_only/ -> repo root is parents[4];
# fall back to an env override so a stale remote copy can still be launched via PYTHONPATH.
_env_repo = os.environ.get("DSH_REPO_ROOT")
if _env_repo:
    REPO = Path(_env_repo)
else:
    REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from engine.core import YAMLConfig, yaml_utils  # noqa: E402
from engine.solver import TASKS  # noqa: E402
from engine.misc import dist_utils  # noqa: E402


def freeze_except_bbox_heads(model: torch.nn.Module) -> dict:
    """Freeze all params except decoder.dec_bbox_head.*; return a summary."""
    trainable, frozen = [], 0
    for name, p in model.named_parameters():
        if "dec_bbox_head" in name:
            p.requires_grad_(True)
            trainable.append(name)
        else:
            p.requires_grad_(False)
            frozen += 1
    assert trainable, "no dec_bbox_head params found — abort"
    return {
        "n_trainable_tensors": len(trainable),
        "n_frozen_tensors": frozen,
        "trainable_names": trainable,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default="configs/custom_obb/dota15/sp_ft_rep3.yml")
    ap.add_argument("-t", "--tuning", required=True)
    ap.add_argument("--output-dir", default="outputs/head_only_rep3")
    ap.add_argument("--epoches", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="base LR for the head-only optimizer (default 1e-4)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--bs", type=int, default=None,
                    help="override train_dataloader.total_batch_size (for bs probe)")
    ap.add_argument("--workers", type=int, default=None,
                    help="override train/val dataloader num_workers")
    ap.add_argument("--val-every", type=int, default=1,
                    help="run full validation only every N epochs (reuse last stats otherwise)")
    args = ap.parse_args()

    dist_utils.setup_distributed(0, "builtin", seed=args.seed)

    # Build config with overrides (no training-data / loss changes)
    update = {
        "tuning": args.tuning,
        "output_dir": args.output_dir,
        "epoches": args.epoches,
        "lr": args.lr,
        "device": args.device,
    }
    cfg = YAMLConfig(args.config, **update)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    # The bbox-head params fall into the optimizer's DEFAULT group (they match no
    # dedicated regex), so override optimizer.lr directly. This is the only LR
    # that affects the trainable set.
    cfg.yaml_cfg["optimizer"]["lr"] = args.lr
    print(f"[head-only] optimizer.lr set to {args.lr}")
    if args.bs is not None:
        cfg.yaml_cfg["train_dataloader"]["total_batch_size"] = args.bs
        cfg.yaml_cfg["val_dataloader"]["total_batch_size"] = args.bs
        print(f"[head-only] batch size overridden to {args.bs}")
    if args.workers is not None:
        cfg.yaml_cfg["train_dataloader"]["num_workers"] = args.workers
        cfg.yaml_cfg["val_dataloader"]["num_workers"] = args.workers
        print(f"[head-only] num_workers overridden to {args.workers}")

    # --- validation frequency control (A in the perf plan) -----------------
    # det_solver calls evaluate() unconditionally each epoch. Monkey-patch it
    # so only every N-th call actually runs full validation; other epochs
    # reuse the last real stats (safe: early_stopping is disabled in this cfg,
    # and reused stats never exceed the recorded best, so no spurious checkpoint).
    if args.val_every > 1:
        import engine.solver.det_solver as ds
        _orig_evaluate = ds.evaluate
        _state = {"call": 0, "stats": None, "evaluator": None}

        def _throttled_evaluate(*a, **kw):
            _state["call"] += 1
            if _state["call"] == 1 or (_state["call"] - 1) % args.val_every == 0:
                s, e = _orig_evaluate(*a, **kw)
                _state["stats"], _state["evaluator"] = s, e
                print(f"[val-throttle] call {_state['call']}: REAL validation")
                return s, e
            print(f"[val-throttle] call {_state['call']}: reused (skip)")
            return _state["stats"], _state["evaluator"]

        ds.evaluate = _throttled_evaluate
        print(f"[head-only] validation throttled to every {args.val_every} epochs")

    solver = TASKS[cfg.yaml_cfg["task"]](cfg)

    # Model + tuning state are materialized in BaseSolver._setup(), which is
    # also called again inside fit()->train(). Call it here first so we can
    # freeze AFTER the tuning checkpoint is loaded; fit()'s second _setup()
    # re-binds the same model object, so the freeze persists.
    solver._setup()
    raw_model = dist_utils.de_parallel(solver.model)
    info = freeze_except_bbox_heads(raw_model)
    print("[head-only] freeze summary:",
          {k: v for k, v in info.items() if k != "trainable_names"})
    print("[head-only] first trainable:", info["trainable_names"][:3])

    # Sanity: optimizer must only see bbox-head params once built in train()
    solver.fit()


if __name__ == "__main__":
    main()
