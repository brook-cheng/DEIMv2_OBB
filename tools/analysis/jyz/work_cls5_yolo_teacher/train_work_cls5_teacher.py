#!/usr/bin/env python3
"""Train work_cls5 YOLO11x-OBB teacher for the 165 ablation (5 classes, 960px).

The script forces ``ultralytics`` imports from the caller's source checkout
(default on 165: ``/home/cx/cx_dir/third/ultralytics_update``) and never
modifies that checkout. Use the 165 ``ultralytics`` conda env or the wrapper
``train_work_cls5_yolo11x_obb_165.sh``.

Official ``yolo11x-obb.pt`` starts with 15 DOTA classes; when trained with the
5-class work_cls5 YAML the trainer replaces the OBB head for ``nc=5``. The
work_cls5 classes are unrelated to DOTA, so class-name mapping does not apply;
all head rows are newly initialized.

Example:
  python tools/analysis/jyz/work_cls5_yolo_teacher/train_work_cls5_teacher.py \
      --epochs 100 --imgsz 960 --batch 4 --workers 4 --device 0 \
      --name work_cls5_yolo11x_obb_teacher_960_100ep_seed0
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _default_repo_root() -> Path:
    for candidate in (
        Path("/home/cx/cx_dir/third/ultralytics_update"),
        HERE.parent / "ultralytics_update",
        HERE / "ultralytics_update",
    ):
        if (candidate / "ultralytics" / "__init__.py").is_file():
            return candidate.resolve()
    return Path("/home/cx/cx_dir/third/ultralytics_update").resolve()


REPO_ROOT = Path(os.environ.get("ULTRALYTICS_REPO", str(_default_repo_root()))).resolve()
# Must be before importing ultralytics anywhere in this process.
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402

KNOWN_WEIGHT_SHA256 = "1461342db1ce0f35c755278303febd1174604ccc375110076fa0ac155231b6a0"


def str2bool(value: str) -> bool:
    if isinstance(value, bool):
        return value
    v = str(value).strip().lower()
    if v in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if v in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got {value!r}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=Path(os.environ.get(
                       "YOLO11X_OBB_WEIGHTS",
                       "/mnt/disk8t/cx_dir/usb/lyj_dir/ultralytics_8.3.49_ubuntu/yolo11x-obb.pt")),
                   help="pretrained .pt (default: 165 official yolo11x-obb.pt)")
    p.add_argument("--data", type=Path, default=HERE / "work_cls5_165.yaml", help="Ultralytics dataset YAML")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default="0", help="CUDA device index/string; benchmark script targets one GPU")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--project", type=Path, default=HERE.parents[3] / "outputs")
    p.add_argument("--name", default="work_cls5_yolo11x_obb_teacher_960_100ep_seed0",
                   help="run name (single path component, used under --project)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--patience", type=int, default=100, help="early-stop patience; >=epochs means no early stop")
    p.add_argument("--close-mosaic", type=int, default=10)
    p.add_argument("--optimizer", default="auto")
    p.add_argument("--plots", type=str2bool, default=False)
    p.add_argument("--amp", type=str2bool, default=True)
    p.add_argument("--val", type=str2bool, default=True)
    p.add_argument("--cache", type=str2bool, default=False)
    p.add_argument("--save-period", type=int, default=10, help="checkpoint period in epochs (-1 disables)")
    p.add_argument("--exist-ok", action="store_true")
    p.add_argument("--resume", type=Path, default=None, help="resume from an Ultralytics last.pt (stored args are used)")
    args = p.parse_args()
    if Path(args.name).name != args.name or not args.name:
        p.error("--name must be a single path component")
    return args


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(repo: Path) -> dict:
    def run(*cmd: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(repo), *cmd], capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception as exc:  # pragma: no cover - diagnostics only
            return f"<error: {exc}>"
    return {"head": run("rev-parse", "HEAD"), "status_porcelain": run("status", "--porcelain")}


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def nvidia_sample(index: int):
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run(
            [exe, "-i", str(index), "--query-gpu=memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
        )
        if r.returncode != 0:
            return None
        vals = [int(x.strip()) for x in r.stdout.strip().split(",")[:3]]
        return {"used_mib": vals[0], "total_mib": vals[1], "util_pct": vals[2]}
    except Exception:
        return None


class GpuMemorySampler(threading.Thread):
    """Sample device-wide nvidia-smi used memory once per second during training."""

    def __init__(self, index: int, interval: float = 1.0):
        super().__init__(daemon=True)
        self.index = index
        self.interval = interval
        self._stop_event = threading.Event()
        self.samples: list[dict] = []
        self.baseline = nvidia_sample(index)

    def run(self) -> None:
        while not self._stop_event.wait(self.interval):
            sample = nvidia_sample(self.index)
            if sample is not None:
                self.samples.append({"t": round(time.time(), 3), **sample})

    def stop(self) -> dict:
        self._stop_event.set()
        self.join(timeout=10)
        used = [s["used_mib"] for s in self.samples]
        baseline_used = self.baseline["used_mib"] if self.baseline else None
        return {
            "index": self.index,
            "baseline": self.baseline,
            "samples": len(self.samples),
            "peak_used_mib": max(used) if used else None,
            "min_used_mib": min(used) if used else None,
            "baseline_used_mib": baseline_used,
            "peak_increment_mib": (max(used) - baseline_used) if (used and baseline_used is not None) else None,
            "total_mib": self.samples[-1]["total_mib"] if self.samples else (self.baseline or {}).get("total_mib"),
        }


def nvidia_gpu_index_for_local_rank(local_rank: int) -> int:
    """Map a DDP local rank to its physical nvidia-smi index when CUDA_VISIBLE_DEVICES is set."""
    visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    if local_rank < len(visible):
        token = visible[local_rank]
        if token.isdigit():
            return int(token)
        exe = shutil.which("nvidia-smi")
        if exe:
            try:
                r = subprocess.run([exe, "--query-gpu=index,uuid", "--format=csv,noheader"],
                                   capture_output=True, text=True, timeout=5)
                for line in r.stdout.splitlines():
                    cols = [c.strip() for c in line.split(",")]
                    if len(cols) >= 2 and cols[1] == token:
                        return int(cols[0])
            except Exception:
                pass
    return local_rank


def main() -> None:
    args = parse_args()
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    repo_commit = git_info(REPO_ROOT)
    ul_file = Path(ultralytics.__file__).resolve()
    if REPO_ROOT not in ul_file.parents:
        raise RuntimeError(f"ultralytics imported from {ul_file}, not repo {REPO_ROOT}")
    model_path = args.model.resolve()
    data_path = args.data.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    if not data_path.is_file():
        raise FileNotFoundError(data_path)
    if not args.resume and args.epochs <= 0:
        raise ValueError("epochs must be positive")

    started = datetime.now(timezone.utc)
    rank_suffix = "" if world_size <= 1 else f"_rank{rank}"
    meta_path = args.project.resolve() / "logs" / f"{args.name}_{started.strftime('%Y%m%dT%H%M%SZ')}{rank_suffix}.json"
    meta = {
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "started_utc": started.isoformat(),
        "distributed": {"rank": rank, "local_rank": local_rank, "world_size": world_size},
        "ultralytics": {"version": ultralytics.__version__, "file": str(ul_file), "repo": str(REPO_ROOT),
                        "repo_before_run": repo_commit},
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "args": vars(args),
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path) if model_path.suffix.lower() == ".pt" else None,
        "weights_known_official_sha256": KNOWN_WEIGHT_SHA256,
        "data_yaml": str(data_path),
        "data_yaml_text": data_path.read_text(encoding="utf-8"),
    }
    if meta["model_sha256"]:
        meta["model_sha256_matches_known_official"] = meta["model_sha256"] == KNOWN_WEIGHT_SHA256
    for pkg in ("torchvision", "numpy", "opencv-python", "pyyaml", "matplotlib", "pandas"):
        try:
            meta.setdefault("packages", {})[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    if torch.cuda.is_available():
        idx = local_rank if world_size > 1 else int(str(args.device).split(",")[0])
        meta["cuda_device"] = {
            "index": idx,
            "name": torch.cuda.get_device_name(idx),
            "total_memory_mib": round(torch.cuda.get_device_properties(idx).total_memory / 1024**2),
            "capability": list(torch.cuda.get_device_capability(idx)),
        }
    write_json(meta_path, meta)

    print("=== yolo11_teacher ===", flush=True)
    print(f"ultralytics {ultralytics.__version__} from {ul_file}", flush=True)
    print(f"repo HEAD {repo_commit['head']} dirty={bool(repo_commit['status_porcelain'])}", flush=True)
    print(f"model {model_path} sha256={meta['model_sha256']}", flush=True)
    print(f"data {data_path}", flush=True)
    print(f"args epochs={args.epochs} imgsz={args.imgsz} batch={args.batch} workers={args.workers} "
          f"device={args.device} seed={args.seed} amp={args.amp} plots={args.plots}", flush=True)
    print(f"meta {meta_path}", flush=True)

    sampler = None
    if torch.cuda.is_available() and str(args.device).lower() != "cpu":
        try:
            sampler_index = (nvidia_gpu_index_for_local_rank(local_rank) if world_size > 1
                             else int(str(args.device).split(",")[0]))
            sampler = GpuMemorySampler(sampler_index)
            sampler.start()
        except Exception as exc:
            print(f"GPU sampler disabled: {exc}", flush=True)

    model = YOLO(str(model_path), task="obb")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    train_kwargs = {
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "project": str(args.project.resolve()),
        "name": args.name,
        "exist_ok": args.exist_ok,
        "seed": args.seed,
        "deterministic": True,
        "patience": args.patience,
        "close_mosaic": args.close_mosaic,
        "optimizer": args.optimizer,
        "plots": args.plots,
        "amp": args.amp,
        "val": args.val,
        "cache": args.cache,
        "save_period": args.save_period,
    }
    error = None
    t0 = time.perf_counter()
    try:
        if args.resume:
            if not args.resume.is_file():
                raise FileNotFoundError(args.resume)
            model = YOLO(str(args.resume.resolve()), task="obb")
            model.train(resume=True)
        else:
            model.train(data=str(data_path), **train_kwargs)
    except BaseException as exc:  # record failures (notably OOM) in the run metadata before re-raising
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        elapsed = time.perf_counter() - t0
        if sampler is not None:
            try:
                meta["gpu_sampling"] = sampler.stop()
            except Exception as exc:
                meta["gpu_sampling"] = {"error": str(exc)}
        meta["elapsed_seconds"] = round(elapsed, 3)
        meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
        meta["error"] = error
        if torch.cuda.is_available():
            try:
                meta["torch_peak"] = {
                    "max_memory_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
                    "max_memory_reserved_mib": round(torch.cuda.max_memory_reserved() / 1024**2, 1),
                }
            except Exception as exc:
                meta["torch_peak"] = {"error": str(exc)}
        trainer = getattr(model, "trainer", None)
        if trainer is not None:
            save_dir = getattr(trainer, "save_dir", None)
            meta["save_dir"] = str(save_dir) if save_dir is not None else None
            for attr in ("best", "last"):
                p = getattr(trainer, attr, None)
                meta[attr] = str(p) if p is not None else None
            metrics = getattr(trainer, "metrics", None)
            if isinstance(metrics, dict):
                meta["trainer_metrics"] = metrics
            meta["trainer_batch_size"] = getattr(trainer, "batch_size", None)
            meta["trainer_epochs"] = getattr(trainer, "epochs", None)
            meta["trainer_args"] = getattr(trainer, "args", None)
        write_json(meta_path, meta)
        if rank == 0 and meta.get("save_dir"):
            try:
                write_json(Path(meta["save_dir"]) / "run_meta.json", meta)
            except Exception as exc:
                print(f"could not copy run_meta.json to save_dir: {exc}", flush=True)
        print(f"elapsed {elapsed:.1f}s; meta updated at {meta_path}", flush=True)
        if meta.get("gpu_sampling"):
            print("gpu_sampling=" + json.dumps(meta["gpu_sampling"]), flush=True)
        if meta.get("torch_peak"):
            print("torch_peak=" + json.dumps(meta["torch_peak"]), flush=True)
        if meta.get("save_dir"):
            print(f"save_dir={meta['save_dir']}", flush=True)
        if meta.get("trainer_metrics"):
            print("trainer_metrics=" + json.dumps(jsonable(meta["trainer_metrics"])), flush=True)


if __name__ == "__main__":
    main()
