#!/usr/bin/env python3
"""Render host-specific runtime configs for the work_cls5 ablations.

The committed ``configs/custom_obb/work_cls5/wcls5_*.yml`` files keep the
original 168-server data paths.  This tool expands each config through the
normal ``__include__`` chain and rewrites only the host-dependent paths:

* ``train_dataloader.dataset.{img_folder,ann_folder}``
* ``val_dataloader.dataset.{img_folder,ann_folder}``
* ``DEIMCriterion.output_kd.teacher_source`` for dA1

The result is a standalone YAML without ``__include__`` so it can be passed
directly to ``tools/train/train.py -c <rendered file>``.  Rendered files live
under the gitignored ``out/work_cls5_runtime_configs/<host>/`` directory.

Usage (from the repo root):
    python tools/analysis/jyz/prepare_work_cls5_configs.py --host 165
    python tools/analysis/jyz/prepare_work_cls5_configs.py --host local --config wcls5_dA1_outkd
    python tools/analysis/jyz/prepare_work_cls5_configs.py --host 168 --check
"""
from __future__ import annotations

import argparse
import copy
import os
import socket
import sys
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from engine.core.yaml_utils import load_config  # noqa: E402

CFG_DIR = REPO / "configs/custom_obb/work_cls5"
HOST_DIR = CFG_DIR / "hosts"
DEFAULT_RUNTIME_ROOT = REPO / "out/work_cls5_runtime_configs"
DA1_NAME = "wcls5_dA1_outkd.yml"
TEACHER_CKPT = "./ckpts/work_cls5_yolo11x_obb_teacher_best.pt"
HOST_CHOICES = ("168", "165", "local")


def available_config_names() -> list[str]:
    return sorted(p.name for p in CFG_DIR.glob("wcls5_*.yml"))


def normalize_config_name(name: str) -> str:
    if not name.endswith(".yml"):
        name = f"{name}.yml"
    if name not in available_config_names():
        raise ValueError(f"unknown work_cls5 config: {name}")
    return name


def normalize_host(host: str) -> str:
    host = str(host).strip()
    if host == "auto":
        return detect_host()
    if host not in HOST_CHOICES:
        raise ValueError(f"unknown host: {host}; choose one of {HOST_CHOICES}")
    return host


def detect_host() -> str:
    env_host = os.environ.get("WCLS5_HOST", "").strip()
    if env_host:
        return normalize_host(env_host)
    hostname = socket.gethostname().lower()
    if hostname == "root123":
        return "168"
    if "kedio" in hostname:
        return "165"
    # Local WSL machine: identify it by the local data mirror.
    local_info_path = HOST_DIR / "local.yml"
    if local_info_path.is_file():
        local_info = yaml.safe_load(local_info_path.read_text(encoding="utf-8")) or {}
        if Path(str(local_info.get("data_root", ""))).is_dir():
            return "local"
    raise RuntimeError(
        "cannot detect host automatically; pass --host {168,165,local} or set WCLS5_HOST"
    )


def load_host(host: str) -> dict[str, Any]:
    host = normalize_host(host)
    path = HOST_DIR / f"{host}.yml"
    if not path.is_file():
        raise FileNotFoundError(f"missing host config: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if str(raw.get("host")) != host:
        raise ValueError(f"{path}: host must be {host!r}, got {raw.get('host')!r}")
    for key in ("data_root", "teacher_source"):
        value = raw.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{path}: {key} must be a non-empty path string")
    return raw


def resolve_config(
    name: str,
    host: str,
    host_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a fully expanded config with host-specific paths applied."""
    name = normalize_config_name(name)
    host = normalize_host(host)
    host_info = host_info or load_host(host)
    data_root = str(host_info["data_root"]).rstrip("/")
    teacher_source = str(host_info["teacher_source"]).rstrip("/")

    cfg = copy.deepcopy(load_config(str(CFG_DIR / name)))
    cfg.pop("__include__", None)
    for loader_key, split in (("train_dataloader", "train"), ("val_dataloader", "val")):
        dataset = cfg[loader_key]["dataset"]
        dataset["img_folder"] = f"{data_root}/images/{split}"
        dataset["ann_folder"] = f"{data_root}/labels/{split}"
        if "cache_images" in dataset:
            dataset["cache_images"] = "none"
    if name == DA1_NAME:
        okd = cfg["DEIMCriterion"]["output_kd"]
        okd["teacher_source"] = teacher_source
        okd["teacher_ckpt"] = TEACHER_CKPT
    return cfg


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def render_config(name: str, host: str, out_dir: Path | None = None) -> Path:
    name = normalize_config_name(name)
    host = normalize_host(host)
    cfg = resolve_config(name, host)
    target_root = Path(out_dir) if out_dir is not None else DEFAULT_RUNTIME_ROOT
    target = target_root / host / name
    target.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Generated by tools/analysis/jyz/prepare_work_cls5_configs.py\n"
        f"# host: {host}\n"
        "# Do not edit; edit the canonical config or hosts/<host>.yml instead.\n"
    )
    body = yaml.safe_dump(
        _plain(cfg),
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
        width=120,
    )
    target.write_text(header + body, encoding="utf-8", newline="\n")
    return target


def render_all(host: str, out_dir: Path | None = None) -> list[Path]:
    host = normalize_host(host)
    return [render_config(name, host, out_dir=out_dir) for name in available_config_names()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--host",
        choices=("auto",) + HOST_CHOICES,
        default="auto",
        help="target host (default: auto-detect)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="single config name or stem (e.g. wcls5_dA1_outkd); default: all 12",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate the host config and resolved configs without writing files",
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_RUNTIME_ROOT),
        help="runtime config root (default: out/work_cls5_runtime_configs)",
    )
    args = parser.parse_args(argv)

    host = normalize_host(args.host)
    host_info = load_host(host)
    names = [normalize_config_name(args.config)] if args.config else available_config_names()
    if args.check:
        for name in names:
            resolve_config(name, host, host_info=host_info)
        print(
            f"WORK_CLS5_RUNTIME_CHECK_OK host={host} configs={len(names)} "
            f"data_root={host_info['data_root']} teacher_source={host_info['teacher_source']}"
        )
        return 0

    out_root = Path(args.out_dir)
    for name in names:
        target = render_config(name, host, out_dir=out_root)
        print(f"wrote {target}")
    print(
        f"WORK_CLS5_RUNTIME_CONFIGS_OK host={host} configs={len(names)} root={out_root / host}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
