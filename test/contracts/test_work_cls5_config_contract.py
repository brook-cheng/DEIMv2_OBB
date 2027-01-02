"""Contract tests for work_cls5 host paths and 60-epoch dA1 settings."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from engine.core.yaml_utils import load_config
from engine.deim.output_kd import DOTA15_CLASS_NAMES, OutputKD

REPO_ROOT = Path(__file__).resolve().parents[2]
CFG_DIR = REPO_ROOT / "configs/custom_obb/work_cls5"
DA1_PATH = CFG_DIR / "wcls5_dA1_outkd.yml"


def test_work_cls5_config_validator():
    proc = subprocess.run(
        [sys.executable, "tools/analysis/jyz/verify_work_cls5_configs.py"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "WORK_CLS5_CONFIG_CHECK_OK" in proc.stdout
    assert "configs=12" in proc.stdout


def test_work_cls5_da1_schedule_and_teacher_contract():
    cfg = load_config(str(DA1_PATH))
    okd = cfg["DEIMCriterion"]["output_kd"]
    names = [line.strip() for line in (CFG_DIR / "classes.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert cfg["epoches"] == 60
    assert (okd["start_epoch"], okd["warmup_epochs"], okd["end_epoch"]) == (27, 3, 60)
    assert okd["teacher_class_names"] == names
    kd = OutputKD(okd, num_classes=cfg["num_classes"])
    assert kd.teacher_class_names == tuple(names)
    assert abs(kd.factor(26) - 0.0) < 1e-12
    assert abs(kd.factor(27) - 1.0 / 3.0) < 1e-12
    assert abs(kd.factor(28) - 2.0 / 3.0) < 1e-12
    assert abs(kd.factor(29) - 1.0) < 1e-12
    assert abs(kd.factor(59) - 1.0) < 1e-12
    assert abs(kd.factor(60) - 0.0) < 1e-12

    # Legacy DOTA dA1 configs without teacher_class_names keep 16-class behavior.
    dota = load_config(
        str(REPO_ROOT / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_dA1_outkd.yml")
    )
    kd_dota = OutputKD(dota["DEIMCriterion"]["output_kd"], num_classes=dota["num_classes"])
    assert kd_dota.teacher_class_names == DOTA15_CLASS_NAMES
    assert (kd_dota.start_epoch, kd_dota.warmup_epochs, kd_dota.end_epoch) == (41, 5, 90)

    for bad, num_classes in (
        (dict(okd, teacher_class_names=names[:-1]), 5),
        (dict(okd, teacher_class_names=["a", "a", "b", "c", "d"]), 5),
        (dict(okd, teacher_class_names=names), 16),
        (dict(okd, teacher_class_names=[]), 5),
    ):
        try:
            OutputKD(bad, num_classes=num_classes)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad.get('teacher_class_names')!r}")
