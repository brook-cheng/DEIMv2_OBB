"""Prepare evaluation scripts for 168 server by rewriting hardcoded paths.

Reads local scripts, replaces local paths with 168 paths, writes to a staging dir
so they can be piped to 168 /tmp without touching the 168 repo or env.
"""
from pathlib import Path

REPO_LOCAL = Path("/mnt/d/cx/thired/deimv2_daod")
REPO_168 = "/home/cx/cx_dir/projects/model_research/deimv2_daod"
DATA_168 = "/data/cx_dir/project_data/model_test/small_cls6"
STAGE = REPO_LOCAL / "out/dota_study/q_supplement/eval168_stage"
STAGE.mkdir(parents=True, exist_ok=True)

# 1) common.py
s = (REPO_LOCAL / "tools/analysis/dota_study/smallobj_infer/common.py").read_text(encoding="utf-8")
s = s.replace('REPO = Path("/mnt/d/cx/thired/deimv2_daod")', f'REPO = Path("{REPO_168}")')
s = s.replace('VAL_IMG_DIR = Path("/mnt/d/project_data/public/DOTA-V1.5/split/val_1024/images")',
              f'VAL_IMG_DIR = Path("{DATA_168}/val_1024/images")')
s = s.replace('VAL_PATCH_GT = Path("/mnt/d/project_data/public/DOTA-V1.5/split/val_1024/labelTxt")',
              f'VAL_PATCH_GT = Path("{DATA_168}/val_1024/labelTxt")')
(STAGE / "common.py").write_text(s, encoding="utf-8")

# 2) eval_patch.py (no path constants; imports from common)
s = (REPO_LOCAL / "tools/analysis/dota_study/smallobj_infer/eval_patch.py").read_text(encoding="utf-8")
(STAGE / "eval_patch.py").write_text(s, encoding="utf-8")

# 3) eval_checkpoint_ap.py: pin REPO, drop env-var logic
s = (REPO_LOCAL / "tools/analysis/dota_study/head_only/eval_checkpoint_ap.py").read_text(encoding="utf-8")
s = s.replace('import os\n_env_repo = os.environ.get("DSH_REPO_ROOT")\nREPO = Path(_env_repo) if _env_repo else Path(__file__).resolve().parents[3]',
              f'REPO = Path("{REPO_168}")')
(STAGE / "eval_checkpoint_ap.py").write_text(s, encoding="utf-8")

print("staged:", [p.name for p in STAGE.glob("*.py")])
for p in STAGE.glob("*.py"):
    print(" ", p.name, len(p.read_text()), "bytes")
