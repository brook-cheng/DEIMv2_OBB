"""Generate a config variant for the 168 server (data path changed only)."""
from __future__ import annotations

import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--output-dir", default="./outputs/dota15_cls6")
    args = ap.parse_args()
    s = Path(args.src_config).read_text(encoding="utf-8")
    old = "/mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/small_cls6"
    for split in ("train", "val"):
        s = s.replace(f"img_folder: {old}/{split}_1024/images",
                      f"img_folder: {args.data_root}/{split}_1024/images")
        s = s.replace(f"ann_folder: {old}/{split}_1024/labelTxt",
                      f"ann_folder: {args.data_root}/{split}_1024/labelTxt")
    s = s.replace("# 小目标类别子集(6类)消融配置",
                  "# 168 服务器版本: 仅数据路径改变, 其余与 sp_ft_rep3_cls6.yml 一致\n"
                  "# 小目标类别子集(6类)消融配置", 1)
    if old in s:
        raise RuntimeError("old data path still present")
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(s, encoding="utf-8")
    print("wrote", p)


if __name__ == "__main__":
    main()
