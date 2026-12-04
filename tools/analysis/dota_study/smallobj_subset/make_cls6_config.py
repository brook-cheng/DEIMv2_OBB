"""Generate config for the 6-class small-object subset (small_cls6)."""
from __future__ import annotations

import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--epoches", type=int, default=50)
    ap.add_argument("--output-dir", default="./outputs/dota15_cls6")
    args = ap.parse_args()

    s = Path(args.src_config).read_text(encoding="utf-8")
    root = args.data_root
    for split in ("train", "val"):
        s = s.replace(
            f"img_folder: /mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/{split}_1024/images",
            f"img_folder: {root}/{split}_1024/images")
        s = s.replace(
            f"ann_folder: /mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/{split}_1024/labelTxt",
            f"ann_folder: {root}/{split}_1024/labelTxt")
    s = s.replace("output_dir: ./outputs/dota15_sp_ft_rep3",
                  f"output_dir: {args.output_dir}")
    s = s.replace("epoches: 200", f"epoches: {args.epoches}")
    s = s.replace("flat_epoch: 100", f"flat_epoch: {args.epoches // 2}")
    s = s.replace("# 增强相对 sp_fz 基线去掉 Mosaic",
                  "# 小目标类别子集(6类)消融配置: 数据仅含入选6类; 类别空间仍为16类\n"
                  "# 增强相对 sp_fz 基线去掉 Mosaic", 1)

    for needle in ("split/train_1024", "split/val_1024", "outputs/dota15_sp_ft_rep3"):
        if needle in s:
            raise RuntimeError(f"replacement incomplete: {needle}")
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(s, encoding="utf-8")
    print("wrote", p)


if __name__ == "__main__":
    main()
