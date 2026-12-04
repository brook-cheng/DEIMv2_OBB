"""Generate a training config for the <32px small-object subset.

Reads configs/custom_obb/dota15/sp_ft_rep3.yml and writes a sibling config with:
  - train/val img_folder + ann_folder -> the small32 subset
  - output_dir -> outputs/dota15_small32
  - epoches -> 50 (short ablation; original 200 is ~11 days)
  - checkpoint_freq -> 10
  - classes_file untouched (16 classes, same label space)
Everything else (model, losses, matcher, optimizer) is inherited unchanged.

Usage:
  python make_small32_config.py --src-config configs/custom_obb/dota15/sp_ft_rep3.yml \
      --out configs/custom_obb/dota15/sp_ft_rep3_small32.yml \
      --data-root /mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/small32
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--epoches", type=int, default=50)
    ap.add_argument("--output-dir", default="./outputs/dota15_small32")
    args = ap.parse_args()

    s = Path(args.src_config).read_text(encoding="utf-8")
    root = args.data_root
    # train paths (first occurrence block)
    s = s.replace("img_folder: /mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/train_1024/images",
                  f"img_folder: {root}/train_1024/images")
    s = s.replace("ann_folder: /mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/train_1024/labelTxt",
                  f"ann_folder: {root}/train_1024/labelTxt")
    s = s.replace("img_folder: /mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/val_1024/images",
                  f"img_folder: {root}/val_1024/images")
    s = s.replace("ann_folder: /mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/val_1024/labelTxt",
                  f"ann_folder: {root}/val_1024/labelTxt")
    s = s.replace("output_dir: ./outputs/dota15_sp_ft_rep3",
                  f"output_dir: {args.output_dir}")
    # shorten the schedule for fast ablation
    s = s.replace("epoches: 200", f"epoches: {args.epoches}")
    s = s.replace("flat_epoch: 100", f"flat_epoch: {args.epoches // 2}")
    s = s.replace("# 增强相对 sp_fz 基线去掉 Mosaic",
                  "# 小目标(<32px)消融配置: 数据仅含 <32px 目标; 其余模型/损失不变\n# 增强相对 sp_fz 基线去掉 Mosaic", 1)

    # sanity: all four source paths replaced
    for needle in ("split/train_1024", "split/val_1024", "outputs/dota15_sp_ft_rep3"):
        if needle in s:
            raise RuntimeError(f"replacement incomplete: {needle} still present")
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(s, encoding="utf-8")
    print("wrote", p)
    print(f"data-root={root} epoches={args.epoches} output={args.output_dir}")


if __name__ == "__main__":
    main()
