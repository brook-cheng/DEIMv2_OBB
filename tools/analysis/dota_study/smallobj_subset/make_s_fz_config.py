"""Generate s_fz_rep3.yml: frozen ViT-S/16 (08c60483) on small_cls6, for 168 server.

Based on sp_fz_rep3.yml (same architecture/loss), with:
  - backbone -> dinov3_vits16 + 08c60483 weights, finetune=False
  - data -> small_cls6 (168 data path)
  - bs8 (validated: frozen ViT-S/16 bs8 peak ~15.5GB on 16GB; 48G card has ample room)
  - 50 epochs, flat 25, warmup 20 (same schedule as the ft/fz cls6 runs)
  - output -> outputs/dota15_cls6_s_fz
  - classes_file relative path (as on 168)
"""
from pathlib import Path

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
s = (REPO / "configs/custom_obb/dota15/sp_fz_rep3.yml").read_text(encoding="utf-8")

# project-level
s = s.replace("output_dir: ./outputs/dota15_sp_fz_rep3",
              "output_dir: ./outputs/dota15_cls6_s_fz")
s = s.replace("epoches: 60", "epoches: 50")
s = s.replace("warmup_iter: 6", "warmup_iter: 20")
s = s.replace("flat_epoch: 30", "flat_epoch: 25")
s = s.replace("no_aug_epoch: 5", "no_aug_epoch: 10")
s = s.replace("checkpoint_freq: 2", "checkpoint_freq: 10")

# batch size 8 (validated safe for frozen ViT-S/16)
s = s.replace("total_batch_size: 4   # FP32", "total_batch_size: 8   # FP32")
s = s.replace("num_workers: 2", "num_workers: 4")

# data paths -> small_cls6 on 168
DATA = "/data/cx_dir/project_data/model_test/small_cls6"
for split in ("train", "val"):
    s = s.replace(
        f"img_folder: /mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/{split}_1024/images",
        f"img_folder: {DATA}/{split}_1024/images")
    s = s.replace(
        f"ann_folder: /mnt/disk8t/cx_dir/data/datasets/DOTA-V1.5/split/{split}_1024/labelTxt",
        f"ann_folder: {DATA}/{split}_1024/labelTxt")
s = s.replace("classes_file: /home/cx/cx_dir/projects/deimv2_daod/configs/custom_obb/dota15/classes.txt",
              "classes_file: ./configs/custom_obb/dota15/classes.txt")

# backbone -> ViT-S/16 with 08c60483 weights, frozen
s = s.replace("name: dinov3_vits16plus", "name: dinov3_vits16")
s = s.replace("weights_path: ./ckpts/dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth",
              "weights_path: ./ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth")
s = s.replace("finetune: False", "finetune: False")  # already frozen

# header note
s = s.replace("# DOTA-v1.5 公开数据集验收", 
              "# [168 server] frozen ViT-S/16 (08c60483) on small_cls6, bs8\n"
              "# DOTA-v1.5 公开数据集验收", 1)

# sanity: check non-comment lines only
for needle in ("name: dinov3_vits16plus", "weights_path: ./ckpts/dinov3_vits16plus",
               "split/train_1024", "split/val_1024",
               "output_dir: ./outputs/dota15_sp_fz_rep3", "epoches: 60",
               "total_batch_size: 4", "warmup_iter: 6", "flat_epoch: 30"):
    for ln in s.splitlines():
        if ln.strip().startswith("#"):
            continue
        if needle in ln:
            raise RuntimeError(f"replacement incomplete: {needle}")
out = REPO / "configs/custom_obb/dota15/s_fz_rep3.yml"
out.write_text(s, encoding="utf-8")
print("wrote", out)
