# work_cls5 YOLO11x-OBB 教师训练（165）

**用途**：在 165 的既有 `ultralytics_update` 源码框架上，用 work_cls5
（绝缘子业务 5 类）数据集训练 960 输入的 YOLO11x-OBB 教师模型，产物供
`configs/custom_obb/work_cls5/wcls5_dA1_outkd.yml` 的 5 类蒸馏使用。

## 1. 环境与数据（已核验）

| 项 | 值 |
|---|---|
| 框架源码 | `/home/cx/cx_dir/third/ultralytics_update`（HEAD `30f0e06b3`，版本 8.3.227；不修改该仓库） |
| Python | `/home/cx/miniconda3/envs/ultralytics/bin/python`（torch 2.9.0+cu128） |
| 训练 GPU | 165 GPU0（RTX 4090 D 24 GB），与生产服务共卡；不得终止生产进程 |
| 官方初始权重 | `/mnt/disk8t/cx_dir/usb/lyj_dir/ultralytics_8.3.49_ubuntu/yolo11x-obb.pt`（SHA256 `1461342d…b6a0`） |
| 数据集 | `/mnt/disk8t/cx_dir/data/datasets/绝缘子熔断器隔离开关避雷器合并_5类消融_surgearreste1500_20261231_obb`（train 4274 / val 842） |
| 类别 | `jyz_pin`, `jyz_shackle`, `drop_outfuse`, `surgearreste_outfuse`, `surgearreste` |

官方 `yolo11x-obb.pt` 为 15 类 DOTA 权重；Ultralytics 会在 5 类数据训练时
重建 OBB 检测头（`nc=5`）。work_cls5 与 DOTA 类别无对应关系，类别行全部重新初始化。

## 2. 启动

```bash
cd /home/cx/cx_dir/projects/deimv2_daod
bash tools/analysis/jyz/work_cls5_yolo_teacher/train_work_cls5_yolo11x_obb_165.sh \
  --epochs 100 --imgsz 960 --batch 4 --workers 4 --device 0 \
  --name work_cls5_yolo11x_obb_teacher_960_100ep_seed0
```

- 默认 `--plots false`、`--seed 0`、`--save-period 10`，输出目录为
  `outputs/work_cls5_yolo11x_obb_teacher_960_100ep_seed0/`；元数据写入
  `outputs/logs/<name>_<UTC时间>.json` 并复制到运行目录 `run_meta.json`。
- 训练参数沿用 DOTA 教师配方：100 epoch、batch 4、960 输入、单卡。注意当前
  work_cls5 学生基线已改为 60 epoch/batch 4，教师仍用 100 epoch 是本次启动的
  假设，需在结果交付时明确披露。
- 该数据训练集规模为 4274 张，约为 small_cls6 8343 张的一半；实际耗时以
  165 上的首轮日志为准。

## 3. 训练完成后

确认 `best.pt`/`last.pt` 的类别数为 5（不是初始权重的 15），然后将
`weights/best.pt` 复制为仓库内占位路径：
`./ckpts/work_cls5_yolo11x_obb_teacher_best.pt`，并在替换 dA1 配置前核对
教师权重、`teacher_source`（165 的 ultralytics_update 路径）和 960 输入契约。

## 4. 165 本次启动记录（2027-01-01）

- 2027-01-01 08:56:26（Asia/Shanghai）在 165（Kedio）的 tmux 会话
  `work_cls5_yolo_teacher` 中启动；训练主进程 PID 为 `3108535`（以 165 上
  `pgrep -af train_work_cls5_teacher.py` 为准）。
- 命令参数：`--epochs 100 --imgsz 960 --batch 4 --workers 4 --device 0
  --seed 0 --plots false --save-period 10`；输出目录
  `outputs/work_cls5_yolo11x_obb_teacher_960_100ep_seed0/`，启动日志
  `outputs/work_cls5_yolo11x_obb_teacher_960_100ep_seed0.launch.log`，运行元数据
  `outputs/logs/work_cls5_yolo11x_obb_teacher_960_100ep_seed0_20270101T005626Z.json`。
- 模型头已按 `nc=5` 重建（日志 `Overriding model.yaml nc=80 with nc=5`，OBB 头
  `[5, 1, [384, 768, 768]]`，372 层、58,788,706 参数，迁移 1051/1057 项权重）；
  5 类数据集扫描通过（train 4274 / val 842，0 corrupt）。离线环境下 AMP 自检
  下载 `yolo11n.pt` 失败并跳过，仍启用 `amp=True`。
- Epoch 1 完整结束（199.1 s，含验证）：验证 `precision=0.643`、`recall=0.460`、
  `mAP50=0.5254`、`mAP50-95=0.3835`；Epoch 2 正常推进，约 6.8–7.0 it/s。
  `weights/best.pt`、`last.pt`、`epoch0.pt` 已产生；最初阶段 GPU0 训练进程约占用
  9.3–9.4 GiB，整卡 used/free 约 19.1/5.0 GiB，165 上既有生产进程未被触碰。
- 165 仓库同步到本提交时：分支 `dev_sod`、`HEAD ed5bcdab7fb9053406bdc1108f455de03d5c1e8a`、
  工作区干净；同步前唯一未跟踪文件
  `configs/custom_obb/dota15/sp_ft_rep3_cls6.yml` 已原样备份到
  `/home/cx/cx_dir/projects/deimv2_daod_backups/20270101/sp_ft_rep3_cls6.yml`
  （SHA256 `3a57f413a2598248bd648eb3cdf85be2072e450f4bda4b617944eab3c4c4f178`）。
