# work_cls5：业务 5 类 / 960 输入消融配置

本目录把 DOTA-v1.5 small_cls6 上正式安排的 baseline 与 11 个消融方案迁移到业务
5 类消融数据集，输入分辨率统一为 960。公共参数全部集中在
[wcls5_baseline.yml](wcls5_baseline.yml)，各消融文件只 `include` 基线并设置
`output_dir` 与自身消融参数。

## 1. 配置清单

| 文件 | 对应 DOTA small_cls6 方案 | 相对公共基线的消融参数 |
|---|---|---|
| [wcls5_baseline.yml](wcls5_baseline.yml) | baseline `s_fz_rep3_cls6_168.yml` | 公共基线，无消融 |
| [wcls5_d1_sch1.yml](wcls5_d1_sch1.yml) | `d1_sch1`（LtR） | `DEIM.resampler: ResizerNet`，`out_size: 960` |
| [wcls5_d1_sch2.yml](wcls5_d1_sch2.yml) | `d1_sch2`（LtD） | `DEIM.resampler: ResamplerNet`，`out_size: 960`，`weight_dict.loss_density: 100.0` |
| [wcls5_d2_tinyformer.yml](wcls5_d2_tinyformer.yml) | `d2_tinyformer`（PBM） | `backbone.return_4scale: True`，`DEIM.encoder: PBMHybridEncoder`，`resampler: null` |
| [wcls5_d2_redhf.yml](wcls5_d2_redhf.yml) | `d2_redhf`（ReDHF） | `return_4scale: True`，`DEIM.redhf: ReDHF`，`resampler: null`，4 尺度 memory 与 EGSS 辅助损失 |
| [wcls5_d3_qrefiner.yml](wcls5_d3_qrefiner.yml) | `d3_qrefiner`（QCR） | `query_refiner: True`，`query_refiner_act: silu` |
| [wcls5_d4_gauss.yml](wcls5_d4_gauss.yml) | `d4_gauss` | Gaussian loss（权重 2）+ matcher `cost_gaussian: 2.0` |
| [wcls5_d5_dpgs.yml](wcls5_d5_dpgs.yml) | `d5_dpgs`（DPGS） | `tiny_query_quota: True`，比例 0.25，阈值 0.08 |
| [wcls5_d6_tasi.yml](wcls5_d6_tasi.yml) | `d6_tasi`（TASI） | `tiny_patch_inject: True`，kernel 3，level 0，silu |
| [wcls5_d7_hfsp.yml](wcls5_d7_hfsp.yml) | `d7_hfsp`（HFSP） | `DEIM.hfsp: HFSPAdapter` |
| [wcls5_d8_fbrt.yml](wcls5_d8_fbrt.yml) | `d8_fbrt`（FBRT） | `DEIM.fbrt: FBRTAdapter` |
| [wcls5_dA1_outkd.yml](wcls5_dA1_outkd.yml) | `dA1_outkd`（A1 输出级蒸馏） | `DEIMCriterion.output_kd.enabled: True`；DOTA 同款损失/几何超参数；60 epoch 等比窗口 `start 27 / warmup 3 / end 60`；教师为业务 5 类、960 输入 YOLO11x-OBB |

说明：

- 正式 90 epoch 队列使用 `s_fz_rep3_cls6_168_d2_redhf.yml`；旧 50 epoch 遗留的
  `d2_redhf_bs4` 不属于正式按排的消融，未纳入本目录。
- 所有 `output_dir` 为 `./outputs/work_cls5_*_960_90ep`，相互独立，不覆盖
  DOTA 实验输出；目录名保留历史 `_90ep` 命名，当前公共基线实际为 60 epoch。
- 公共基线当前为 **60 epoch、train batch 4、num_workers 2**：由 DOTA small_cls6
  90 epoch/batch 6 配方按 2/3 缩放（warmup 6 / flat 30 / no_aug 12，增强
  policy `[6,12,26]`，Mixup/CopyBlend 窗口相应提前）。
- [classes.txt](classes.txt) 的 id 顺序（0..4）为 `jyz_pin`、`jyz_shackle`、
  `drop_outfuse`、`surgearreste_outfuse`、`surgearreste`，与数据集一致。

## 2. 公共基线

协议母本为 [s_fz_rep3_cls6_168.yml](../dota15/s_fz_rep3_cls6_168.yml)。保持不变的部分：

- 模型：冻结 DINOv3 ViT-S/16（`dinov3_vits16`，08c60483）+ STA adapter，
  `hidden_dim=192`；HybridEncoder `[192,192,192]/192/512`；DEIMTransformer
  6 层、300 query、`hidden=192`、`dim_feedforward=512`、`angle_rep=3`、
  `obbox_rep_dim=5`、box_mode OBB；
- 优化器：AdamW 三组参数（backbone 非 norm 组 1e-5；backbone norm 组 1e-5 且
  weight_decay 0；adapter/encoder/decoder norm 组 weight_decay 0；主 lr 5e-4、
  betas `[0.9, 0.999]`、weight_decay 1.25e-4）；
- 损失与匹配器：`loss_mal=2`、`loss_bbox=5`、`loss_probiou=5`、
  `loss_angle=3`、`loss_kld=2`、`loss_fgl=0.15`、`loss_ddf=1.5`；matcher
  `cost_class=2`、`cost_bbox=5`、`cost_probiou=5`、`cost_angle=3`、
  `cost_chamfer=2`、`late_cost_bbox=0.25`，`change_matcher=False`；
- 训练协议：60 epoch，`warmup=6`、`flat=30`、`no_aug=12`，train batch 4、
  train num_workers 2、val batch 2，增强 policy 为 `[6,12,26]` 的门控
  `RandomPhotometricDistort`、`OBBZoomOut`、`OBBIoUCrop`；训练 ops 不含 Mosaic，
  Mixup/CopyBlend 窗口为 `[6,12]`/`[12,26]`；`early_stopping.enabled=False`。

### 2.1 相对 DOTA baseline 的 960 迁移

| 项目 | work_cls5 设置 | 原因 |
|---|---|---|
| 数据 | 业务 5 类 YOLO-OBB，`classes.txt` 5 行 | 原数据集为 16 类 DOTA labelTxt |
| `eval_spatial_size` | `[960, 960]` | 统一 960 输入 |
| `OBBResize` / `OBBConvertBoxes` / collate | train 与 val 均为 `[960,960]`、`base_size: 960` | 与输入一致 |
| `DEIMCriterion.img_size` | `960` | 查看基线默认是 1024；损失/匹配的像素换算按 960 画布 |
| `DEIMCriterion.matcher.img_size` | `960` | 同上 |
| `PostProcessor.aug_size` | 基线统一 `960` | 业务原图多为竖图，`OBBResize` 直接各向异性拉伸到 960×960；解码需按 960 方形画布逆映射回原图，否则旋转框几何错误。DOTA patch 是方形，基线未设该键；`d1_sch2` 原本也显式设置 `aug_size` |
| `ResizerNet.out_size` / `ResamplerNet.out_size` | `960` | D1 两个重采样器输出尺寸随输入分辨率 |
| D2 `ReDHF` | `DEIMCriterion.img_size` 继承 960，不再显式写 1024 | 其余 EGSS stride/半径等均保持 DOTA 值 |
| D2 `tinyformer` | 不保留 DOTA 文件中未实例化的 `HybridEncoder` 覆盖块 | `DEIM.encoder` 已是 `PBMHybridEncoder`，原覆盖块不生效；PBM 参数与 DOTA 一致 |
| 数据缓存 | `cache_images: none`、`cache_ram: 0`；val `shuffle: False` | 业务原图大，不生成磁盘 npy 缓存；验证顺序固定 |

非尺寸超参数均原样保留 DOTA 消融定义（例如 DPGS 0.08、Gaussian 0.03、
HFSP/FBRT 192/3 层/reduction 4、D1_sch2 density 256/raster 512/阈值 100.0）。
尚未做 960 超参搜索；若后续调整，应另立消融而不是改公共基线。

### 2.2 数据路径与规模

- 训练集 4,274 张 / 20,625 框；验证集 842 张 / 4,084 框（已核验，images 与
  labels 一一匹配）；类别顺序见 `classes.txt`。
- 三端数据与教师源码路径不同，统一由 `hosts/<host>.yml` 管理（168/165/local）；
  规范 `wcls5_*.yml` 中的路径保留 168 默认值，165 与本机通过运行时配置生成器覆盖：

  | host | data_root | teacher_source |
  |---|---|---|
  | 168 | `/data/lyj_dir/yolo_train/train_dataset/ShiGongYanShou/绝缘子熔断器隔离开关避雷器合并_5类消融_surgearreste1500_20261231_obb` | `/home/cx/cx_dir/projects/model_research/yolo11_teacher/ultralytics_update` |
  | 165 | `/mnt/disk8t/cx_dir/data/datasets/绝缘子熔断器隔离开关避雷器合并_5类消融_surgearreste1500_20261231_obb` | `/mnt/disk8t/cx_dir/third/ultralytics_update_work_cls5` |
  | local | `/mnt/d/project_data/model_test/deimv2_obb_train_data/绝缘子熔断器隔离开关避雷器合并_5类消融_surgearreste1500_20261231_obb` | `/mnt/d/cx/thired/ultralytics_update` |

  165 上 `/home/cx/cx_dir` 指向 `/mnt/disk8t/cx_dir`，表中使用真实路径。165 原有
  `third/ultralytics_update` 为 Ultralytics 8.3.227，其 `RotatedTaskAlignedAssigner`
  不接受 A1 使用的 `stride`/`topk2` 参数；因此在
  `/mnt/disk8t/cx_dir/third/ultralytics_update_work_cls5` 部署了与 168 教师源码一致的
  8.4.233 副本（原框架目录未改动），仅用于 dA1 教师推理。生成运行时配置：

  ```bash
  python tools/analysis/jyz/prepare_work_cls5_configs.py --host 165
  # 输出 out/work_cls5_runtime_configs/165/wcls5_*.yml（gitignored，独立文件，无 __include__）
  ```

## 3. 验证结果

以下均在本地 WSL `deimv2` 环境完成，使用仓库当前引擎；未训练完整 epoch、未写
checkpoint、未改动 168 正在运行的任务。

1. 结构契约（[verify_work_cls5_configs.py](../../../tools/analysis/jyz/verify_work_cls5_configs.py)）：
   2027-01-02 教师权重部署后运行结果为
   `WORK_CLS5_CONFIG_CHECK_OK passed=601 configs=12 runnable=12 blocked=0`。
   覆盖基线模型/损失/优化器/数据契约、每个派生文件
   include 与顶层 override 键、相对基线的精确扁平差异、展开配置无残留 `1024`
   像素尺度值、dA1 损失/几何超参数与 DOTA 参考一致（60 epoch 窗口与教师类别
   契约单独校验），以及 168/165/local 三套主机配置生成的 12×3 份运行时配置
   均使用本机数据路径和教师源码路径。
2. 训练路径单批冒烟（历史，2027-01-01）：12/12 配置使用本地真实训练集、
   batch=2、960×960 实测 `model.train()` 前向、criterion 损失与 backward；
   损失与梯度全部有限，参数分组可训练。峰值显存最高为 `wcls5_d2_redhf.yml`
   的 6.01 GiB。该测试只证明配置/模块/损失在 960 训练路径可执行，随机初始化
   损失值不是训练结果；当时 dA1 在第 0 epoch 未激活蒸馏，且本次之前的 batch4
   设置尚未完成整轮实测。
3. 验证路径单批冒烟：12/12 配置加载真实验证集 batch=2、`model.eval()` 前向与
   OBB PostProcessor 成功；输出 300 个 query 的框/分数有限，标签落在 0..4，
   框形状 `[2,300,5]`。基线几何单元验证：1000×2000 原图上 100×50 的 OBB
   拉伸到 960 后，经 `aug_size=960` 解码恢复为
   `[cx=500.0, cy=1000.0, w=100.0, h=50.0, angle=0.0]`。
4. 真实教师加载与 `prepare_targets`（2027-01-02，本机 WSL `deimv2` 及 165/168
   的 `deimv2` 环境）：用各自主机生成的运行时 dA1 配置，通过
   `OutputKD._ensure_teacher(cpu)` 加载 `ckpts/work_cls5_yolo11x_obb_teacher_best.pt`；
   三端教师 `names` 均与 `teacher_class_names` 完全一致（5 类）、`nc=5`，调度
   `factor(27)=1/3`、`factor(29)=factor(59)=1.0`、`factor(60)=0.0`。随后以
   1 张 960×960 随机归一化图、1 个目标框调用真实 `prepare_targets(epoch=27)`，
   三端均得到 `N_gt=1`、`N_teacher_positive_cells=10`、`N_teacher_pairs=1`
   （随机图用于验证教师前向与 TAL API 可执行，不代表业务精度）。本次未启动
   训练、未写训练 checkpoint，也未改动 168 正在运行的任务。
5. 165 教师源码兼容性（2027-01-02）：165 原 `third/ultralytics_update` 为 8.3.227，
   `_ensure_teacher` 构造 TAL 时因 `stride` 参数失败；已从 168 部署 8.4.233 源码
   副本到 `third/ultralytics_update_work_cls5` 并更新 `hosts/165.yml`（165 原框架
   目录未改动）。2027-01-02 22:15–22:16 在 165 与 168 重新生成 12 份运行时配置，
   运行校验器均为 `passed=601 configs=12 runnable=12 blocked=0`，并以本机路径通过
   上述教师加载与 `prepare_targets` 检查。三端当前代码均为提交 `5f49516`。

## 4. 运行方式与前置条件

先按当前主机生成运行时配置（`--host {168,165,local}`，或用 `WCLS5_HOST`/自动识别），
再从仓库根目录运行，例如 baseline：

```bash
python tools/analysis/jyz/prepare_work_cls5_configs.py --host 165
python tools/train/train.py \
  -c out/work_cls5_runtime_configs/165/wcls5_baseline.yml \
  --seed=0
```

`tools/analysis/jyz/work_cls5_train/run_work_cls5_job.sh` 已支持
`<165|168|local>` 三种主机；local 使用本机 WSL2 的
`/home/cx/apps/miniconda3` 与 `/mnt/d/cx/thired/deimv2_daod`，Comet 密钥文件
同样从 `~/.config/work_cls5_comet.env` 读取。

其它消融只需替换 `-c` 文件名。前置条件：

- 依赖 `./ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth`（三端均已具备）。
- 数据路径通过 `hosts/<host>.yml` 与运行时配置生成器适配，不手工修改派生文件；
  在 168 上也可直接用规范配置（默认 168 路径）或生成的 `out/.../168/` 配置。
- 派生配置共享上述 60 epoch 公共基线；启动时间与最终精度尚未由本次配置校验测量。
- **dA1 前置条件**：三端均需准备教师权重
  `./ckpts/work_cls5_yolo11x_obb_teacher_best.pt`（由 165 已完成的 100 epoch
  业务教师训练导出，SHA256
  `08fcdf59c7000aaf5bd6b5d58a4375b92406abc25a9d0c2a3d544c8684b5b853`；
  5 类顺序与 `classes.txt` 一致）。该权重已部署到 168、165 与本机仓库
  `ckpts/`；`OutputKD` 在 epoch 27
  才惰性加载教师，按 `teacher_class_names` 校验类别顺序与 `nc==5`。
  60 epoch 等比窗口为 `start_epoch=27`、`warmup_epochs=3`、`end_epoch=60`
  （epoch 27–59 生效，对应原 DOTA 90 epoch 的 41–89 窗口）；`teacher_source`
  由 hosts 配置按主机覆盖，其余损失/几何超参数保持 DOTA A1 参考。

## 5. 训练启动记录

2027-01-02 22:31 按用户批准启动了 12 个配置的 60 epoch 训练队列，当前代码为
`dev_sod` 提交 `1a92446`；启动、校准与队列分配记录见
[20270102_2232_work_cls5_12配置训练启动与资源分配](../../../docs/engineering/20270102_2232_work_cls5_12配置训练启动与资源分配.md)。
当前队列：165 GPU0 为 `baseline→d7_hfsp→d4_gauss→d8_fbrt`；168 GPU0
`d5_dpgs`、`d2_tinyformer` 与 DDP 共享的 `d1_sch1`，168 GPU1 上 DOTA D7 与
`d1_sch1` 的第二个 rank；168 GPU2 为 `dA1_outkd + d6_tasi + d3_qrefiner +
d1_sch2` 四任务并发，槽位释放后补 `d2_redhf`。

### 5.1 168 并发扩容（2027-01-02 22:43–22:45，提交 `237511b`）

- 168 GPU0 实际使用“d5_dpgs + d2_tinyformer”两任务并发（各约 9 GiB，总 used
  约 18–19 GiB / 32 GiB），任一完成后由池自动补 `d1_sch1`。
- 168 GPU2 实际使用“dA1_outkd + d6_tasi + d3_qrefiner”三任务并发（总 used
  约 29.5 GiB / 48 GiB），任一完成后自动补 `d2_redhf`；`d2_redhf` 单任务约需
  18.2 GiB，不能再与其余三个任务同时放在 48 GB 卡上（22:44 手工提前启动已实测
  OOM，无 checkpoint，随后恢复由池补位）。
- 并发池使用 `run_work_cls5_pool.sh`，通过
  `outputs/work_cls5_status/<name>.claim` 与 `WORK_CLS5_POOL_TOKEN` 认领配置，
  旧顺序队列会自动跳过已认领配置，避免重复启动。168 GPU1 仍为
  `d1_sch2` 单任务池，等 DOTA D7 释放整卡后启动。
- 165 仍为单卡顺序队列（生产服务占用 9.1 GB，余量只够一个 batch4 任务），
  保持 `baseline→d7_hfsp→d4_gauss→d8_fbrt` 不变。

### 5.2 进一步利用 168 余量（2027-01-02 22:55–22:58）

- 22:55:29 用 168 GPU0+GPU1 的剩余显存启动 `d1_sch1` DDP2：claim
  `ddp_gpu0_gpu1`、tmux `work_cls5_d1_sch1_ddp`、端口 7811，global batch 4、
  per-rank batch 2、`sync_bn=true`；两 rank 各约 9.3 GiB，Epoch 0 约
  1.93 s/it，无 OOM。GPU0 used 约 27.8 GiB / 32 GiB、GPU1 约 26.4 GiB，
  d5/tiny 与 DOTA D7 未中断；GPU0 池因 claim token 不同会自动跳过 `d1_sch1`。
- 22:57:53 用 168 GPU2 剩余显存启动 `d1_sch2`：claim `manual_gpu2_sch2`、
  tmux `work_cls5_gpu2_d1_sch2`，进程约 14.05 GiB，Epoch 0 约 1.88 s/it，
  无 OOM；GPU2 变成四任务并发，used 约 43.8 GiB / 48 GiB、free 约 4.67 GiB。
  任意两个 GPU2 任务结束后，池在 active=2 时补 `d2_redhf`；GPU1 tail 池因 claim
  不匹配会跳过 `d1_sch2`，避免重复启动。
- 此时 work_cls5 运行 8 个（165 baseline；168 d5、tiny、dA1、d6、d3、
  d1_sch1 DDP2、d1_sch2），待运行 4 个（168 d2_redhf 等 GPU2 槽位；165
  d7_hfsp→d4_gauss→d8_fbrt）。DOTA D4 21:53:39 rc=1 结束，暂不处理。
