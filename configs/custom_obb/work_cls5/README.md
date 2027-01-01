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
| [wcls5_dA1_outkd.yml](wcls5_dA1_outkd.yml) | `dA1_outkd`（A1 输出级蒸馏） | `DEIMCriterion.output_kd.enabled: True` 及 DOTA 同款超参数；**等待业务教师权重，当前被阻断** |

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

- 默认路径（168 服务器，配置直接可用）：
  `/data/lyj_dir/yolo_train/train_dataset/ShiGongYanShou/绝缘子熔断器隔离开关避雷器合并_5类消融_surgearreste1500_20261231_obb/{images,labels}/{train,val}`
- 训练集 4,274 张 / 20,625 框；验证集 842 张 / 4,084 框（已核验，images 与
  labels 一一匹配）。
- 本机 WSL 镜像位于
  `/mnt/d/project_data/model_test/deimv2_obb_train_data/绝缘子熔断器隔离开关避雷器合并_5类消融_surgearreste1500_20261231_obb`。
  本地冒烟时只临时覆盖 `img_folder`/`ann_folder`；提交配置保留 168 路径。

## 3. 验证结果

以下均在本地 WSL `deimv2` 环境完成，使用仓库当前引擎；未训练完整 epoch、未写
checkpoint、未改动 168 正在运行的任务。

1. 结构契约（[verify_work_cls5_configs.py](../../../tools/analysis/jyz/verify_work_cls5_configs.py)）：
   `WORK_CLS5_CONFIG_CHECK_OK passed=258 configs=12 runnable=11 blocked=1`。
   覆盖基线模型/损失/优化器/数据契约、每个派生文件
   include 与顶层 override 键、相对基线的精确扁平差异、展开配置无残留 `1024`
   像素尺度值，以及 dA1 超参数与 DOTA 参考一致（教师路径除外）。
2. 训练路径单批冒烟：12/12 配置使用本地真实训练集、batch=2、960×960 实测
   `model.train()` 前向、criterion 损失与 backward；损失与梯度全部有限，参数
   分组可训练。峰值显存最高为 `wcls5_d2_redhf.yml` 的 6.01 GiB。
   该测试只证明配置/模块/损失在 960 训练路径可执行，随机初始化损失值不是
   训练结果。
3. 验证路径单批冒烟：12/12 配置加载真实验证集 batch=2、`model.eval()` 前向与
   OBB PostProcessor 成功；输出 300 个 query 的框/分数有限，标签落在 0..4，
   框形状 `[2,300,5]`。基线几何单元验证：1000×2000 原图上 100×50 的 OBB
   拉伸到 960 后，经 `aug_size=960` 解码恢复为
   `[cx=500.0, cy=1000.0, w=100.0, h=50.0, angle=0.0]`。

## 4. 运行方式与前置条件

从仓库根目录运行，例如 baseline：

```bash
python tools/train/train.py \
  -c configs/custom_obb/work_cls5/wcls5_baseline.yml \
  --seed=0
```

其它消融只需替换 `-c` 文件名。前置条件：

- 依赖 `./ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth`（本机与 168 均已具备）。
- 数据默认指向 168 解压目录；若在当前 168 以外的机器运行，需要同步数据并
  修改本目录基线的两个 `img_folder`/`ann_folder`（或通过外部配置覆盖），
  不要修改派生文件。
- 派生配置共享上述 60 epoch 公共基线；启动时间与最终精度尚未由本次配置校验测量。
- **dA1 当前被阻断**：业务数据尚无 5 类、960 输入的 YOLO11x-OBB 教师权重。
  配置中 `teacher_ckpt: ./ckpts/work_cls5_yolo11x_obb_teacher_best.pt` 是占位
  路径，`teacher_source` 指向 168 已存在的
  `/home/cx/cx_dir/projects/model_research/yolo11_teacher/ultralytics_update`。
  `OutputKD` 在 epoch 41 才惰性加载教师并校验 `nc==5`。注意：公共基线现为
  60 epoch，而 dA1 的 `start_epoch=41`/`end_epoch=90` 仍沿用 DOTA 90 epoch
  参考，因此实际只会在 ep41–59 启用 KD；在替换真实教师权重前需确认是否将
  KD 窗口按 60 epoch 调整，不能直接完整启动该配置。
