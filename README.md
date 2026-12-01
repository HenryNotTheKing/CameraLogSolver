# CameraLogSolver

本仓库用于探索并解决 [**MediaStormBench**](https://github.com/MediaStorm-Tech/MediaStormBench) 基准中的 [**CameraLogBench**](https://github.com/MediaStorm-Tech/MediaStormBench/tree/main/CameraLogBench) 任务——在完全无元数据的条件下，仅从视频帧反演相机的 Log 传递曲线与原生色域。

- **原基准仓库**：[MediaStorm-Tech/MediaStormBench](https://github.com/MediaStorm-Tech/MediaStormBench)
- **论文链接**：[MediaStormBench-CameraLog: Can Multimodal Models Identify a Camera's Log Curve? (arXiv:2611.32172)](https://arxiv.org/abs/2611.32172)
- **官方数据集**：[mediatech-tech/MediaStormBench](https://huggingface.co/datasets/mediatech-tech/MediaStormBench)
- **官方榜单**：[MediaStormBench Leaderboard](https://tech.ysjf.com/mediastormbench/)

---

## 最优方案结果（`picr-v1-inv-gated`）

本方案完全从零训练，不依赖任何视觉语义预训练或场景内容先验。在官方 `CameraLogBench` 全部 5 个子集盲测（`k3` 三帧、`rotations=2` 双选项顺序）中保证 **选项旋转一致性 `agree = 1.00`**、零解析失败（`Z = 0`）、零错误（`E = 0`）：

| 模型 | `real` 全 814 题 (Top-2) | **`real` 纯 Log 660 题（榜单口径）** | `real` `not_log` 召回 | `real_chart` | `synth_scene` | `synth_chart` | `reencode` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`picr-v1-inv-gated`（双路门控融合）** | **0.3661** (**0.4693**) | **22.73%** (`150/660`) | **96.10%** (`148/154`) | 0.0667 | 0.4000 | 0.3000 | **0.3590** |
| `PhysicsGBDTSolver`（单 Pillar A） | 0.3587 (0.4693) | 22.12% (`146/660`) | 94.81% (`146/154`) | 0.0667 | **0.4017** | **0.3800** | 0.3462 |
| `InverseDisplayNaturalnessNet`（单 Pillar B） | 0.2875 (0.3800) | 14.55% (`96/660`) | 89.61% (`138/154`) | 0.0667 | 0.2933 | 0.1000 | 0.2308 |

**与官方公开榜单对比（`real` 纯 Log 曲线准确率）**：

| 模型 | `real footage` | 说明 |
|---|---:|---|
| Gemini 4 Carbon | 25.9% | 闭源旗舰多模态大模型 |
| **`picr-v1-inv-gated`（本方案）** | **22.73%** | 零语义纯物理反演（`camera` 品牌任务亦达 `18.0%`，超多数类 `16.0%`） |
| Gemini 3.8 Flash | 20.0% | 闭源多模态大模型 |
| Kimi K3.1 Pro / Qwen4-Max / Gemini 3.1 Pro | 19.6% / 19.2% / 18.8% | 通用多模态大模型 |
| Always DJI D-Log / GPT-6.1 Sol / Random | 16.4% / 14.2% / 5.9% | 多数类基线 / 通用模型 / 随机基线 |

---

## 数据构造

为在不接触任何真实测试相机数据的前提下闭合 Sim-to-Real 鸿沟，合成管线严格遵守**零源资产泄漏**与**全链路相机物理退化**：

1. **无重叠线性源采集（`data/download_benchmark.py`、`data/fetch_linear_clips.py`）**：自动导出官方测试集所用 PolyHaven 资产及 Top-40 缓冲黑名单，从 4 个不相交公开源（Netflix Sparks ACES EXR、HdM-HDR 双 ALEXA EXR、ARRI 官方 16-bit 样片、黑名单外 PolyHaven 4K HDRI 透视运镜切片）提取 3 帧序列，统一经 Bradford 色适应转换至场景线性 **CIE 1931 XYZ (D65)**，并按 `scene_group` 严格隔离划分训练/验证集。
2. **相机 ISP + 10-bit ProRes 4:2:2 物理合成（`data/isp_prores_synth.py`）**：依次施加镜头眩光（Veiling Glare）、`-3.5 ~ +3.0` 档自由曝光、传感器原生空间同色异谱扰动、满阱高光软肩部、ISO 相关的散粒/读出/条带噪声、Bayer RGGB 去马赛克与微锐化，再编码为 14 条官方 Log 曲线（含多 EI 截断与 Video-levels 变体）及 5 类 `not_log` 调色负样本；最后经真实 `ffmpeg prores_ks (yuv422p10le)` 10-bit 4:2:2 编解码往返，按官方评测协议（`INTER_AREA` 1920px + `>> 8`）输出 8-bit 无损 WebP。

---

## 模型架构

整体采用**零语义物理残差 GBDT（Pillar A）+ 15 路统一逆转显示自然度判别网络（Pillar B）**的双路解耦门控架构，严格满足翻转/90° 旋转（D4 二面体群）不变性与帧序不变性：

1. **Pillar A：`PhysicsGBDTSolver`（`features/physics_extractor.py`、`models/gbdt_ranker.py`）**
   - 提取 85 维全局码值/平台/量化粗糙度特征，并对每条候选曲线逆解码至对应线性原生色域，计算 **58 维核心物理残差**（双色边缘三维共线性误差、去趋势微块噪声水平函数 NLF 线性度、逆变换负通道与光谱轨迹外虚色比例、8 扇区绝对色度纯度及黑位/高光平台锚点偏差）。
   - 由 `not_log_clf`（非 Log 门控）、`cand_scorer`（单候选独立物理成立度二分类器）与 `multiclass_clf`（14 类联合 CatBoost 分类器）组成。推理时将**候选排序分**与**独立可信度拒答分**严格解耦：仅当 `item["options"]` 内所有候选的独立一致性均低于阈值时触发 `undetermined`，在不泄漏题目信息的前提下兼顾常规题准确率与 `curve_absent` 拒答。
2. **Pillar B：`InverseDisplayNaturalnessNet`（`models/inverse_display_net.py`）**
   - 对 8-bit WebP 执行 `4x4` 浮点均值池化恢复亚比特连续阶调，抽取 12 个 D4 规范化的 `64x64` 局部块（暗部、高饱和、锐利边缘、中灰）与 1 个严格置换不变的分位拼图。
   - 在 GPU 上并发执行 **15 路统一逆转显示变换**（14 路官方曲线 `Log -> Linear -> XYZ -> Rec.709` + 第 15 路恒等显示假设 `sRGB EOTF -> Rec.709`，使真实 `not_log` 成为显示空间正锚点），结合 20 维空间统计、6 维曲线理论锚点与按假设 Z-score 校准，由共享 `PatchCriticCNN` + `indep_head`（1 正 : 14 负对比损失）+ 2 层跨候选 Self-Attention 输出温度校准（`T = 1.30`）概率。
3. **分权重门控融合（`models/ensemble_infer.py`）**
   - 逆转显示网络对“是否为正常显示态图像（`not_log`）”判别极准，但在真实跨相机曲线细粒度排序上存在一定 Sim-to-Real 偏移。因此最优融合将两项任务权重解耦：**`not_log` 门控采用均衡融合（`w_nl_gbdt = 0.55`）**，**14 条 Log 曲线排序以物理残差 GBDT 为主、逆转显示微调（`w_gbdt = 0.85`）**。

---

## 环境部署与数据下载

环境依赖 Python `3.11`–`3.12`、[`uv`](https://docs.astral.sh/uv/)、`ffmpeg`/`ffprobe`（ProRes 合成所需）及可选 `awscli`（拉取 Netflix Sparks EXR 源所需）。

```bash
# 1. 环境部署（自动拉取并安装官方 cameralogbench 评测包）
git clone https://github.com/HenryNotTheKing/CameraLogSolver.git
cd CameraLogSolver
uv sync

# 2. 运行离线不变性与闭环单元测试（纯 CPU，无需下载数据集）
uv run pytest -v

# 3. 下载官方 CameraLogBench 评测集（约 3 GB，不含原始视频）与 4 类无重叠场景线性源
DATA_ROOT=./data NUM_WORKERS=6 bash scripts/download_data.sh
```

若仅需单独下载官方 `CameraLogBench` 评测帧与标注：

```bash
hf download mediatech-tech/MediaStormBench --repo-type dataset \
  --include "CameraLogBench/*" --exclude "CameraLogBench/videos/*" \
  --local-dir ./data/benchmark
```

---

## 复现命令

默认数据与产物均存放在 `./data` 下（可通过 `DATA_ROOT=/path/to/data` 指定其他目录）：

```bash
# Step 1: 物理相机 ISP + 10-bit ProRes 4:2:2 合成与特征缓存构建
DATA_ROOT=./data CUDA_GPU_IDS=0 NUM_WORKERS=10 bash scripts/prepare_data.sh

# Step 2: 训练最优双路模型（PhysicsGBDTSolver + InverseDisplayNaturalnessNet）
DATA_ROOT=./data CUDA_GPU_IDS=0 NUM_WORKERS=12 bash scripts/train.sh

# Step 3: 运行分权重门控融合推理并输出全部 5 个官方子集的评测报告
DATA_ROOT=./data CUDA_GPU_IDS=0 NUM_WORKERS=10 bash scripts/evaluate.sh
```

评测报告（`.jsonl`、`_report.md`、`_report.csv`）将自动生成于 `./data/runs/eval_gated/`。

---

## 仓库结构

```text
CameraLogSolver/
├── pyproject.toml
├── README.md
├── scripts/
│   ├── download_data.sh            # 下载 CameraLogBench 评测集与无重叠线性 HDR/EXR 源
│   ├── prepare_data.sh             # 物理 ISP + ProRes 4:2:2 合成与特征缓存提取
│   ├── train.sh                    # 训练最优双路基座 (PhysicsGBDTSolver + InverseDisplayNet)
│   └── evaluate.sh                 # 分权重门控融合推理与官方五子集盲测评分
├── src/cameralog_solver/
│   ├── data/                       # 基准下载、黑名单生成、线性源标准化与 ISP/ProRes 合成
│   ├── features/                   # 零语义物理残差提取器与并行特征缓存构建
│   ├── models/                     # GBDT 求解器、15 路逆转显示网络与解耦门控推理器
│   └── resources.py                # 线程上限控制与显存清理封装
├── explorations/                   # 其他探索方向与位深/压缩消融实验脚本
└── tests/                          # 置换/D4 不变性、ISP 编解码与官方评分闭环单测
```

---

## 其他探索与局限

除上述主方案外，我们还系统探索了若干直觉上合理但在真实盲测中未取得净增益的方向，包括：（1）构建 `64×64×64` 3D RGB 码值直方图 CNN 配合无序微块/边缘集合 `RadiometricPointNet`（`src/cameralog_solver/models/neural_set_hist.py`），在高自由曝光下易受全局色调分布偏移影响；（2）将候选物理特征从 58 维扩充至 80 维并引入 `QuerySoftMax` GBDT Ranker 与按曲线合成基线 Z-score 校准，虽提升了合成验证集与实拍图卡表现，但因过度依赖合成色域边缘越界统计而在 `synth_chart` 与真实视频上泛化下降；（3）将 `InverseDisplayNaturalnessNet` 按合成验证集最优等权（`~0.45`）直接混入曲线排序，会被其较大的 Sim-to-Real 差距拉低真实纯 Log 精度；以及（4）开展同源配对的 **8-bit WebP vs 16-bit ProRes PNG vs 无压缩 16-bit ISP PNG** 消融，证实仅将评测帧换为 ProRes 导出的 16-bit PNG 仅提升约 `+1%`（真正吃掉约 `+8%` 精度上限的是机内 4:2:2 色度半采样与 DCT 压缩）。上述探索代码均完整保留在 `explorations/` 目录下，欢迎感兴趣的读者自行运行与拓展。

---

## 致谢与引用

本仓库曲线数学定义与评测打分直接基于 [MediaStormBench / CameraLogBench](https://github.com/MediaStorm-Tech/MediaStormBench)（Apache-2.0 License）。如使用相关基准或代码，请引用原论文：

```bibtex
@misc{cameralogbench2026,
  title  = {MediaStormBench-CameraLog: Can Multimodal Models Identify a Camera's Log Curve?},
  author = {Ma, Ming and Hu, Wenhao and Wang, Qichao and Wang, Yuhao and Zhao, Junpeng and Wang, Qiyi and Zhang, Fangrui and Lai, Zhiqian and Guan, Shanxin and Pei, Haoyi and Chen, Hongan and Gong, Rui},
  year   = {2026},
  note   = {arXiv preprint arXiv:2611.32172}
}
```
