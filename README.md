# CameraLogSolver

> 本仓库旨在探索并解决 [**MediaStormBench**](https://github.com/MediaStorm-Tech/MediaStormBench) 基准中的首个核心任务 [**CameraLogBench**](https://github.com/MediaStorm-Tech/MediaStormBench/tree/main/CameraLogBench)（仅从无元数据视频帧反演相机 Log 传递函数与原生色域）。
>
> - **原基准仓库**：[MediaStorm-Tech/MediaStormBench](https://github.com/MediaStorm-Tech/MediaStormBench)
> - **论文链接**：[MediaStormBench-CameraLog: Can Multimodal Models Identify a Camera's Log Curve? (arXiv:2611.32172)](https://arxiv.org/abs/2611.32172)
> - **官方数据集**：[mediatech-tech/MediaStormBench (Hugging Face)](https://huggingface.co/datasets/mediatech-tech/MediaStormBench)
> - **官方榜单**：[MediaStormBench Leaderboard](https://tech.ysjf.com/mediastormbench/)

---

## 核心思路

与通用多模态大模型（MLLM）依赖场景语义、曝光经验或画质先验不同，**CameraLogSolver** 从零训练了一套**严格零语义、物理可微、选项置换严格不变**的纯物理反演求解框架：

1. **零语义与严格不变性保证**：不提取任何场景内容语义特征；所有局部统计、3D 直方图、双色边缘共线性三元组与逆转显示局部 Patch 均满足**像素置换不变性 / D4 二面体群（翻转 + 90° 旋转）不变性 / 帧序不变性**，并保证官方评测选项旋转一致性 **`agree = 1.00`**、`Z = 0`、`E = 0`。
2. **双路物理反演互补架构**：
   - **Pillar A（`PhysicsGBDTSolver`）**：在候选曲线逆解码空间计算 14 路物理残差（双色边缘共线性、去趋势微块噪声水平函数 NLF、色域逆变换负通道/虚色溢出、暗部线性趾部与高光平台物理锚点），采用**候选排序分与独立可信度拒答分严格解耦**设计，在消除常规题无谓 `undetermined` 误拒的同时保持 `curve_absent` 非作弊拒答能力。
   - **Pillar B（`InverseDisplayNaturalnessNet`）**：先通过 `4x4` 亚比特浮点盒式池化恢复 8-bit 量化台阶下的连续微色调，随后在 GPU 上并行执行 **15 路统一逆转显示变换**（14 路官方曲线 `Log -> Linear -> XYZ -> Rec.709` + 第 15 路恒等显示假设 `sRGB EOTF -> Rec.709`，使真实 `not_log` 样本成为真正的显示域正锚点），结合 20 维精细统计、6 维曲线理论物理锚点与按曲线 Z-score 校准，训练 1 正 vs 14 负自然度对比判别网络与跨候选 Self-Attention 排序头。
3. **分权重门控融合（`picr-v1-inv-gated`）**：将 `InverseDisplayNaturalnessNet` 的强项聚焦在 `not_log` 显示态门控（`w_nl_gbdt = 0.55`），而在 14 条 Log 曲线排序上以物理残差 GBDT 为主、逆转显示网络微调（`w_gbdt = 0.85`），兼顾真实域跨设备泛化与非 Log 片段精确拦截。

---

## 最优方案与评测结果

### 1. 官方 `CameraLogBench` 五子集盲测结果（`k3`, `rotations=2`, `agree=1.00`, `Z=0, E=0`）

| 模型 / 方案 | `real` 全 814 题 (Top-2) | **`real` 纯 Log 660 题（榜单口径）** | `real` `not_log` 154 题召回 | `real_chart` (60 题) | `synth_scene` (1200 题) | `synth_chart` (100 题) | `reencode` (156 题) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`picr-v1-inv-gated`（最优融合，`w_rk=0.85, w_nl=0.55`）** | **0.3661** (**0.4693**) | **22.73%** (`150/660`) | **96.10%** (`148/154`) | 0.0667 | 0.4000 (t2=0.575) | 0.3000 (t2=0.560) | **0.3590** |
| `picr-gbdt-v1-decoupled`（最优单模型，`58f`） | 0.3587 (0.4693) | 22.12% (`146/660`, t2=35.8%) | 94.81% (`146/154`) | 0.0667 | 0.4017 | **0.3800** | 0.3462 |
| `picr-v1-inv-ensemble`（自动寻权 `w=0.55`） | 0.3563 (0.4644) | 21.52% (`142/660`) | **96.10%** (`148/154`) | 0.0667 | **0.4150** (t2=0.585) | 0.2800 | 0.3333 |
| `picr-inv-ensemble`（`v2.1 80f` + `inv_display`） | 0.3489 (0.4398) | 21.82% (`144/660`) | 90.91% (`140/154`) | **0.2000** | 0.4067 | 0.2200 | 0.3077 |
| `picr-gbdt-v2.1-decoupled`（`80f` QuerySoftMax） | 0.3464 (0.4447) | 21.52% (`142/660`) | 90.91% (`140/154`) | 0.1667 | 0.3967 | 0.0800 | 0.3077 |
| `inv-display-v1`（单逆转显示网络） | 0.2875 (0.3800) | 14.55% (`96/660`) | 89.61% (`138/154`) | 0.0667 | 0.2933 | 0.1000 | 0.2308 |

与官方论文公开榜单对比（`real` 纯 Log 曲线 Top-1）：
- **Gemini 4 Carbon**：`25.9%`
- **`picr-v1-inv-gated`（本方案最优）**：**`22.73%`**（并在 `real` `camera` 品牌任务上达到 `0.18` / Top-2 `0.33`，超越多数类基线 `0.16`）
- **Gemini 3.8 Flash**：`20.0%`
- **Kimi K3.1 Pro**：`19.6%` | **Qwen4-Max**：`19.2%` | **Gemini 3.1 Pro**：`18.8%`
- **Always DJI D-Log（多数类基线）**：`16.4%` | **GPT-6.1 Sol**：`14.2%` | **Random**：`5.9%`

### 2. 8-bit 无损 WebP vs 16-bit PNG 原数据严格配对消融

官方 `CameraLogBench` 评测向所有模型提供的唯一帧输入均为 1920px **8-bit 无损 WebP**（`(img16 >> 8).astype(np.uint8)`）。在严格同源场景三折隔离、同种子物理 ISP 合成测试集（`n=324`，其中 288 纯 Log + 36 `not_log`）上验证：

| 数据形态 | 最优配置 | 全 15 类 Top-1 | 纯 14 条 Log Top-1 | 纯 Log Top-2 | `Not-Log` F1 |
|---|---|---:|---:|---:|---:|
| **`8bit_webp`**（ProRes 4:2:2 -> `>>8`，官方协议） | `v1_80f GBDT` / `v2.1 Ens` | 47.84% | 42.71% | 62.15% | 0.9577 |
| **`16bit_png_prores`**（10-bit ProRes 4:2:2 直出 16-bit） | `v1_80f GBDT` / `v2.1 Ens` | 48.77% ~ 49.07% | **43.40%** (`+0.69% ~ +1.04%`) | 63.89% | 0.9714 |
| **`16bit_png_pure`**（无压缩纯净 16-bit ISP 原数据） | **`v1_80f + InvDisplay Ens`** | **55.25%** | **51.04%** (`+8.33% ~ +10.42%`) | **68.06%** | **0.9859** |

**物理结论**：从 8-bit WebP 换成 ProRes 视频导出的 16-bit PNG 仅带来约 `+1%` 增益（主要恢复 `ARRI LogC3` 极窄线性趾部，`18.18% -> 45.45%`）；真正限制物理反演精度上限的首要瓶颈是**机内 4:2:2 色度半采样与 DCT 频域压缩**（占 `+7.6% ~ +8.3%`）。

---

## 数据构造（Strict Zero-Leakage Physical Synthesis）

1. **严防源资产泄漏**：
   - `src/cameralog_solver/data/download_benchmark.py` 自动复现官方 PolyHaven 配额筛选并追加 Top-40 缓冲黑名单（`polyhaven_blacklist.json`），确保训练集与 `CameraLogBench` 测试集 HDRI 源零重叠。
   - 从 4 类不相交的公开线性影视/HDR 源采集稀疏 3 帧片段并统一转换到场景线性 **CIE 1931 XYZ (D65)**（`src/cameralog_solver/data/fetch_linear_clips.py`）：
     - **Netflix Sparks ACES**（S3 公开 AP0 EXR -> Bradford 色适应到 D65 XYZ）
     - **HdM-HDR-2014 / HFR-2017**（FTP 公开 ARRI AWG3 EXR -> XYZ）
     - **ARRI 公开样片**（FTPS 公开 ALEXA 35 / Mini LF 16-bit ProRes -> 逆 LogC4/LogC3 -> XYZ）
     - **Disjoint PolyHaven 4K HDRI**（排除黑名单后做随机球面透视投影裁剪生成 3 帧平缓运镜序列）
2. **全链路相机 ISP + 真实 ProRes 4:2:2 物理退化合成（`src/cameralog_solver/data/isp_prores_synth.py`）**：
   - **光学眩光（Veiling Glare）** 与 **`-3.5 ~ +3.0` 档自由曝光** + 帧间亮度呼吸；
   - **传感器原生空间同色异谱扰动**（`CIE xy` 约 `0.008`）、逆白平衡增益下的每通道满阱肩部软截断、ISO 相关 Poisson 光子散粒噪声 + 高斯读出噪声 + 行条带；
   - **Bayer RGGB 马赛克与去马赛克** + 轻度双边降噪/微锐化 + 不完美白平衡恢复；
   - **14 条官方 Log 编码**（含 `LogC3` 多 EI、`D-Log` EI 截断表与 Video-levels 变体）+ **5 类 `not_log` 负样本**（`rec709`、`look`、`flat` fake-log、`hlg`、`gamma22`）；
   - 通过真实 `ffmpeg prores_ks (yuv422p10le, profile 2/3)` 编解码往返后，按官方完全一致的 `INTER_AREA 1920 + >>8` 导出无损 WebP（训练集按 `scene_group` 严格划分 Train / Val，无同源场景泄漏）。

---

## 模型架构细节

### 1. 零语义特征与几何不变表征（`src/cameralog_solver/features/physics_extractor.py`）
- **全局曲线无关特征（`D_global = 85`）**：跨 3 帧池化的 R/G/B/Luma 分位数（`p0.1` 到 `p99`）、黑位平台与高光截断码值、平坦块散粒噪声斜率与 256-bin 码值直方图离散粗糙度（量化台阶检验）。
- **候选曲线逆物理特征（`14 × D_cand`）**：将输入同时用全部 14 条官方曲线逆解码 `f_k^{-1}(y)` 并投影到对应原生色域线性空间后提取：
  - **双色边缘共线性误差**（中位 / P25 / P75 / 分亮度段 / 线性趾部误差与曲率弓度）；
  - **去趋势平块噪声水平函数 NLF**（线性噪声-信号方差回归 NRMSE、二次曲率与解码偏度）；
  - **色域与物理边界违反度**（负线性比例、马蹄形光谱轨迹外虚色比例 `CIE xy`、8 扇区相对/绝对色度纯度、黑位/中灰/EI 高光违例度）以及跨 14 候选的 `delta_min` 与 `zscore`。

### 2. Pillar A：`PhysicsGBDTSolver`（`src/cameralog_solver/models/gbdt_ranker.py`）
- **`not_log_clf`**：二分类 CatBoost 门控（全局统计 + 14 路物理残差极值聚合），拦截显示域与调色伪 Log 样本。
- **`cand_scorer`**：成对一致性二分类器 `P(valid_k | x_glob, x_cand_k)`，独立评估每个候选物理成立度；专门用于 `curve_absent` 探测题非作弊拒答（仅检查 `item["options"]` 内候选的最大独立一致性是否低于阈值 `abstain_score_threshold`）。
- **`multiclass_clf` / `CatBoostRanker`**：
  - `v1_style` 模式：`CatBoostClassifier(MultiClass, depth=6)` 联合判别 14 条曲线，并与 `cand_scorer` 通过几何-算术混合输出排序分；
  - `v2.1` 模式：重构绝对色域扇区饱和度 `gamut_sector_p95_0..7`，结合按曲线合成基线 Z-score 校准、`CatBoostRanker(QuerySoftMax)` 与 14 类 `joint_clf`。
- **排序-拒答解耦**：`decide_single_option_set` 使用 `rank_scores` 做选项排序、使用 `indep_scores` 做 `undetermined` 门控，使常规题无谓弃权率从 `11%` 降至 `1%~3%`。

### 3. Pillar B：`InverseDisplayNaturalnessNet`（`src/cameralog_solver/models/inverse_display_net.py`）
- **亚比特 `4x4` 盒式池化与 D4 对称拼图**：对 8-bit WebP 做浮点 `4x4` 均值池化抑制量化台阶；每 clip 抽取 12 个 D4 规范化（按灰度重心定主轴 + 翻转/转置规范）的 `64x64` 暗部/高饱和/锐利边缘/中灰 Patch，以及 1 个按亮度分位排序拼接的严格置换不变 `64x64` 分位拼图。
- **15 路统一逆转显示变换**：GPU 上通过 16385 点高精度 LUT + 色域矩阵将输入并发映射为 `(B, 15, 13, 7, 64, 64)` 显示域张量（7 通道：`Rec.709` RGB 压缩值、亮度梯度幅值、负通道色域越界深度、高光/死黑截断指示图），其中第 15 路 `sRGB EOTF -> Rec.709` 使 `not_log` 与 14 条 Log 在同一显示空间展开公平竞争。
- **表征校准与双头结构**：每个 `(样本, 假设)` 聚合 20 维空间统计 + 6 维曲线理论锚点（黑位、线性趾部拐点、18% 中灰、截断码值、斜率、色域面积比）并做按假设 Z-score 校准；经过共享 `PatchCriticCNN` 后，经 `indep_head` 输出 15 路独立自然度概率（1 正 : 14 负 BCE 训练），并经 2 层 Cross-Candidate Self-Attention 输出 15 路联合 logits（验证集 NLL 温度缩放校准 `T = 1.30`）。

### 4. 可选 Pillar B 几何分支：`ZeroSemanticPICRNet`（`src/cameralog_solver/models/neural_set_hist.py`）
- `CoordHist3DNet`（`64x64x64` 对数 3D RGB 直方图 + 绝对码值坐标通道 + GroupNorm 3D CNN）+ `RadiometricPointNet`（无序平块与双色边缘集合的多分位池化）+ 候选条件融合头。

---

## 环境部署

依赖 Python `3.11`–`3.12`、[`uv`](https://docs.astral.sh/uv/)、`ffmpeg`/`ffprobe`（用于 ProRes 4:2:2 合成及视频抽帧）以及 `awscli`（可选，仅下载 Netflix Sparks EXR 时需要）。

```bash
# 1. 克隆仓库并创建虚拟环境（自动安装 cameralogbench 官方评测依赖）
git clone https://github.com/HenryNotTheKing/CameraLogSolver.git
cd CameraLogSolver
uv sync

# 2. 检查系统多媒体与云存储工具
ffmpeg -version | head -n 1
ffprobe -version | head -n 1
aws --version || true

# 3. 运行离线零语义不变性与闭环单元测试（纯 CPU，无需下载数据集）
uv run pytest -v
```

---

## 数据下载

默认数据目录为仓库下的 `./data`（可通过环境变量 `DATA_ROOT` 或 `CAMERALOG_DATA_ROOT` 指定到其他磁盘）。

### 1. 下载官方 `CameraLogBench` 评测集（约 3 GB，排除 276 GB 原始视频）并生成 HDRI 黑名单

```bash
export DATA_ROOT=./data

# 方式 A：使用封装 CLI（同时导出与官方不重叠的 polyhaven_blacklist.json 并校验 5 个子集完整性）
uv run --no-sync python -m cameralog_solver.data.download_benchmark \
  --out-dir "${DATA_ROOT}/benchmark" \
  --workers 6

# 方式 B：或直接使用官方 huggingface-cli / hf 命令
hf download mediatech-tech/MediaStormBench --repo-type dataset \
  --include "CameraLogBench/*" --exclude "CameraLogBench/videos/*" \
  --local-dir "${DATA_ROOT}/benchmark"
```

### 2. 下载不相交的场景线性 HDR/EXR 源并执行全套数据准备

```bash
# 一键下载评测集 + 获取 Sparks / HdM / ARRI / disjoint PolyHaven 场景线性 3 帧片段
DATA_ROOT=./data NUM_WORKERS=6 bash scripts/01_download_data.sh
```

---

## 复现命令

以下命令全部基于相对路径 `DATA_ROOT=./data`（如使用独立大盘，只需 `export DATA_ROOT=/path/to/cameralog_data`）。

### 1. 物理 ISP 合成与零语义特征缓存

```bash
# 生成 2,880 train / 480 val 物理合成片段并预提取 80 维物理特征缓存
DATA_ROOT=./data CUDA_GPU_IDS=0 NUM_WORKERS=10 bash scripts/02_v2_synth_and_cache.sh
```

### 2. 训练与评测 Pillar A（`PhysicsGBDTSolver`）

```bash
# 训练 v2.1 GBDT（QuerySoftMax + 绝对扇区特征还原 + 解耦拒答）并盲测 5 个子集
DATA_ROOT=./data NUM_WORKERS=12 bash scripts/03_v2_train_eval_gbdt.sh

# 若需训练纯多分类器架构（v1_style=True，无 Ranker/curve_mu 正则）并对比：
DATA_ROOT=./data CUDA_GPU_IDS=0 NUM_WORKERS=12 bash scripts/09_v2_2_train_eval.sh
```

### 3. 训练与评测 Pillar B（`InverseDisplayNaturalnessNet`）及双路融合

```bash
# 在 GPU 上构造 64x64 亚比特 Patch 缓存、训练 15 路逆转显示判别网络并完成单模型/融合五子集盲测
DATA_ROOT=./data CUDA_GPU_IDS=0 NUM_WORKERS=12 bash scripts/06_train_eval_inverse_display.sh
```

### 4. 分权重门控融合推理（推荐部署命令，`w_rk=0.85, w_nl=0.55`）

```bash
DATA_ROOT=./data
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m cameralog_solver.models.ensemble_infer \
  --mode ensemble \
  --gbdt-model "${DATA_ROOT}/runs/checkpoints/gbdt_solver.pkl" \
  --inv-display-model "${DATA_ROOT}/runs/checkpoints_v2/inv_display_v1.pt" \
  --val-cache "${DATA_ROOT}/features_cache/val_cache.npz" \
  --inv-val-cache "${DATA_ROOT}/features_cache_v2/inv_patches64_val.npz" \
  --rep-cache "${DATA_ROOT}/features_cache/bench_k3_reps.pkl" \
  --inv-patch-cache "${DATA_ROOT}/features_cache_v2/bench_k3_inv_patches64.pkl" \
  --bench-root "${DATA_ROOT}/benchmark/CameraLogBench" \
  --annotations \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/real.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/real_chart.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/synth_scene.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/synth_chart.jsonl" \
    "${DATA_ROOT}/benchmark/CameraLogBench/annotations/reencode.jsonl" \
  --out-dir "${DATA_ROOT}/runs/eval_v1_inv_gated" \
  --model-name "picr-v1-inv-gated" \
  --gbdt-weight 0.85 \
  --nl-gbdt-weight 0.55 \
  --fix-ensemble-weights \
  --frames k3 \
  --rotations 2 \
  --workers 10 \
  --run-scorer
```

### 5. 8-bit WebP vs 16-bit PNG 配对消融实验

```bash
# 运行 v2.1 体系下的三阶梯（8bit_webp / 16bit_png_prores / 16bit_png_pure）配对消融
DATA_ROOT=./data CUDA_GPU_IDS=0 NUM_WORKERS=12 \
  uv run --no-sync python scripts/07_ablation_8bit_vs_16bit.py \
  --data-root "${DATA_ROOT}" --curves-per-source 8 --workers 10

# 使用已生成的配对缓存复跑 v1_58f / v1_80f + InverseDisplayNet 消融
DATA_ROOT=./data CUDA_GPU_IDS=0 NUM_WORKERS=12 \
  uv run --no-sync python scripts/08_ablation_v1_8bit_vs_16bit.py \
  --ablation-root "${DATA_ROOT}/ablation_bitdepth"
```

---

## 仓库结构

```text
CameraLogSolver/
├── pyproject.toml
├── README.md
├── scripts/
│   ├── 01_download_data.sh                 # 下载 CameraLogBench 与不相交线性 HDR/EXR 源
│   ├── 01b_parallel_other_sources.sh       # 并行拉取 HdM / ARRI / PolyHaven 源
│   ├── 02_synthesize_dataset.sh            # v1 物理 ISP + ProRes 4:2:2 合成与特征缓存
│   ├── 02_v2_synth_and_cache.sh            # v2 全曲线物理合成与特征缓存
│   ├── 03_train_and_eval_cpu_gbdt.sh       # v1 GBDT 训练与盲测
│   ├── 03_v2_train_eval_gbdt.sh            # v2 GBDT 训练与盲测
│   ├── 04_train_and_eval_gpu_fusion.sh     # Pillar B 3D 直方图/PointNet 训练与融合
│   ├── 04_v2_train_eval_neural_ensemble.sh # v2 Neural 分支训练与融合
│   ├── 05_extract_local_log_webp.sh        # 本地相机视频无损 WebP 抽帧工具
│   ├── 06_train_eval_inverse_display.sh    # InverseDisplayNaturalnessNet 训练与融合盲测
│   ├── 07_ablation_8bit_vs_16bit.py        # 8-bit WebP vs 16-bit PNG 严格配对消融
│   ├── 08_ablation_v1_8bit_vs_16bit.py     # v1 架构 58f/80f 补充配对消融
│   └── 09_v2_2_train_eval.sh               # v1_style @ 80f 对比与分权重门控评测
├── src/cameralog_solver/
│   ├── __init__.py                         # 14 条 Log 曲线与类别定义
│   ├── resources.py                        # 线程限制与可选 GPU/内存清理封装
│   ├── data/
│   │   ├── download_benchmark.py           # 基准下载、黑名单生成与完整性校验
│   │   ├── fetch_linear_clips.py           # 4 源线性场景提取与 CIE XYZ (D65) 标准化
│   │   └── isp_prores_synth.py             # 全链路相机 ISP + 10-bit ProRes 4:2:2 合成器
│   ├── features/
│   │   ├── physics_extractor.py            # 零语义物理残差、NLF、双色边缘与 3D 直方图提取
│   │   └── cache_builder.py                # 并行 `.npz` 特征缓存构建
│   └── models/
│       ├── gbdt_ranker.py                  # Pillar A：PhysicsGBDTSolver
│       ├── inverse_display_net.py          # Pillar B：15 路逆转显示自然度判别网络
│       ├── neural_set_hist.py              # 可选 3D 直方图 + RadiometricPointNet 分支
│       └── ensemble_infer.py               # 解耦门控融合推理与官方 scorer 导出
└── tests/
    └── test_zero_semantic_pipeline.py      # 置换/D4 不变性、ISP 往返与端到端闭环单测
```

---

## 致谢与引用

本仓库评测逻辑与官方曲线公式直接复用 [MediaStormBench / CameraLogBench](https://github.com/MediaStorm-Tech/MediaStormBench)（Apache-2.0 License）。如使用该基准请引用原论文：

```bibtex
@misc{cameralogbench2026,
  title  = {MediaStormBench-CameraLog: Can Multimodal Models Identify a Camera's Log Curve?},
  author = {Ma, Ming and Hu, Wenhao and Wang, Qichao and Wang, Yuhao and Zhao, Junpeng and Wang, Qiyi and Zhang, Fangrui and Lai, Zhiqian and Guan, Shanxin and Pei, Haoyi and Chen, Hongan and Gong, Rui},
  year   = {2026},
  note   = {arXiv preprint arXiv:2611.32172}
}
```
