# EdgeVLA-Bench

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo 3.3](https://img.shields.io/badge/MuJoCo-3.3-0F766E)](https://mujoco.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**PC 端仿端侧 VLA 性能建模、模块级量化敏感度审计与跨具身 MuJoCo 闭环评测框架**  
*PC-First Edge-Environment Pre-Deployment Benchmark for Vision-Language-Action (VLA) & Action-Chunking Policies*

面向具身智能策略（**SmolVLA-450M**、**$\pi_0$ / $\pi_{0.5}$-3.5B**、**OpenVLA-7B**、**ACT-52M**），围绕 **“先在单卡 8GB 消费级 PC 上完成 Roofline 性能建模、实测标定、混合量化与抗延迟闭环压测 → 确认压缩与调度处方可行 → 再选型迁移至端侧芯片”** 的工程范式构建。

---

## 核心三支柱

| 模块 | 对标方法 | 核心能力 |
|---|---|---|
| **1. `profiler`**（Roofline 性能建模 + 实测标定 + 芯片推荐） | *VLA-Perf* & *VLA-HWBench* | 按阶段拆解 **CPU 预处理 / ViT / VLM Prefill / Action Head** 的 FLOPs、访存量与算术强度；建模 **ARM CPU 预处理占比**、**统一内存争抢**与 **p99 热节流尾延迟**；内置 RTX 4060、Jetson Orin Nano/NX/AGX Orin、Jetson Thor T4000/T5000、地瓜旭日 S600 硬件档案；提供 **`edgevla calibrate`**（本地 CUDA Event 分阶段标定）与 **`edgevla recommend`**（端侧芯片与调度推荐）。 |
| **2. `quant`**（模块级低比特量化与敏感度引擎） | *QVLA* | 支持真实降显存的打包 **INT8 / INT4 (g128)**、`bitsandbytes` NF4、`torchao` INT8 及模拟 **W8A8 / W4A8** 动态激活量化；支持 `vision` / `vlm` / `action_expert` 独立配精度与单模块消融；内置 **`meta` 骨架 + `mmap=True` 零拷贝加载**与未用 `lm_head` 卸载，让 **3.5B $\pi_{0.5}$ 最低仅需 ~2.8 GB 显存**即可在 8GB GPU 上稳定运行。 |
| **3. `sim`**（跨具身 MuJoCo 闭环端侧压测） | *VLALAGBENCH* / *TIDAL* | 同时覆盖 **Franka Panda 7-DoF (20 Hz，LIBERO-Spatial & LIBERO-Long)** 与 **ALOHA 双臂 14-DoF (50 Hz，`AlohaTransferCube-v0` & `AlohaInsertion-v0`)**；原生兼容 Windows WGL 渲染与非 ASCII/中文路径 VFS；内置 **对数正态长尾（p99）延迟注入**、**Sync / Async Naive / Async RTC（余弦重叠平滑）** 调度器与 **光照/噪声/模糊/JPEG 视觉扰动**，输出 5 标签交互式离线 HTML 仪表板与同步对比 GIF。 |

---

## 代表性跨具身闭环实证（444 局 MuJoCo 物理仿真）

| 实证维度 | 关键对比结果 |
|---|---|
| **ALOHA 50Hz 120ms 边缘延迟** | `sync` 卡顿 41.4 步导致成功率跌至 60%；**`async_rtc (b=4)`** 将成功率拉回 **100%（10/10）**，停顿减少 **86%**，轨迹 Jerk 降至全场最低 **`0.0297`**。 |
| **LIBERO-Long 强视觉扰动（QVLA）** | 保留 ViT 为 BF16 的 **`mixed_vit16_vlm4_act8`** 相比全局 INT4 在 SmolVLA（**40% vs 30%**）和 $\pi_{0.5}$（**100% vs 90%**）上均提升 **+10% SR**；3.5B 单模块审计证实 VLM 量化单位误差仅为 ViT/Action 的 **1/2.1**。 |
| **Flow Matching 去噪步数 `K` 消融** | **`K = 10 → 3`**：SmolVLA 实测提速 **2.12×** 且成功率反升至 **80%**（`K=1` 跌至 50%）；$\pi_{0.5}$ 在 `K = 5 / 3 / 2 / 1` 全程保持 **100%（10/10）** 成功率，`K=3` Jerk 降 **23%**。 |
| **激活量化风险（W4A8 vs W4A16）** | `fake_w4a8_all` 在 SmolVLA 上导致成功率崩塌至 **25%**，在 $\pi_{0.5}$ 上 RMSE 为 W4A16 的 **1.72×**，在 ALOHA ACT 上令 Jerk 恶化 **+44%–49%**。 |
| **跨架构视觉域偏移** | 强视觉扰动下，任务专用 `ACT-52M`（ResNet18）从 70% 跌至 **0%**，而预训练 VLM 底座（$\pi_{0.5}$）保持 **100%**。 |

![ALOHA 50Hz Sync vs Async RTC](docs/assets/demo_01_aloha_50hz_sync_vs_rtc.gif)

![LIBERO-Long Heavy Perturbation Quantization Proof](docs/assets/demo_02_libero10_heavy_pert_quant.png)

![Flow Matching Denoising Steps Ablation](docs/assets/demo_05_denoising_k_pareto.png)

> 完整 444 局实验数据、RTX 4060 分阶段标定表、3.5B $\pi_{0.5}$ 单模块敏感度表与端侧芯片选型矩阵，请阅读技术白皮书：[docs/EDGE_VLA_WHITEPAPER.md](docs/EDGE_VLA_WHITEPAPER.md)。

---

## 环境安装（Windows / Linux · Python 3.10 · 8GB+ CUDA GPU）

```powershell
# 1. 创建虚拟环境并安装 CUDA 版 PyTorch
python -m venv .venv
.\.venv\Scripts\pip install torch==2.8.0+cu129 torchvision==0.23.0+cu129 --index-url https://download.pytorch.org/whl/cu129

# 2. 安装项目与依赖（含 MuJoCo / LIBERO / gym-aloha / LeRobot / 量化后端）
.\.venv\Scripts\pip install -e ".[quant,dev]" -c constraints.txt
```

> **运行时缓存隔离与低内存加载**：导入 `edgevla_bench` 时，[runtime_env.py](edgevla_bench/runtime_env.py) 会自动将 `TMP`/`HF_HOME`/`TORCH_HOME`/`CUDA_CACHE_PATH`/`LIBERO_CONFIG_PATH` 与 `hf-libero` 资源路径重定向到项目目录 `.cache/`，避免占用系统盘；预量化权重采用 `meta` 骨架 + `mmap=True` 零拷贝直载显存，避免操作系统页面文件暴涨。

---

## 快速使用

```powershell
# 1. Roofline 跨芯片理论延迟与显存预测矩阵 & 本地 GPU 分阶段标定
.\.venv\Scripts\edgevla roofline --out results/roofline_all.json
.\.venv\Scripts\edgevla calibrate --out results/calibration/roofline_calibration.json

# 2. 端侧芯片选型与部署处方推荐
.\.venv\Scripts\edgevla recommend --model pi05_libero --freq 20 --denoising-steps 3 --perturbation heavy
.\.venv\Scripts\edgevla recommend --model act_aloha --freq 50 --budget-usd 800

# 3. 模块级量化敏感度审计与 Flow Matching 去噪步数消融
.\.venv\Scripts\edgevla quant-audit --model smolvla_libero --suite libero_spatial --task-id 0 --out results/quant_audit.json
.\.venv\Scripts\python scripts/run_pi05_sensitivity.py --out-dir results/pi05_sensitivity
.\.venv\Scripts\python scripts/run_denoising_ablation.py --out-dir results/denoising_ablation

# 4. LIBERO-Long 单条件闭环压测（π₀.₅ 混合精度 + K=3 + AGX Orin 1.5x 延迟 + Async Naive）
$env:HF_HUB_OFFLINE="1"
.\.venv\Scripts\edgevla sim-bench `
  --model pi05_libero --quant mixed_vit16_vlm4_act8 --denoising-steps 3 `
  --suite libero_10 --task-ids 0 1 2 3 4 --episodes 2 `
  --edge-target jetson_agx_orin_64g --safety-scale 1.5 `
  --scheduler async_naive --horizon 15 --perturbation none `
  --gif-dir results/rollouts --out results/sim_pi05_l10.json

# 5. ALOHA 双臂 14-DoF 50Hz 单条件闭环压测
.\.venv\Scripts\edgevla sim-bench `
  --env-type aloha --aloha-task transfer_cube `
  --model act_aloha_transfer --quant int8_wo_all `
  --episodes 10 --horizon 50 --scheduler async_rtc --blend-steps 4 `
  --latency-ms 120 --gif-dir results/aloha_gifs --out results/sim_aloha.json

# 6. 生成 5 组同屏对比 Demo 与交互式多标签离线 HTML 总览仪表板
.\.venv\Scripts\python scripts/build_demo_comparisons.py
.\.venv\Scripts\python scripts/build_master_dashboard.py
```

---

## 目录结构

```text
EdgeVLA-Bench/
├── configs/
│   ├── hardware_profiles.yaml   # 端侧与 PC 芯片硬件档案（Orin / Thor / 4060 / S600）
│   └── model_profiles.yaml      # SmolVLA / Pi0.5 / Pi0 / OpenVLA / ACT 架构参数
├── docs/
│   ├── EDGE_VLA_WHITEPAPER.md   # 完整评测技术白皮书与芯片选型决策矩阵
│   └── assets/                  # 精选同屏对比视觉证据（PNG/GIF）
├── edgevla_bench/
│   ├── runtime_env.py           # 运行时缓存自动重定向至项目 `.cache/`
│   ├── profiler/                # 模块 1：Roofline 性能建模、本地 GPU 标定、芯片选型推荐器
│   ├── quant/                   # 模块 2：分模块 INT8/INT4/NF4/TorchAO/伪量化引擎与 meta+mmap 加载
│   ├── sim/                     # 模块 3：LIBERO + ALOHA MuJoCo 适配、延迟注入、Sync/Async/RTC、视觉扰动
│   ├── report/                  # 5 标签交互式离线 HTML 仪表板与同步对比动图生成器
│   └── cli.py                   # `edgevla` 命令行入口
├── scripts/                     # 全套可复现实验与可视化脚本
└── tests/                       # 单元测试（pytest -v tests）
```

## License

MIT License — see [LICENSE](LICENSE).
