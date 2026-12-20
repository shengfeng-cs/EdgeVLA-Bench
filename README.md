# EdgeVLA-Bench

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.8 / 2.12](https://img.shields.io/badge/PyTorch-2.8%20%7C%202.12-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo 3.3](https://img.shields.io/badge/MuJoCo-3.3-0F766E)](https://mujoco.org/)
[![Rollouts 1,534](https://img.shields.io/badge/MuJoCo%20Rollouts-1%2C534-4338CA)](docs/EDGE_VLA_WHITEPAPER.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**面向端侧芯片选型的跨范式 VLA 性能建模、模块级混合量化、融合算子收敛与 MuJoCo 闭环评测框架**  
*PC-to-Cloud Edge-Deployment Benchmark for Autoregressive, Flow-Matching, and Action-Chunking Policies*

面向四大代表性具身智能范式（**OpenVLA-7B 自回归**、**$\pi_{0.5}$-3.5B 流匹配**、**SmolVLA-450M 轻量流匹配**、**ACT-52M 专用双臂策略**），覆盖 **RTX 4060 8GB（端侧极限验证）+ Linux RTX 4090D 24GB（Triton/CUDA Graph 融合加速与 95% Wilson CI 大样本统计验证）**，累计完成 **1,534 局跨具身 MuJoCo 物理闭环仿真** 与 **20 组融合后端 Roofline 收敛实测**。

---

## 核心三支柱

| 模块 | 对标方法 | 核心能力 |
|---|---|---|
| **1. `profiler`**（Roofline 性能建模 + 实测标定 + 芯片推荐） | *VLA-Perf* & *VLA-HWBench* | 按阶段拆解 **CPU 预处理 / ViT / VLM Prefill / Action Head** 的 FLOPs、访存量与算术强度；建模 **ARM CPU 预处理占比**、**统一内存争抢**与 **p99 热节流尾延迟**；内置 RTX 4060、Jetson Orin Nano/NX/AGX Orin、Jetson Thor T4000/T5000、地瓜旭日 S600 硬件档案；提供 **`edgevla calibrate`**（本地 CUDA Event 分阶段标定）与 **`edgevla recommend`**（端侧芯片与调度推荐）。 |
| **2. `quant`**（模块级低比特量化与敏感度引擎） | *QVLA* | 支持真实降显存的打包 **INT8 / INT4 (g128)**、`bitsandbytes` NF4、`torchao` INT8 及模拟 **W8A8 / W4A8** 动态激活量化；支持 `vision` / `vlm` / `action_expert` 独立配精度与单模块消融；内置 **`meta` 骨架 + `mmap=True` 零拷贝加载**与未用 `lm_head` 卸载，让 **3.5B $\pi_{0.5}$ 最低仅需 ~2.8 GB 显存**即可在 8GB GPU 上稳定运行。 |
| **3. `sim`**（跨具身 MuJoCo 闭环端侧压测） | *VLALAGBENCH* / *TIDAL* | 同时覆盖 **Franka Panda 7-DoF (20 Hz，LIBERO-Spatial & LIBERO-Long)** 与 **ALOHA 双臂 14-DoF (50 Hz，`AlohaTransferCube-v0` & `AlohaInsertion-v0`)**；原生兼容 Windows WGL 渲染与非 ASCII/中文路径 VFS；内置 **对数正态长尾（p99）延迟注入**、**Sync / Async Naive / Async RTC（余弦重叠平滑）** 调度器与 **光照/噪声/模糊/JPEG 视觉扰动**，输出 5 标签交互式离线 HTML 仪表板与同步对比 GIF。 |

---

## 代表性跨具身与跨范式闭环实证（累计 **1,534 局** MuJoCo 仿真）

### 1. 跨架构 × 融合算子 × 大样本（95% Wilson CI）核心结论

| 实证维度 | 核心实测对比（RTX 4090D 24GB 大样本 + RTX 4060 8GB） |
|---|---|
| **Triton + `torch.compile` Roofline 收敛（20 组后端）** | Linux CUDA Graph 编译彻底击穿 Eager 启动墙：**ACT-52M** `9.7 → 2.8 ms`（**3.44×，Ratio `0.85×`**）；**SmolVLA-450M** `321.6 → 56.0 ms`（**5.74×，Ratio `3.56×`**）；**$\pi_{0.5}$-3.5B** `232.2 → 96.5 ms`（**2.41×，Ratio `1.38×`**）；**TorchAO INT4 TinyGEMM** 比软件打包 INT4 实测快 **2.42×–4.33×**。 |
| **自回归 H=1 vs 流匹配 Chunking（AGX Orin 端侧延迟）** | 同芯片 AGX Orin 延迟下：**OpenVLA-7B (AR H=1)** 崩塌至 **0.0%（0/10）**，平均 **370.5/440 步停顿（1.6 Hz）**；**$\pi_{0.5}$-3.5B (FM K=3, H=15)** 异步执行保持 **93.3% `[78.7%, 98.2%]`（28/30）**，轨迹 Jerk 仅 **`0.0464`**（平滑 **13×**）。 |
| **$\pi_{0.5}$-3.5B 全精度 BF16 vs 原生 Ada FP8（30 eps/组）** | 全部 10 个 LIBERO-Long 任务上，原生 Ada **FP8** 与完整 **BF16** 逐局持平：Clean 均为 **90.0%（27/30）**、Heavy OOD 均为 **93.3%（28/30）**，显存直降 **-30%**（`7,279 → 5,085 MB`）；SmolVLA 上 FP8 达 **76.7%（23/30）**，完胜模拟 W4A8 崩塌（**46.7%，14/30**）。 |
| **Flow Matching 去噪步数 `K=10→3→1` 容量分水岭（30 eps/组）** | **$\pi_{0.5}$-3.5B** 在 `K=3` 和 `K=1` 均达 **100.0% `[88.6%, 100.0%]`（30/30）**（GPU 加速 **1.76×–2.28×**，`K=3` Jerk 最低 `0.0465`）；轻量 **SmolVLA-450M** 随步数减少单调下滑 **66.7% → 60.0% → 50.0%**，证实动作专家容量决定流场平直度。 |
| **QVLA 异构混合精度（全 4 范式验证）** | 3.5B 单模块审计证实 VLM 单位显存误差仅为 ViT/Action 的 **1/2.1**；在 **OpenVLA-7B** 上 `mixed_vit16_vlm4_act8` 相比全 NF4 同时实现 **空闲提速 +32.6%（353.8 vs 469.1 ms）**、**开环 RMSE 降 22.1%** 与 **闭环 Jerk 降 24.5%（0.3794 vs 0.5026，70% SR）**；在 SmolVLA Heavy 扰动下亦超全局 INT4 **+6.6% SR**。 |
| **单帧 SmoothQuant W8A8 闭环失效警示（30 eps/组）** | 仅用首帧静态校准的 `SmoothQuantLinear` 在动态闭环轨迹中因状态分布漂移导致成功率崩塌（SmolVLA **3.3%**，ALOHA **23.3%**），定量证明具身激活校准必须基于**多帧闭环轨迹统计**而非静态单帧。 |
| **ALOHA 50Hz 120ms 边缘延迟（30 eps/组）** | **`async_rtc (b=4)`** 达 **90.0% `[74.4%, 96.5%]`（27/30）**，将停顿从 Sync 的 **40.0 步**压至 **5.8 步（-86%）**，轨迹 Jerk 降至全场最低 **`0.0311`**。 |

![Cross-Paradigm Edge Latency Proof: OpenVLA-7B AR H=1 vs Pi0.5 FM Chunking](docs/assets/demo_06_ar_vs_fm_orin.gif)

![ALOHA 50Hz Sync vs Async RTC](docs/assets/demo_01_aloha_50hz_sync_vs_rtc.gif)

![LIBERO-Long Heavy Perturbation Quantization Proof](docs/assets/demo_02_libero10_heavy_pert_quant.png)

![Flow Matching Denoising Steps Ablation](docs/assets/demo_05_denoising_k_pareto.png)

> 完整 1,534 局实验数据（含 RTX 4060 444 局 + RTX 4090D 1,090 局 95% Wilson CI）、20 组融合后端 Roofline 收敛表、OpenVLA-7B 跨范式对照与端侧芯片选型矩阵，请阅读技术白皮书：[docs/EDGE_VLA_WHITEPAPER.md](docs/EDGE_VLA_WHITEPAPER.md)。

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
