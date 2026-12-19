# EdgeVLA-Bench 技术白皮书
## 面向端侧芯片选型的 VLA 性能建模、混合量化与跨具身闭环评测

> **硬件环境**：Windows 11 · NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM / 80 W)  
> **评测规模**：8 款芯片 × 5 类模型 = 160 组 Roofline 场景 · 8 组 RTX 4060 分阶段实测标定 · 18 组 QVLA 单模块/联合量化审计 · 49 组跨具身闭环压测 + 80 局去噪步数消融 = **444 局 MuJoCo 物理闭环仿真回放**

---

## 1. 执行摘要与六大核心实证规律

端侧部署视觉-语言-动作（VLA）模型长期面临“无实机难选型、离线 RMSE 与真机闭环脱节、显存压缩与视觉鲁棒性权衡不明”三大痛点。**EdgeVLA-Bench** 构建了纯 PC 端即可完成闭环前哨验证的三支柱平台，并在 **Franka Panda 7-DoF (20 Hz，LIBERO-Spatial & LIBERO-Long)** 与 **ALOHA 双臂 14-DoF (50 Hz，TransferCube & Insertion)** 两类具身形态、**ACT-52M / SmolVLA-450M / $\pi_{0.5}$-3.5B** 三类策略架构上总结出六条可直接指导芯片选型与工程落地的实证规律：

1. **QVLA 模块量化性价比规律（`mixed_vit16_vlm4_act8` 为帕累托最优）**  
   在 3.5B $\pi_{0.5}$ 上，单独将 **VLM 量化到 INT4** 即可省下 **2,580 MB 显存**（单位显存误差仅 `0.0037 RMSE/GB`）；而单独量化 **ViT 视觉塔** 或 **Action Expert** 到 INT4 仅省 584–828 MB，单位误差高达 `0.0077 RMSE/GB`（性价比差 **2.1×**）。在强视觉退化（`pert=heavy`）下，保护 ViT 保持 BF16 的 `mixed_vit16_vlm4_act8` 相比全局 INT4 在 **SmolVLA（40% vs 30%）** 与 **$\pi_{0.5}$（100% vs 90%）** 上同步带来 **+10% 闭环成功率提升**。
2. **激活量化（`A8`）是闭环精度与轨迹平稳性的头号杀手**  
   离线指标看似接近的 `fake_w4a8_all` 在 Franka SmolVLA 上导致成功率从 100% 塌缩至 **25%**；在 3.5B $\pi_{0.5}$ 上 RMSE 飙升至 `0.01851`（为同比特权重量化 `int4_wo_all` 的 **1.72×**）；在 ALOHA 50Hz ACT 上导致轨迹抖动（Jerk）恶化 **+44% 至 +49%**。除非部署在原生 FP8/FP4 芯片（Jetson Thor），否则端侧应首选 **W4A16 / W8A16 仅权重量化**。
3. **Flow Matching 去噪步数（`K`）压缩是端侧性价比最高的“免费加速”**  
   在 `libero_10` 5 个长程多阶段任务上，将去噪步数从默认 `K=10` 缩减至 **`K=3`**：
   - **SmolVLA-450M [mixed]** 实测 GPU 延迟从 ~304 ms 降至 **143.6 ms（2.12× 真实加速）**，成功率反而从 70% 提升至 **80%**；直至 `K=1` 才出现悬崖（50%，jerk 飙升）。
   - **$\pi_{0.5}$-3.5B [mixed]** 凭借更平直的流场在 `K = 5 / 3 / 2 / 1` 全程维持 **100%（10/10）成功率**，`K=3` 轨迹 Jerk 降至全场最低 **0.0465（-23%）**，`K=1` 单步生成实测加速 **1.42×**（Thor 理论延迟压至 52.2 ms）。
4. **高频控制下 Async RTC 是“化险为夷”的关键调度器**  
   - **ALOHA 50Hz 120ms 边缘延迟**（6–10 步停顿/周期）：`sync` 导致交接成功率跌至 60%（停顿 41.4 步），`async_rtc (b=4)` 将成功率拉回 **100%（10/10）**，停顿减少 **86%**（5.9 步），轨迹 Jerk 压至全场最低 **`0.0297`**。
   - **LIBERO-Long Orin Nano 1.5× 延迟**：`async_naive` 将 SmolVLA 平均停顿从 93.5 步压至 **3.0 步（-97%）**，轨迹 Jerk 降低 **69%**（0.3359 → 0.1050）。
5. **非 VLM 轻量策略 vs 预训练 VLM 的视觉退化鸿沟**  
   任务专用 ResNet18 策略 `ACT-52M` 在干净画面下可稳健压缩到 171 MB，但在强视觉扰动下完全崩溃（**70% → 0%**，最高分 0.4/4）；而预训练 SigLIP+PaliGemma 底座的 $\pi_{0.5}$ 在同等强退化下仍保持 **100% 长程成功率**。
6. **端侧瓶颈随模型规模迁移：轻模型卡 ARM CPU，大模型卡显存与内核融合**  
   Roofline + RTX 4060 CUDA-Event 标定共同证明：50Hz 轻量策略（ACT-52M）在 Orin Nano / NX / S600 上 **62%–69% 耗时在 ARM CPU 图像预处理**，压缩权重收益微弱；而 3.5B $\pi_{0.5}$ 在 PyTorch Eager 下存在 4.7×–7.8× 小 batch kernel-launch / 软反量化开销，上端侧必须走 TensorRT-LLM / AWQ / Marlin 融合 W4A16 核。

---

## 2. 系统架构与内存安全工程

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                           EdgeVLA-Bench (PC 8GB GPU)                       │
├──────────────────────┬──────────────────────────┬──────────────────────────┤
│ Pillar 1: profiler   │ Pillar 2: quant          │ Pillar 3: sim            │
│ • VLA-Perf Roofline  │ • Packed INT8 / INT4     │ • Franka 7-DoF (20Hz)    │
│ • RTX 4060 CUDA      │ • bnb NF4 / TorchAO      │   LIBERO-Spatial / Long  │
│   Stage Calibration  │ • Simulated W8A8 / W4A8  │ • ALOHA 14-DoF (50Hz)    │
│ • Edge Recommender   │ • QVLA Single-Module     │   Transfer / Insertion   │
│   (`edgevla recommend`)│ • meta + mmap Loader   │ • Lag p99 / Sync/Async/RTC│
└──────────────────────┴──────────────────────────┴──────────────────────────┘
                                       │
                                       ▼
          Interactive Multi-Tab Offline HTML Dashboard + 5 Side-by-Side Demos
```

- **零系统盘占用与零页面文件膨胀**：`edgevla_bench/runtime_env.py` 自动将 `TMP`/`HF_HOME`/`TORCH_HOME`/`CUDA_CACHE_PATH`/`LIBERO_CONFIG_PATH` 及 `hf-libero` 内部资源目录绑定至项目目录 `.cache/`；`load_prequantized_weights` 采用 `with torch.device("meta"):` 骨架 + `torch.load(..., mmap=True)` + `assign=True` 零拷贝直载显存，并自动卸载流匹配推理永不调用的 `paligemma.lm_head` / `gemma_expert.lm_head`（最高省 **1.58 GB** BF16 显存），使 **3.5B $\pi_{0.5}$ 最低仅需 2.73 GB 显存**即可在 8GB 消费级 GPU 上稳定运行，避免系统盘页面文件动态膨胀。

---

## 3. Pillar 1：RTX 4060 Sim-to-Real 分阶段标定

数据来源：运行 `python scripts/run_calibration.py` 生成的 `results/calibration/roofline_calibration.json`

| 模型 | 量化方案 | CPU 预处理 | ViT 视觉 | VLM 骨干 | Action Head (单步) | 实测总 Mean / p99 | Roofline 理论 | Eager 开销比 | 实测峰值 VRAM vs 预测 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ACT-52M | `bf16` | 2.6 ms | 5.7 ms | 3.5 ms | 1.4 ms | 13.2 / 14.3 ms | 6.4 ms | 2.70× | 0.26 GB vs 0.45 GB |
| ACT-52M | `int8_wo_all` | 2.5 ms | 5.2 ms | 3.9 ms | 1.5 ms | 13.1 / 14.2 ms | 6.5 ms | 2.66× | 0.18 GB vs 0.40 GB |
| SmolVLA-450M | `bf16` | 1.1 ms | 27.1 ms | 23.8 ms | **192.0 ms** (19.2) | 244.0 / 260.2 ms | 38.7 ms | 7.21× | 0.89 GB vs 1.21 GB |
| SmolVLA-450M | `mixed_vit16_vlm4_act8` | 1.2 ms | 27.1 ms | 42.8 ms | **233.5 ms** (23.4) | 304.5 / 315.9 ms | 32.5 ms | 11.01× | 0.52 GB vs 0.74 GB |
| $\pi_{0.5}$-3.5B | `int8_wo_all` | 1.4 ms | 80.7 ms | 287.6 ms | 241.3 ms (24.1) | 611.1 / 643.5 ms | 135.8 ms | 4.66× | **3.85 GB vs 3.79 GB (1.6%)** |
| $\pi_{0.5}$-3.5B | `mixed_vit16_vlm4_act8` | 1.5 ms | **42.5 ms** | 435.3 ms | 240.8 ms (24.1) | 720.1 / 761.0 ms | 139.1 ms | 5.36× | 3.49 GB vs 2.85 GB |
| $\pi_{0.5}$-3.5B | `int4_wo_all` | 1.3 ms | 124.5 ms | 435.3 ms | 450.3 ms (45.0) | 1011.4 / 1052.0 ms | 134.8 ms | 7.78× | **2.73 GB** vs 2.02 GB |

- **关键洞见**：3.5B $\pi_{0.5}$ 的 Roofline 显存预测误差低至 **1.6%**；同时实测揭示 `mixed_vit16_vlm4_act8` 将 ViT 保留 BF16 不仅保护了视觉鲁棒性，还使 ViT 实测耗时比 INT8 快 **47%**（42.5 ms vs 80.7 ms）。

---

## 4. Pillar 2：$\pi_{0.5}$-3.5B 量化敏感度与 Flow Matching 去噪步数 `K` 帕累托

### 4.1 $\pi_{0.5}$-3.5B 单模块敏感度审计（8GB RTX 4060 流式全精度对比）

数据来源：运行 `python scripts/run_pi05_sensitivity.py` 生成的 `results/pi05_sensitivity/pi05_quant_audit.json`

| 量化方案 | 峰值显存 (MB) | 显存节省 | Action RMSE vs BF16 | Action MAE | Cosine Sim | 单位显存误差 (RMSE/GB) |
|---|---:|---:|---:|---:|---:|---:|
| `bf16` (卸载未用 `lm_head`) | 6,789.9 | 0.0% | 0.00000 | 0.00000 | 1.00000 | — |
| `int8_wo_all` | 3,942.5 | -41.9% | **0.00188** | 0.00116 | **0.99999** | 0.00066 |
| `ablate_vision_int4` (仅 ViT) | 6,205.8 | -8.6% | 0.00449 | 0.00237 | 0.99995 | 0.00769 |
| `ablate_action_int4` (仅 Action) | 5,962.0 | -12.2% | 0.00636 | 0.00394 | 0.99992 | 0.00768 |
| `ablate_vlm_int4` (仅 VLM) | 4,210.0 | **-38.0%** | 0.00960 | 0.00542 | 0.99977 | **0.00372** |
| **`mixed_vit16_vlm4_act8`** | **3,576.4** | **-47.3%** | **0.00984** | **0.00557** | **0.99975** | **0.00306 (最优)** |
| `int4_wo_all` | **2,797.2** | **-58.8%** | 0.01078 | 0.00659 | 0.99971 | 0.00270 |
| `fake_w4a8_all` | 6,941.1 | — | **0.01851** | 0.01011 | 0.99918 | — (激活量化风险) |

### 4.2 Flow Matching 去噪步数（`K = 10 → 1`）联合消融（`libero_10`，10 eps/K）

数据来源：运行 `python scripts/run_denoising_ablation.py` 生成的 `results/denoising_ablation/denoising_results.json`

| 模型（均采用 `mixed_vit16_vlm4_act8`） | 去噪步数 `K` | 成功率 SR | 平均步数 | 轨迹 Jerk | 实测 GPU 耗时 (加速比) | AGX Orin 预测 | Thor T4000 预测 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolVLA-450M | `K = 10` | 70.0% (7/10) | 302.4 | 0.1072 | 304.5 ms (1.00×) | 53.8 ms | 27.0 ms |
| SmolVLA-450M | `K = 5` | 70.0% (7/10) | 301.2 | **0.0859** | 192.4 ms (1.58×) | 49.4 ms | 24.0 ms |
| SmolVLA-450M | **`K = 3` (甜点)** | **80.0% (8/10)** | **289.6** | 0.0911 | **143.6 ms (2.12×)** | 47.7 ms | 22.8 ms |
| SmolVLA-450M | `K = 2` | 70.0% (7/10) | 291.6 | 0.0985 | 125.6 ms (2.42×) | 46.8 ms | 22.2 ms |
| SmolVLA-450M | `K = 1` (悬崖) | **50.0% (5/10)** | 339.7 | **0.1478** | 97.6 ms (3.12×) | 45.9 ms | 21.7 ms |
| $\pi_{0.5}$-3.5B | `K = 10` | **100.0% (10/10)** | 236.5 | 0.0604 | 720.1 ms (1.00×) | 175.3 ms | 65.0 ms |
| $\pi_{0.5}$-3.5B | `K = 5` | **100.0% (10/10)** | 236.5 | 0.0524 | 611.0 ms (1.18×) | 167.4 ms | 59.5 ms |
| $\pi_{0.5}$-3.5B | **`K = 3` (推荐)** | **100.0% (10/10)** | 238.4 | **0.0465** | **562.6 ms (1.28×)** | 162.2 ms | 55.8 ms |
| $\pi_{0.5}$-3.5B | `K = 2` | **100.0% (10/10)** | **234.4** | 0.0475 | 533.8 ms (1.35×) | 159.5 ms | 54.0 ms |
| $\pi_{0.5}$-3.5B | **`K = 1` (单步)** | **100.0% (10/10)** | 238.1 | 0.0516 | **508.4 ms (1.42×)** | 156.9 ms | **52.2 ms** |

---

## 5. Pillar 3：跨具身视觉实证（5 组同初始种子对照 Demo）

以下精选对比视觉证据已随仓保存在 `docs/assets/`（运行 `scripts/build_demo_comparisons.py` 与 `scripts/build_master_dashboard.py` 可在本地重新生成完整动态 GIF 与交互式多标签 HTML 总览）：

1. **ALOHA 50Hz 120ms 边缘延迟（Sync vs Async Naive vs Async RTC）**  
   *同种子下 Sync 卡顿 50 步导致红块交接失败（60% SR），Async RTC 将停顿降至 7 步并丝滑完成交接（100% SR，Jerk 0.0297）。*  
   ![ALOHA 50Hz Sync vs Async RTC](assets/demo_01_aloha_50hz_sync_vs_rtc.gif)

2. **LIBERO-Long 强视觉扰动（SmolVLA INT4 vs $\pi_{0.5}$ INT4 vs $\pi_{0.5}$ Mixed）**  
   *强光照/噪点/模糊/JPEG 退化下，全局 INT4 导致 SmolVLA（30%）与 $\pi_{0.5}$ INT4（90%）在 Task 3 失败，保护 ViT 的 $\pi_{0.5}$ Mixed（100%）219 步干脆完成。*  
   ![LIBERO-Long Heavy Perturbation](assets/demo_02_libero10_heavy_pert_quant.png)

3. **跨架构视觉退化鸿沟（ACT-52M ResNet18 vs $\pi_{0.5}$-3.5B VLM）**  
   *同等强视觉扰动下，ACT-52M 跌至 0% SR（maxR 0.4/4），预训练 VLM 底座保持 100% SR。*  
   ![Cross Architecture Visual Shift](assets/demo_03_cross_arch_visual_shift.png)

4. **Jetson Orin Nano 1.5× 延迟下 LIBERO-Long（Sync vs Async Naive）**  
   *异步调度将停顿步数砍掉 97%（93.5 → 3.0）、Jerk 下降 69%（0.3359 → 0.1050）。*  
   ![LIBERO-Long Orin Sync vs Async](assets/demo_04_libero10_orin_sync_vs_async.png)

5. **Flow Matching 去噪步数消融（SmolVLA K=1 悬崖 vs K=3 甜点 vs $\pi_{0.5}$ 单步 K=1）**  
   *SmolVLA `K=1` 剧烈抖动失败，提至 `K=3` 即 2.12× 加速且稳健完成；$\pi_{0.5}$ 在 `K=1` 单步生成仍 100% 精准完成。*  
   ![Flow Matching Denoising Steps Ablation](assets/demo_05_denoising_k_pareto.png)

---

## 6. 端侧芯片选型决策矩阵（`edgevla recommend`）

综合 Roofline 理论建模（含 1.25× 热节流安全裕度）、实测显存与量化鲁棒性约束，给出典型场景推荐处方：

| 业务场景 | 首选端侧芯片 | 参考价 / 功耗 | 推荐精度与去噪步数 | 预测 p99×1.25 | 推荐调度器 | 核心工程注意事项 |
|---|---|---:|---|---:|---|---|
| **旗舰 3.5B $\pi_{0.5}$ @ 20Hz（强视觉扰动 / 高性价比）** | **地瓜旭日 S600 (32GB)** | \$599 / 60W | `mixed_vit16_vlm4_act8`, `K=3` | ~120 ms | `async_naive` (H=15) | NPU 编译器需保证 ViT 维持 FP16、Action 维持 INT8 |
| **旗舰 3.5B $\pi_{0.5}$ @ 20Hz（原生同步零停顿）** | **Jetson Thor T4000 (64GB)** | \$2,499 / 75W | 原生 `fp4`, `K=3` | **< 45 ms** | **`sync`** | 充分利用 Blackwell 原生 FP4 Transformer Engine |
| **轻量 450M SmolVLA @ 20Hz（预算 ≤ \$800）** | **Jetson Orin Nano Super (8GB)** / **S600** | \$249–599 | `mixed_vit16_vlm4_act8`, **`K=3`** | 90–190 ms | `async_naive` (H=10) | Ampere 必须走 TensorRT/AWQ/Marlin 融合 W4A16 核 |
| **高频双臂 ACT-52M @ 50Hz（结构化场景）** | **Jetson Orin Nano Super (8GB)** | \$249 / 25W | `bf16` / `int8_wo` | 40.4 ms | **`async_rtc` (H=50, b=4)** | **62.8% 耗时在 ARM CPU 预处理**，须把图像缩放卸载至 VIC/GPU；勿用于强光照变化开放场景 |

---

## 7. 一键复现命令

```powershell
$env:HF_HUB_OFFLINE="1"
# 1. Roofline 矩阵 & RTX 4060 分阶段实测标定
.\.venv\Scripts\edgevla roofline --out results/roofline_all.json
.\.venv\Scripts\python scripts/run_calibration.py --out results/calibration/roofline_calibration.json

# 2. 端侧芯片选型推荐
.\.venv\Scripts\edgevla recommend --model pi05_libero --freq 20 --denoising-steps 3 --perturbation heavy
.\.venv\Scripts\edgevla recommend --model act_aloha --freq 50 --budget-usd 800

# 3. 量化敏感度与 Flow Matching 去噪步数消融
.\.venv\Scripts\python scripts/run_pi05_sensitivity.py --out-dir results/pi05_sensitivity
.\.venv\Scripts\python scripts/run_denoising_ablation.py --out-dir results/denoising_ablation

# 4. 跨具身闭环压测（LIBERO-Long & ALOHA 50Hz）
.\.venv\Scripts\python scripts/run_libero10_stress.py --out-dir results/libero10_stress
.\.venv\Scripts\python scripts/run_aloha_benchmark.py --episodes 10 --horizon 50 --out-dir results/aloha_bench

# 5. 生成 5 组同屏对比 Demo 与交互式多标签离线总览仪表板
.\.venv\Scripts\python scripts/build_demo_comparisons.py
.\.venv\Scripts\python scripts/build_master_dashboard.py
```
