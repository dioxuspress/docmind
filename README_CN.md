# `docmind` — 纯 Rust 双引擎模型微调生产桥与校准 `Jev` 审计网关

[![CI](https://github.com/dioxuspress/docmind/actions/workflows/ci.yml/badge.svg)](https://github.com/dioxuspress/docmind/actions/workflows/ci.yml)
[![Rust 2024](https://img.shields.io/badge/Rust-Edition%202024-orange.svg)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](./LICENSE)

[English](./README.md) | [简体中文](./README_CN.md)

**`docmind`（`v1.0.0`）** 是 [Rust in Everything](https://rustineverything.app) 实战专栏 [《模型微调全栈实战》（10 章 42 讲）](https://rustineverything.app/course/model-finetuning) 演进收口的 **4-Crate 物理边界隔离、全仓零 `unwrap()` / 零 `expect()`**、100% 离线可验证纯 Rust 微调数学核、双引擎推理桥与异步审计网关。

它正式完成了 [`github.com/dioxuspress`](https://github.com/dioxuspress) **全站 12/12 专栏纯 Rust 旗舰开源大满贯（共 66 Crates）**，将工业界最优分工落到实处：**云端 Python 训权重，生产 Rust 零 `pickle` 跑微秒级推理与零漏放护栏**。

---

## 系统架构全景

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./docs/images/arch.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./docs/images/arch.light.svg">
  <img alt="docmind v1.0.0 4-Crate 物理边界纯 Rust 双引擎微调生产桥与 Tokio 校准 Jev 审计网关架构图" src="./docs/images/arch.light.svg" width="100%">
</picture>

*由 [`SpecDraw v1.0`](https://github.com/specdraw/specdraw) 基于 [`docs/images/arch.specdraw.yaml`](./docs/images/arch.specdraw.yaml) 声明式生成（`0 err / 0 warn / 0 crossings`）。*

### 4-Crate 物理依赖边界（CI 通过 `cargo tree` 硬门禁强制守卫）

| Crate | 核心职责与覆盖章节 | 零污染物理隔离保证 |
| :--- | :--- | :--- |
| **`docmind-core`** (`lib`) | 云端 NVIDIA L4 黄金夹具 SHA-256 防篡改锁定（`dcbfbcf2...`）、字节级确定性 7 张量零 `pickle` `.safetensors` 封装与 `checked_add` 头部审计器，及第 01–09 章纯 Rust 微调数学与校验核（显存账本、NF4 双量化 + DoRA 步零恒等 + 4-bit 原地合并漂移门禁、InfoNCE + RRF 废止条款过滤、CTC 对数域前向 DP、Assistant-Only `-100` 掩码 + MinHash 近重复去重、Qwen2.5-VL 动态视觉 Token 与 96 处 ViT MLP LoRA 碰撞检测、DPO/SimPO/GRPO + 非负 Schulman `k3` KL、保序温度缩放 `T*`） | **零 `candle`、零 `burn`、零 `tokio`** |
| **`docmind-candle`** (`lib`) | Hugging Face `Candle 0.11.0` 原生推理引擎：`RMSNorm`、单例底座多租户动态未合并/预合并 **Multi-LoRA** 热切换、`L2` 归一化领域 Embedding 与温度校准 5 档 `Jev` 判定头 | **隔离 `candle-core`/`candle-nn`；零 `burn`、零 `tokio`** |
| **`docmind-burn`** (`lib`) | `Burn 0.22.1`（`Flex` 纯 Rust SIMD 后端）原生推理引擎，显式贯彻 PyTorch `[out, in] -> [in, out]` `.transpose()` 契约，并内置反向必红探针捕获方阵漏转置（`0.4293` 静默漂移）与漏乘 `lora_alpha / r`（`0.9508` 漂移） | **隔离 `burn`；零 `candle`、零 `tokio`** |
| **`docmind`** (`bin`) | `Tokio 1.49` 有界 `mpsc` 背压 + `Semaphore` 并发隔离 + 三态 `Jev` 零漏放审计网关（`0` 幻觉漏放）与零额外 CLI 依赖 **7 子命令** 生产单二进制（stripped 仅 **`3.01 MiB`**） | **隔离 `tokio` 与 CLI 组合根** |

---

## 跨语言黄金对账与 Release 实测账本

以下数据全部来自离线实测账本 [`benchmarks/offline_metrics.json`](./benchmarks/offline_metrics.json)（零 Python 运行时、零 API Key），对照云端 **NVIDIA L4 PyTorch `2.14.1+cu130` `FP32`** 黄金夹具（[`fixtures/bridge_fixture.json`](./fixtures/bridge_fixture.json)，SHA-256 `dcbfbcf29d582a5e...`）：

| 验证 / 性能指标 | NVIDIA L4 PyTorch `2.14.1` | Rust `Candle 0.11.0` | Rust `Burn 0.22.1 Flex` | 门禁结论 |
| :--- | :---: | :---: | :---: | :--- |
| **领域 `Embedding` 最大绝对误差** | `0.0`（黄金基准） | **`1.192e-7`** | **`1.192e-7`** | 逼近 IEEE-754 `f32` 机器精度 |
| **原始 `Logits` 最大绝对误差** | `0.0`（黄金基准） | **`4.768e-6`** | **`3.815e-6`** | 严守 `< 1.0e-5` 红线 |
| **温度校准概率 `P(T* = 4.0)` 最大绝对误差** | `0.0`（黄金基准） | **`1.192e-7`** | **`1.192e-7`** | 概率分布完全重合 |
| **5 档 `Jev` 连续期望得分 `E[S]` 最大误差** | `0.0`（黄金基准） | **`4.768e-7`** | **`2.384e-7`** | 前 4 条样本 4 位小数 100% 恒等 |
| **预合并 LoRA vs 动态旁路最大偏差** | `1.910e-6` | **`9.537e-7`** | **`1.907e-6`** | 验证零开销静态合并等价 |
| **Release `Batch=8` 合并 LoRA 延迟** | — | **`20.60 µs`**（`2.58 µs/条`） | **`14.22 µs`**（`1.78 µs/条`） | **Burn Flex 快 `1.45×`**（单核 >56 万条/秒） |
| **Release `Batch=8` 动态 LoRA 延迟** | — | `23.45 µs` | `18.85 µs` | 支持多租户动态挂载 |
| **确定性 7 张量 `.safetensors` 封装** | `74,080 B` | **`74,048 B`**（`a3ea7423...`） | **`74,048 B`** | `69.08 µs` 封装、零 `pickle` 风险 |
| **Stripped 双引擎单二进制与全套耗时** | — | — | — | **`3.01 MiB`**（`3,157,392 B`），全套 **`0.119 s`** |

### 反向必红门禁实测（证明每一项工程暗坑都能真实报错）

| 真实工程暗坑 | 朴素/错误实现结果 | `docmind` 门禁守护结果 |
| :--- | :--- | :--- |
| **黄金夹具 1 字节篡改** | 静默加载损坏权重 | 触发 `FixtureTampered` SHA-256 立即拒载 |
| **Burn 方阵权重漏 `.transpose()`** | 无 panic 编译运行，静默漂移 **`0.4293`** | `BurnDocMindEngine` 反向必红探针精准捕获 |
| **遗漏 `lora_alpha / r` 缩放系数** | 无 panic 编译运行，Logits 漂移 **`0.9508`** | `BurnDocMindEngine` 反向必红探针精准捕获 |
| **4-bit NF4 原地反量化粗暴合并** | 权重最大漂移 **`0.1189`**（L4 实测 KL 崩塌 `221×`） | 干净 FP32/BF16 合并 `0.0` 误差；`DoRA` step-0 误差 `5.96e-8` |
| **高字面重合“历史已废止”条款诱饵** | 未过滤 RRF 错将 `C104-2023-REVOKED` 排第 1 | 过滤后三级 RRF 精准将 `C209-2026-ACTIVE` 置顶 |
| **SFT 未对 Prompt 置 `-100` 掩码** | 泄漏 `3` 个 Prompt Token 污染梯度 | `audit_assistant_loss_mask` 立即标红阻断 |
| **`Qwen2.5-VL` 盲配 `gate/up/down` LoRA** | 误命中 **`96`** 个 ViT MLP 层（`1120×1344` = `1,920` 视觉 Token） | 训练前预算审计器显式告警 |
| **交叉熵微调裁判过度自信（`T = 1.0`）** | `NLL 2.1483`、`ECE 0.2919` | `T* = 9.2721`（`30.92 µs`）：`NLL -71.35%`、`ECE -47.28%`，**`ROC-AUC = 0.72` 严格保序** |
| **对抗幻觉样本与突发过载** | 队列 OOM 与幻觉直出 | Tokio 网关（`231.58 µs`）：**`4/4` 陷阱拦截、`0` 幻觉漏放**、突发 `BackpressureDropped` |

---

## 快速上手（100% 离线，无需 Python）

```bash
# 运行全仓 11 项单元测试、L4 黄金对账与反向必红门禁
cargo test --workspace

# 体验全部 7 个生产子命令
cargo run -p docmind -- verify-golden
cargo run -p docmind -- safetensors-inspect
cargo run -p docmind -- memory-budget
cargo run -p docmind -- retrieval-ctc
cargo run -p docmind -- rl-calibration
cargo run -p docmind -- gateway-audit
cargo run -p docmind -- bench --verify-only

# 一键复现 Release 基准账本
python3 scripts/run_offline_benchmarks.py --profile release --write benchmarks/offline_metrics.json
```

---

## 配套专栏与底层源码导读

- **配套免费实战专栏（10 章 42 讲）**：[《模型微调全栈实战》](https://rustineverything.app/course/model-finetuning)
- **站内精选工程案例**：[`/case/docmind`](https://rustineverything.app/case/docmind)
- **深度源码文档卷**：[Candle](https://rustineverything.app/docs/candle) · [Burn](https://rustineverything.app/docs/burn) · [从 PyTorch 迁移到 Candle](https://rustineverything.app/docs/pytorch-to-candle) · [从 PyTorch 迁移到 Burn](https://rustineverything.app/docs/pytorch-to-burn) · [大模型推理引擎](https://rustineverything.app/docs/inference) · [Tokio](https://rustineverything.app/docs/tokio)

## 开源协议

基于 [Apache-2.0](./LICENSE) 协议开源。
