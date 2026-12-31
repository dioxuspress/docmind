# `docmind` — Pure-Rust Dual-Engine Fine-Tuning Bridge & Calibrated `Jev` Gateway

[![CI](https://github.com/dioxuspress/docmind/actions/workflows/ci.yml/badge.svg)](https://github.com/dioxuspress/docmind/actions/workflows/ci.yml)
[![Rust 2024](https://img.shields.io/badge/Rust-Edition%202024-orange.svg)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](./LICENSE)

[English](./README.md) | [简体中文](./README_CN.md)

**`docmind` (`v1.0.0`)** is a **4-crate physical-boundary, zero-`unwrap()` / zero-`expect()`**, 100% offline-verifiable pure-Rust inference bridge and fine-tuning verification engine distilled from the 10-chapter / 42-lesson course [**Full-Stack Model Fine-Tuning in Practice**](https://rustineverything.app/course/model-finetuning) (*Rust in Everything*).

It completes the **12/12 Full-Curriculum Pure-Rust Flagship Series (66 crates)** under [`github.com/dioxuspress`](https://github.com/dioxuspress) and embodies the industrial split: **train in PyTorch on cloud GPUs, ship in pure Rust with zero Python, zero `pickle`, and sub-20 µs latency**.

---

## Architecture Overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./docs/images/arch.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./docs/images/arch.light.svg">
  <img alt="docmind v1.0.0 4-crate physical-boundary pure-Rust dual-engine fine-tuning bridge and Tokio calibrated Jev gateway architecture" src="./docs/images/arch.light.svg" width="100%">
</picture>

*Generated declaratively with [`SpecDraw v1.0`](https://github.com/specdraw/specdraw) from [`docs/images/arch.specdraw.yaml`](./docs/images/arch.specdraw.yaml) (`0 err / 0 warn / 0 crossings`).*

### 4-Crate Physical Dependency Boundaries (Enforced via `cargo tree` in CI)

| Crate | Role & Capabilities | Physical Isolation Guarantee |
| :--- | :--- | :--- |
| **`docmind-core`** (`lib`) | SHA-256 tamper-locked NVIDIA L4 golden fixture loader (`dcbfbcf2...`), byte-deterministic zero-pickle 7-tensor `.safetensors` packer & `checked_add` header auditor, plus Ch01–Ch09 fine-tuning math & verification kernels (VRAM budgeter, NF4 double-quant & DoRA step-0 / naive 4-bit merge guard, InfoNCE + RRF revoked-clause filter, CTC log-space forward DP, Assistant-Only `-100` mask + MinHash dedup, Qwen2.5-VL visual token & ViT MLP LoRA collision audit, DPO/SimPO/GRPO + Schulman `k3` KL, rank-invariant Temperature Scaling `T*`) | **Zero `candle`, zero `burn`, zero `tokio`** |
| **`docmind-candle`** (`lib`) | Hugging Face `Candle 0.11.0` inference engine: `RMSNorm`, pre-merged vs dynamic unmerged **Multi-LoRA** hot-swap sharing a singleton base backbone, `L2` domain embeddings, and temperature-calibrated 5-grade `Jev` head | **Isolates `candle-core`/`candle-nn`; zero `burn`, zero `tokio`** |
| **`docmind-burn`** (`lib`) | `Burn 0.22.1` (`Flex` pure-Rust SIMD) engine with explicit PyTorch `[out, in] -> [in, out]` `.transpose()` contract and reverse red-gate probes catching untransposed square weights (`0.4293` drift) and missing `lora_alpha / r` scaling (`0.9508` drift) | **Isolates `burn`; zero `candle`, zero `tokio`** |
| **`docmind`** (`bin`) | `Tokio 1.49` bounded `mpsc` burst-backpressure + `Semaphore` concurrency-isolated calibrated `Jev` audit gateway (`0%` uncaught hallucination leakage) and zero-extra-dep **7-subcommand** production CLI (`3.01 MiB` stripped binary) | **Isolates `tokio` & CLI assembly** |

---

## Verified Cross-Language Parity & Release Benchmarks

All numbers below are measured directly from [`benchmarks/offline_metrics.json`](./benchmarks/offline_metrics.json) (100% offline, zero API keys, zero Python at runtime) against the cloud **NVIDIA L4 PyTorch `2.14.1+cu130` `FP32`** golden fixture ([`fixtures/bridge_fixture.json`](./fixtures/bridge_fixture.json), SHA-256 `dcbfbcf29d582a5e...`):

| Verification / Benchmark Metric | NVIDIA L4 PyTorch `2.14.1` | Rust `Candle 0.11.0` | Rust `Burn 0.22.1 Flex` | Gate / Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Domain `Embedding` Max Abs Err** | `0.0` (Golden) | **`1.192e-7`** | **`1.192e-7`** | Near IEEE-754 `f32` epsilon |
| **Raw `Logits` Max Abs Err** | `0.0` (Golden) | **`4.768e-6`** | **`3.815e-6`** | Strict `< 1.0e-5` gate |
| **Calibrated `Probs (T* = 4.0)` Max Abs Err** | `0.0` (Golden) | **`1.192e-7`** | **`1.192e-7`** | Exact distribution match |
| **5-Grade `Jev` Score `E[S]` Max Abs Err** | `0.0` (Golden) | **`4.768e-7`** | **`2.384e-7`** | 4-decimal sample identity |
| **Merged vs Dynamic LoRA Logits Diff** | `1.910e-6` | **`9.537e-7`** | **`1.907e-6`** | Zero-overhead merge verified |
| **Release `Batch=8` Merged Latency** | — | **`20.60 µs`** (`2.58 µs/req`) | **`14.22 µs`** (`1.78 µs/req`) | **Burn Flex `1.45×` faster** (~560k req/s) |
| **Release `Batch=8` Unmerged LoRA Latency** | — | `23.45 µs` | `18.85 µs` | Multi-tenant dynamic routing |
| **Deterministic `.safetensors` (7 F32 Tensors)** | `74,080 B` | **`74,048 B`** (`a3ea7423...`) | **`74,048 B`** | `69.08 µs` pack, zero `pickle` |
| **Stripped Dual-Engine Release Binary** | — | — | — | **`3.01 MiB`** (`3,157,392 B`), `0.119 s` suite |

### Reverse Red-Gate Audits (Proving Every Trap Actually Fails Red)

| Engineered Trap / Failure Mode | Faulty Baseline | `docmind` Guarded Output |
| :--- | :--- | :--- |
| **1-Byte Golden Fixture Tampering** | Silent weight corruption | Fail-closed `FixtureTampered` SHA-256 rejection |
| **Forgetting `.transpose()` on Burn Square Linear** | Compiles & runs with **`0.4293`** silent drift | Caught by `BurnDocMindEngine` reverse red gate |
| **Omitting `lora_alpha / r` Scaling (`2.0 -> 1.0`)** | Compiles & runs with **`0.9508`** logit drift | Caught by `BurnDocMindEngine` reverse red gate |
| **Naive 4-Bit NF4 In-Place Dequant-Merge** | **`0.1189`** max weight drift (`221×` KL collapse on L4) | Clean FP32/BF16 merge (`0.0` drift); `DoRA` step-0 `5.96e-8` |
| **Revoked Legal Clause Lexical Bait (`C104-2023`)** | Unfiltered RRF ranks `C104-2023-REVOKED` `#1` | Filtered 3-stage RRF promotes `C209-2026-ACTIVE` `#1` |
| **Unmasked Prompt Tokens in SFT Loss** | `3` leaked prompt tokens (`0%` masked) | Strict Assistant-Only `-100` auditor flags failure |
| **Naive PEFT `gate/up/down` on `Qwen2.5-VL`** | **`96`** accidental ViT MLP collisions (`1,920` visual tokens @ `1120×1344`) | Audited before training starts |
| **Overconfident Cross-Entropy Judge (`T = 1.0`)** | `NLL 2.1483`, `ECE 0.2919` | `T* = 9.2721` (`30.92 µs`): `NLL -71.35%`, `ECE -47.28%`, **exact `ROC-AUC = 0.72`** |
| **Adversarial Hallucinations & Burst Overload** | Unbounded OOM & hallucination passthrough | Tokio gateway (`231.58 µs`): **`4/4` traps blocked**, **`0` leaks**, burst `BackpressureDropped` |

---

## Cloud NVIDIA L4 10-Chapter Empirical Ledger (`courses/model-finetuning`)

| Chapter | Milestone | Cloud NVIDIA L4 Measured Breakthrough |
| :---: | :--- | :--- |
| **Ch01** | Foundations & Memory Math | `Qwen3-1.7B` LoRA SFT exact ticket match **`0.0% -> 100.0%`**; `merge_and_unload` cuts latency `1921.8 -> 994.8 ms`; `QLoRA NF4` cuts VRAM `16.7 -> 4.7 GiB` |
| **Ch02** | NLP Encoder & 3-Stage RAG | `ModernBERT` routing `25.96 ms`; `mDeBERTa` NER `100%` F1; fine-tuned `Qwen3-Embedding-0.6B` + `bge-reranker` lifts Recall@1 `0% -> 93.33%` |
| **Ch03** | CV Layout & SAM 2 Seal Seg | `YOLOv11n` `0.995` mAP50 (`14.59 ms`); `RT-DETR-L` `0.9844` mAP50-95; `SAM 2.1` Mask Decoder adapter lifts seal mIoU **`37.23% -> 99.65%`** (`16.09 MiB`) |
| **Ch04** | OCR (DBNet / CTC / Typst) | Scratch CTC `0.0` forward / `1.46e-15` grad parity; distorted invoice CER **`77.38% -> 0.03%`**; `Nougat-Small` Typst compile rate **`0% -> 100%`** |
| **Ch05** | Small LLM CPT / SFT / Tools | MinHash `100%` recall/precision; 18% replay saves CPT forgetting (`162,125 -> 655` PPL); tool-call policy **`81.67% -> 100%`**; Multi-LoRA `3.2×` VRAM save |
| **Ch06** | Small VLM (`Qwen2.5-VL-3B`) | Exact `0`-diff visual token formula; GUI grounding `click@center` **`0% -> 100%`** (`Acc@IoU50 = 95%`); invoice all-field exact **`44% -> 96%`** |
| **Ch07** | RL Alignment (DPO / GRPO) | `DPO`/`SimPO`/`KTO` kill sycophantic filler (`17.5% -> 0%`); `GRPO` RLVR math `Pass@1` **`0% -> 97.5%`**; `VLM-GRPO` `click@center` `63.3% -> 96.7%` |
| **Ch08** | `Jev` Domain Judges & `T*` | Single-token `Jev` **`901.9×`** faster than CoT judge (`3.09 ms` batched); safety guardrail **`100%`** recall @ `0%` FPR; `T* = 8.143` cuts ECE **`-64.52%`** & NLL **`-81.25%`** |
| **Ch09** | RAFT Flywheel & Co-Resident | Unlabeled RAFT flywheel lifts grounded accuracy **`0% -> 100%`**; single-L4 4-stage co-resident stack `9.52 GiB` peak, **`100%` trap recall**, **`0%` uncaught leaks** |
| **Ch10** | Rust Production Bridge | This workspace: zero-`unwrap()` `Candle 0.11` + `Burn 0.22.1 Flex` + `Tokio 1.49` single `3.01 MiB` binary (`< 4.8e-6` parity, `14.22 µs` Burn Flex `Batch=8`) |

---

## Quickstart (100% Offline, Zero Python Needed)

```bash
# Run full workspace unit, parity, and reverse red-gate tests
cargo test --workspace

# Inspect all 7 production CLI subcommands
cargo run -p docmind -- verify-golden
cargo run -p docmind -- safetensors-inspect
cargo run -p docmind -- memory-budget
cargo run -p docmind -- retrieval-ctc
cargo run -p docmind -- rl-calibration
cargo run -p docmind -- gateway-audit
cargo run -p docmind -- bench --verify-only

# Reproduce full Release benchmark ledger
python3 scripts/run_offline_benchmarks.py --profile release --write benchmarks/offline_metrics.json
```

---

## Companion Ecosystem & Source Guides

- **Companion Course (Free, 10 Chapters / 42 Lessons)**: [Full-Stack Model Fine-Tuning in Practice](https://rustineverything.app/course/model-finetuning)
- **Engineering Case Study**: [`/case/docmind`](https://rustineverything.app/case/docmind)
- **Deep Source Guides**: [Candle](https://rustineverything.app/docs/candle) · [Burn](https://rustineverything.app/docs/burn) · [PyTorch to Candle](https://rustineverything.app/docs/pytorch-to-candle) · [PyTorch to Burn](https://rustineverything.app/docs/pytorch-to-burn) · [LLM Inference](https://rustineverything.app/docs/inference) · [Tokio](https://rustineverything.app/docs/tokio)

## License

Licensed under the [Apache License, Version 2.0](./LICENSE).
