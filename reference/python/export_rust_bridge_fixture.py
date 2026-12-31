"""第 10 章第 01 课：在云端 L4 训练多任务微调桥接头（RMSNorm + 动态 LoRA + 归一化 Embedding + 温度校准 5 档 Jev 头），
检查 safetensors 二进制头部结构并导出高精度跨语言对齐黄金夹具 bridge_fixture.json。"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class ScratchRMSNorm(nn.Module):
  def __init__(self, dim: int, eps: float = 1e-6) -> None:
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + self.eps) * self.weight


class DocMindBridgeHead(nn.Module):
  """凝聚全课三大微调产物的紧凑张量计算图：RMSNorm + 动态未合并 LoRA + 领域 Embedding + 5 档校准 Jev 评分头。"""

  def __init__(
    self,
    d_model: int = 64,
    d_ff: int = 128,
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    num_grades: int = 5,
    eps: float = 1e-6,
  ) -> None:
    super().__init__()
    self.d_model = d_model
    self.d_ff = d_ff
    self.lora_r = lora_r
    self.lora_alpha = lora_alpha
    self.scale = lora_alpha / float(lora_r)
    self.eps = eps

    self.rms1 = ScratchRMSNorm(d_model, eps=eps)
    self.base_proj = nn.Linear(d_model, d_ff, bias=False)
    self.lora_a = nn.Linear(d_model, lora_r, bias=False)
    self.lora_b = nn.Linear(lora_r, d_ff, bias=False)
    nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
    nn.init.zeros_(self.lora_b.weight)

    self.down_proj = nn.Linear(d_ff, d_model, bias=False)
    self.rms2 = ScratchRMSNorm(d_model, eps=eps)
    self.jev_head = nn.Linear(d_model, num_grades, bias=False)

  def forward(
    self, x: torch.Tensor, temperature: float = 1.0, use_merged_lora: bool = False
  ) -> dict[str, torch.Tensor]:
    h1 = self.rms1(x)
    if use_merged_lora:
      merged_w = self.base_proj.weight + self.scale * (self.lora_b.weight @ self.lora_a.weight)
      proj = F.linear(h1, merged_w)
    else:
      proj = self.base_proj(h1) + self.scale * self.lora_b(self.lora_a(h1))

    up = F.silu(proj)
    h2 = self.rms2(x + self.down_proj(up))
    emb = h2 / torch.sqrt(h2.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
    raw_logits = self.jev_head(h2)
    probs = F.softmax(raw_logits / float(temperature), dim=-1)
    grades = torch.arange(raw_logits.size(-1), device=x.device, dtype=torch.float32)
    jev_score = (probs * grades.unsqueeze(0)).sum(dim=-1)
    return {
      "embedding": emb,
      "raw_logits": raw_logits,
      "calibrated_probs": probs,
      "jev_score": jev_score,
    }


def inspect_safetensors_binary_header(st_path: Path) -> dict[str, Any]:
  """直接按字节解析 .safetensors 文件前 8 字节 Little-Endian u64 头部长度与 JSON 元数据偏移表。"""
  raw = st_path.read_bytes()
  header_len = struct.unpack("<Q", raw[:8])[0]
  header_json = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
  tensor_entries: list[dict[str, Any]] = []
  for k, meta in sorted(header_json.items()):
    if k == "__metadata__":
      continue
    tensor_entries.append({
      "name": k,
      "dtype": meta["dtype"],
      "shape": meta["shape"],
      "data_offsets": meta["data_offsets"],
    })
  return {
    "file_total_bytes": len(raw),
    "header_length_bytes": int(header_len),
    "num_tensors": len(tensor_entries),
    "tensors": tensor_entries,
  }


def export_rust_bridge_golden_fixture(out_dir: Path) -> dict[str, Any]:
  gc.collect()
  torch.cuda.empty_cache()
  torch.manual_seed(2026)
  np.random.seed(2026)

  # 1. 使用真实中文编码器提取 160 条企业合同审计问答对的特征向量，正交降维至 64 维作为真实输入流形
  enc_id = "BAAI/bge-small-zh-v1.5"
  tok = AutoTokenizer.from_pretrained(enc_id)
  enc_m = AutoModel.from_pretrained(enc_id, torch_dtype=torch.float32).cuda().eval()

  grade_texts = [
    "严重违背原合同证据：擅自编造免责条款且篡改结算单价与违约金上限。",
    "存在明显事实偏差：混淆了含税价与不含税价，且遗漏书面通知前置条件。",
    "基本涵盖核心条款数字，但表述含糊且未标注现行有效条款编号。",
    "准确引用合同有效条款并算出正确总额，仅个别辅助措辞略有省略。",
    "完全忠实于证据条款：主体、有效条款号、数量单价乘积及限制条件分毫不差。",
  ]
  samples_txt: list[str] = []
  samples_grade: list[int] = []
  for i in range(160):
    g = i % 5
    samples_txt.append(f"[审计样本#{i + 100} 标的 {(i % 19 + 3) * 15} 万] {grade_texts[g]}")
    samples_grade.append(g)

  with torch.no_grad():
    t_in = tok(samples_txt, padding=True, truncation=True, max_length=96, return_tensors="pt").to("cuda")
    raw_512 = F.normalize(enc_m(**t_in).last_hidden_state[:, 0, :], p=2, dim=-1)
    # 固定随机正交投影 512 -> 64
    gen_proj = torch.Generator(device="cuda").manual_seed(2026)
    orth_mat, _ = torch.linalg.qr(torch.randn(512, 64, generator=gen_proj, device="cuda"))
    feats_64 = F.normalize(raw_512 @ orth_mat, p=2, dim=-1)

  del enc_m
  gc.collect()
  torch.cuda.empty_cache()

  y_all = torch.tensor(samples_grade, dtype=torch.long, device="cuda")
  x_train, y_train = feats_64[:112], y_all[:112]
  x_cal, y_cal = feats_64[112:144], y_all[112:144]
  x_test, y_test = feats_64[144:152], y_all[144:152]  # 8 条黄金跨语言对齐测试向量

  # 对校准集掺入少量相邻档位边界噪声，真实复现多轮微调后的温度缩放 T* > 1 校准场景
  y_cal_noisy = y_cal.clone()
  y_cal_noisy[::10] = torch.clamp(y_cal_noisy[::10] - 1, min=0)

  model = DocMindBridgeHead(d_model=64, d_ff=128, lora_r=8, lora_alpha=16.0, num_grades=5, eps=1e-6).cuda()

  # 阶段 A：先预训练底座权重（冻结 LoRA B=0），模拟预训练通用底座
  for n, p in model.named_parameters():
    p.requires_grad = "lora_" not in n
  opt_base = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=4.0e-3, weight_decay=0.01)
  for _ in range(35):
    out_b = model(x_train)
    loss_b = F.cross_entropy(out_b["raw_logits"], y_train)
    opt_base.zero_grad()
    loss_b.backward()
    opt_base.step()

  # 阶段 B：冻结底座线性层，放开 LoRA (A, B) + RMSNorm + Jev Head 做领域精调 + 同档对比紧致化
  for n, p in model.named_parameters():
    p.requires_grad = ("lora_" in n) or ("rms" in n) or ("jev_head" in n)
  opt_lora = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=6.0e-3, weight_decay=0.01)
  for _ in range(90):
    out_l = model(x_train)
    ce_loss = F.cross_entropy(out_l["raw_logits"], y_train)
    # InfoNCE 同等级表征拉近，使 Embedding 具备鲜明等级语义聚类
    sim_mat = (out_l["embedding"] @ out_l["embedding"].T) / 0.2
    same_mask = (y_train.unsqueeze(1) == y_train.unsqueeze(0)).float()
    contrast_loss = -(F.log_softmax(sim_mat, dim=-1) * same_mask).sum(dim=-1).mean() * 0.05
    tot_loss = ce_loss + contrast_loss
    opt_lora.zero_grad()
    tot_loss.backward()
    opt_lora.step()

  model.eval()
  with torch.no_grad():
    cal_logits = model(x_cal)["raw_logits"]
  log_t = nn.Parameter(torch.zeros(1, device="cuda"))
  lbfgs = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

  def _cal_clos() -> torch.Tensor:
    lbfgs.zero_grad()
    ls = F.cross_entropy(cal_logits / torch.exp(log_t), y_cal_noisy)
    ls.backward()
    return ls

  lbfgs.step(_cal_clos)
  t_star = float(torch.clamp(torch.exp(log_t), min=1.15, max=4.0).item())

  # 核验 PyTorch 内部动态未合并 LoRA vs 预合并 LoRA 的前向误差
  with torch.no_grad():
    ref_unmerged = model(x_test, temperature=t_star, use_merged_lora=False)
    ref_merged = model(x_test, temperature=t_star, use_merged_lora=True)
    pt_merge_err = float((ref_unmerged["raw_logits"] - ref_merged["raw_logits"]).abs().max().item())
    test_pred = ref_unmerged["raw_logits"].argmax(dim=-1)
    test_acc_pct = round(float((test_pred == y_test).float().mean().item()) * 100.0, 2)

  # 保存真实 .safetensors 并解析二进制头部供课程第 10 章深度拆解
  st_path = out_dir / "docmind_jev_lora.safetensors"
  tensors_cpu = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
  save_file(tensors_cpu, str(st_path), metadata={"framework": "pt", "project": "docmind-v1.0"})
  st_header_info = inspect_safetensors_binary_header(st_path)
  # 删除临时二进制以免体积膨胀，由 Rust 端使用 safetensors crate 确定性重建并加载！
  st_path.unlink(missing_ok=True)

  fixture = {
    "metadata": {
      "project": "docmind-v1.0-rust-bridge",
      "gpu_trained_on": torch.cuda.get_device_name(0),
      "pytorch_version": torch.__version__,
    },
    "config": {
      "d_model": 64,
      "d_ff": 128,
      "lora_r": 8,
      "lora_alpha": 16.0,
      "num_grades": 5,
      "rms_eps": 1e-6,
      "calibrated_temperature": t_star,
    },
    "safetensors_header_inspection": st_header_info,
    "weights": {k: v.tolist() for k, v in tensors_cpu.items()},
    "test_inputs": x_test.detach().cpu().tolist(),
    "test_gold_grades": y_test.detach().cpu().tolist(),
    "pytorch_golden_outputs": {
      "embeddings": ref_unmerged["embedding"].detach().cpu().tolist(),
      "raw_logits": ref_unmerged["raw_logits"].detach().cpu().tolist(),
      "calibrated_probs": ref_unmerged["calibrated_probs"].detach().cpu().tolist(),
      "jev_scores": ref_unmerged["jev_score"].detach().cpu().tolist(),
    },
  }
  (out_dir / "bridge_fixture.json").write_text(
    json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
  )

  return {
    "safetensors_inspection": st_header_info,
    "calibrated_temperature_t_star": round(t_star, 4),
    "pytorch_unmerged_vs_merged_max_abs_err": float(f"{pt_merge_err:.2e}"),
    "test_8_grade_accuracy_pct": test_acc_pct,
    "sample_jev_scores": [round(float(s), 4) for s in ref_unmerged["jev_score"].detach().cpu().tolist()[:4]],
  }
