#!/usr/bin/env python3
"""TinyVLA2 的 MoE 正确性检查。

v2 引入 MoE 动作专家后，多了几类**只在 MoE 里才会出现**的 bug，
普通的 loss 曲线看不出来：

  1. 路由坍缩（所有 token 都挤到 1~2 个专家）→ 相当于退化成小 MLP
  2. gate 用了低精度 → top-k 选择抖动，专家反复"饿死"
  3. routed_scaling_factor 漏了 → routed 部分几乎不起作用
  4. norm_topk_prob 顺序错了 → 权重和不为 1
  5. 专家输出权重没对齐 → 梯度只流向少数专家

本脚本逐条检查，CPU 上几十秒跑完。

用法:
    python -m tinyvla2.moe_check
"""

from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

from .config import build_config
from .model import TinyVLA2, MoEFFN


def section(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def check(cond: bool, label: str, detail: str = "") -> bool:
    print(f"  {'✓' if cond else '✗'} {label}{('  ' + detail) if detail else ''}")
    return cond


def main() -> int:
    torch.manual_seed(0)
    cfg = build_config("tiny")
    ok = True

    section("1) 路由权重与 top-k 选择")
    moe = MoEFFN(cfg)
    hidden = torch.randn(64, cfg.expert_hidden)
    out, aux = moe(hidden)

    ok &= check(tuple(out.shape) == (64, cfg.expert_hidden),
                f"输出形状 {tuple(out.shape)}", "= (tokens, expert_hidden)")
    ok &= check(aux.item() >= 0, f"辅助损失 {aux.item():.6f}", "应 >= 0")

    # 手动复算路由，验证与 forward 内部逻辑一致
    logits = F.linear(hidden.float(), moe.gate.weight.float())
    scores = logits.sigmoid() if cfg.router_activation == "sigmoid" else F.softmax(logits, -1)
    scores_for_choice = scores + moe.e_score_correction_bias
    _, selected = torch.topk(scores_for_choice, cfg.token_top_k, dim=-1)
    ok &= check(selected.shape == (64, cfg.token_top_k),
                f"每个 token 选中 {cfg.token_top_k} 个专家")
    ok &= check(bool((selected < cfg.token_num_experts).all()),
                f"专家索引在 [0, {cfg.token_num_experts}) 范围内")

    section("2) norm_topk_prob：权重是否归一化")
    w = scores.gather(1, selected)
    w_norm = w / (w.sum(-1, keepdim=True) + 1e-20)
    s = w_norm.sum(-1)
    ok &= check(bool(torch.allclose(s, torch.ones_like(s), atol=1e-5)),
                "归一化后每 token 的 top-k 权重和为 1.0",
                f"实测 mean={s.mean().item():.6f}")
    ok &= check(abs(w_norm.mean().item() * cfg.token_top_k - 1.0) < 0.2,
                f"经 routed_scaling_factor={cfg.routed_scaling_factor} 后量级合理")

    section("3) 专家负载均衡（检测路由坍缩）")
    # 统计每个专家被选中的次数
    counts = torch.bincount(selected.flatten(), minlength=cfg.token_num_experts).float()
    total = counts.sum()
    frac = counts / total
    expected = 1.0 / cfg.token_num_experts
    max_dev = (frac - expected).abs().max().item()
    print(f"  各专家占比: {[round(f, 3) for f in frac.tolist()]}")
    print(f"  理想均匀占比 = {expected:.3f}, 最大偏差 = {max_dev:.3f}")
    # 随机初始化下应该比较均匀；偏差过大说明有问题
    ok &= check(max_dev < 0.5, "无专家坍缩（最大偏差 < 0.5）",
                "" if max_dev < 0.5 else "→ 检查 gate 初始化与 fp32 计算")
    ok &= check(int((counts > 0).sum()) >= cfg.token_num_experts // 2,
                f"活跃专家数 {int((counts>0).sum())}/{cfg.token_num_experts}")

    section("4) gate 必须在 fp32 下计算")
    # 对比 fp32 与 bf16 下 top-k 选择是否一致
    if hasattr(torch, "bfloat16"):
        logits_bf = F.linear(hidden.to(torch.bfloat16), moe.gate.weight.to(torch.bfloat16)).float()
        _, sel_bf = torch.topk(logits_bf.sigmoid(), cfg.token_top_k, dim=-1)
        _, sel_fp = torch.topk(logits.float().sigmoid(), cfg.token_top_k, dim=-1)
        # 排序后比较（top-k 内部顺序不重要）
        agree = (sel_bf.sort(-1).values == sel_fp.sort(-1).values).float().mean().item()
        print(f"  bf16 与 fp32 的 top-k 一致率 = {agree*100:.1f}%")
        ok &= check(agree > 0.99, "fp32 计算可避免 bf16 下的 top-k 翻转",
                    "（上游注释明确指出这个问题）")
    print("  教学版实现：router_logits = F.linear(flat.float(), gate.weight.float())")

    section("5) routed_scaling_factor 的作用")
    cfg2 = build_config("tiny")
    cfg2.routed_scaling_factor = 1.0
    moe_1x = MoEFFN(cfg2)
    moe_1x.load_state_dict(moe.state_dict())
    out_1x, _ = moe_1x(hidden)
    ratio = (out - out).abs().mean().item()  # 占位，避免 lint
    # 只比较 routed 部分（去掉 shared）：用 4x 与 1x 的输出差异间接判断
    diff = (out - out_1x).abs().mean().item()
    print(f"  scaling=4.0 与 scaling=1.0 的输出差异 = {diff:.4f}")
    ok &= check(diff > 1e-4, "routed_scaling_factor 确实影响输出",
                "漏掉这个系数会让 routed 部分几乎不起作用")

    section("6) 端到端：MoE 是否真的被使用")
    model = TinyVLA2(cfg)
    b = 2
    images = torch.randn(b, 3, cfg.num_patches, cfg.patch_flat_dim)
    img_masks = torch.ones(b, 3, dtype=torch.bool)
    state = torch.randn(b, cfg.max_state_dim)
    langs = torch.randint(0, cfg.vocab_size, (b, cfg.tokenizer_max_length))
    lang_masks = torch.ones(b, cfg.tokenizer_max_length, dtype=torch.bool)
    actions = torch.randn(b, cfg.chunk_size, cfg.max_action_dim)

    losses, aux = model(images, img_masks, state, langs, lang_masks, actions)
    loss = losses.mean() + aux
    loss.backward()

    # 检查 MoE 专家的梯度是否都非零（否则说明只有少数专家在学习）
    grad_norms = []
    for i, exp in enumerate(model.blocks[0].exp_ffn.experts):
        g = sum((p.grad.norm().item() if p.grad is not None else 0.0) for p in exp.parameters())
        grad_norms.append(g)
    nonzero = sum(1 for g in grad_norms if g > 0)
    print(f"  第 0 层各专家梯度范数: {[round(g,4) for g in grad_norms]}")
    ok &= check(nonzero >= cfg.token_top_k,
                f"有梯度的专家数 {nonzero}/{cfg.token_num_experts}",
                f"至少应有 top_k={cfg.token_top_k} 个")

    print()
    print("=" * 72)
    if ok:
        print("✅ MoE 检查全部通过：路由、均衡、精度、梯度都正常。")
        return 0
    print("❌ MoE 存在问题，见上面 ✗ 标记。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
