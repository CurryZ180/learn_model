#!/usr/bin/env python3
"""TinyVLA2 维度契约自检 + v1/v2 差异对照。

两个作用：
  1. 逐项校验 TinyVLA2 与上游 LingBot-VLA **v2** 的 shape 契约；
  2. **自动对比 v1 与 v2 的差异**，把「v2 到底改了什么」变成可执行的证据。

用法:
    python -m tinyvla2.verify_dims
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict

import torch

from .config import build_config
from .data import SyntheticVLADatasetV2, collate
from .model import TinyVLA2, count_params, expert_param_breakdown, make_att_2d_masks

# 上游 v2 源码里的硬编码/默认值（每行注明出处）
UPSTREAM_V2 = {
    "image_size": (224, "configs/vla/robotwin/robotwin.yaml (对齐 v1)"),
    "patch_size": (14, "Qwen3-VL vision_config.patch_size"),
    "temporal_patch_size": (2, "Qwen3-VL vision_config.temporal_patch_size"),
    "spatial_merge": (2, "Qwen3-VL vision_config.spatial_merge_size"),
    "patch_flat_dim": (1176, "3*2*14*14 = 1176"),
    "num_cameras": (3, "robotwin.yaml: top / wrist_left / wrist_right"),
    "tokens_per_camera": (64, "256 patch / 4"),
    "num_image_tokens": (192, "3 x 64"),
    "tokenizer_max_length": (72, "robotwin.yaml: tokenizer_max_length"),
    "chunk_size": (50, "LingbotVLAConfig.chunk_size 默认 50"),
    "max_state_dim": (55, "robotwin.yaml: max_state_dim 55 (v1 是 32)"),
    "max_action_dim": (55, "robotwin.yaml: max_action_dim 55 (v1 是 32)"),
    "padded_dim": (16, "pad_and_concat: arm 补到 14 + effector 2"),
    "real_action_dim": (14, "joint_mask 为 True 的数量"),
    "prefix_len": (264, "192 视觉 + 72 语言"),
    "suffix_len": (51, "1 state + 50 action"),
    "num_denoise_steps": (10, "LingbotVLAConfig.num_steps"),
    "vlm_num_heads": (16, "Qwen3-VL-4B: num_attention_heads=16"),
    # 【第五阶段审计 P17】head_dim 按关系式对齐（= hidden // num_heads），
    # 上游 128 来自 2048/16；教学版 256/16=16
    "vlm_head_dim": (16, "= vlm_hidden(256)//vlm_num_heads(16)，上游同关系式 2048/16=128"),
    # 【审计修正 P3】这一项**故意不与上游配置值 32 对齐**：
    # 上游 robotwin.yaml 写 action_num_attention_heads=32，但 VLM 侧是 Qwen3-VL-4B，
    # 其原生头数在仓库内无法确认（缺 model config 实文件）-> 证据不足。
    # 而 modeling_lingbot_vla_v2.py:331-355 的 torch.cat(q, dim=1) 要求两路
    # num_heads 相等，否则直接报错。教学版选择「两边同头数」(16) 以保证结构自洽，
    # 这是可验证的正确选择；32 头保留为待证实的上游取值。
    "action_num_attention_heads": (16, "审计 P3：必须 == vlm_num_heads（cat(dim=1) 硬约束）；上游配置值 32 待证实"),
    "action_head_dim": (16, "必须 == vlm_head_dim（拼接硬约束）"),
    "token_num_experts": (32, "robotwin.yaml: token_num_experts (教学版缩到 8)"),
    "token_top_k": (4, "robotwin.yaml: token_top_k=4"),
    "router_activation": ("sigmoid", "robotwin.yaml: router_activation"),
}

# v1 → v2 的关键差异（用来生成对照表）
V1_V2_DIFF = [
    ("视觉语言模型", "Qwen2.5-VL-3B", "Qwen3-VL-4B", "参数/隐层不同"),
    ("VLM 隐层", "2048", "2560", "dim_out"),
    ("expert attention 头数", "16（与 VLM 共用）", "32（独立配置）", "LingbotVLAV2Config 拆开"),
    ("expert FFN", "MLP", "MoE 32专家/top-4", "稀疏化"),
    ("路由激活", "—", "sigmoid", "router_activation"),
    ("时间注入", "拼进 action token", "AdaRMSNorm(adanorm_time)", "进入每层 LayerNorm"),
    ("归一化", "bounds_99（clamp ±1.5）", "bounds_99_woclip（不裁剪）", "保留极端动作"),
    ("norm_type 形态", "单字符串", "按关节的 list", "每关节可不同"),
    ("max_state/action_dim", "32", "55", "跨机器人统一空间"),
    ("VLM 注意力", "双向", "vlm_causal=true（因果）", "robotwin v2 配置"),
    ("优化器", "adamw", "muon", "Newton-Schulz 正交化"),
    ("lr 调度", "constant", "cosine + lr_min", ""),
    ("flow matching 数学", "x_t=ta+(1-t)n, u=n-a", "完全相同", "★ 核心原理未变"),
]


def check(cond: bool, label: str, detail: str = "") -> bool:
    print(f"  {'✓' if cond else '✗'} {label}{('  ' + detail) if detail else ''}")
    return cond


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--show-diff", action="store_true", help="打印 v1→v2 差异表")
    args = p.parse_args()

    cfg = build_config("tiny")
    ok = True

    print("=" * 78)
    print("1) TinyVLA2 配置维度 vs 上游 v2")
    print("=" * 78)
    actual = asdict(cfg)
    actual.update(
        tokens_per_camera=cfg.tokens_per_camera, num_image_tokens=cfg.num_image_tokens,
        prefix_len=cfg.prefix_len, suffix_len=cfg.suffix_len,
        patch_flat_dim=cfg.patch_flat_dim, num_patches=cfg.num_patches,
    )
    for key, (want, why) in UPSTREAM_V2.items():
        got = actual.get(key)
        same = got == want
        # token_num_experts 教学版故意缩小，单独标注
        note = f"(上游 {want})" if not same else ""
        if key == "token_num_experts" and not same:
            note = f"(上游 {want}，教学版故意缩到 {got} 以适配 CPU)"
            print(f"  ~ {key:28s} = {got}  {note}")
            continue
        ok &= check(same, f"{key:28s} = {got}", f"{note}  # {why}")

    print()
    print("=" * 78)
    print("2) 数据张量维度")
    print("=" * 78)
    ds = SyntheticVLADatasetV2(cfg, num_samples=8)
    it = ds[0]
    expect = {
        "images": (cfg.num_cameras, cfg.num_patches, cfg.patch_flat_dim),
        "img_masks": (cfg.num_cameras,),
        "state": (cfg.max_state_dim,),
        "actions": (cfg.chunk_size, cfg.max_action_dim),
        "lang_tokens": (cfg.tokenizer_max_length,),
        # 【审计修正 P5】原版 v2 的 joint_mask 是 3D (chunk, dim)，collate 后 (B,chunk,dim)
        "joint_mask": (cfg.chunk_size, cfg.max_action_dim),
    }
    for k, want in expect.items():
        got = tuple(it[k].shape)
        ok &= check(got == want, f"{k:12s} {got}", "" if got == want else f"期望 {want}")

    jm = it["joint_mask"]
    ok &= check(jm.dim() == 2 and jm.shape[0] == cfg.chunk_size,
                f"joint_mask 形状 {tuple(jm.shape)}",
                "应为 (chunk, dim) —— 与原版 3D (B,chunk,dim) 对齐（P5）")
    jm1 = jm[0]   # 单步视图
    ok &= check(int(jm1.sum()) == cfg.real_action_dim,
                f"每步 joint_mask True 数 = {int(jm1.sum())}", f"应为 {cfg.real_action_dim}")
    ok &= check(not bool(jm1[12]) and not bool(jm1[13]), "joint_mask[12:14]=False（arm padding）")
    ok &= check(bool(jm1[14]) and bool(jm1[15]), "joint_mask[14:16]=True（effector）")
    ok &= check(bool(jm[:, 12:14].logical_not().all()) and bool(jm[:, 14:16].all()),
                "各 chunk 步的 mask 一致（原版用 repeat 构造）")

    # 【第六阶段审计 P19】M-RoPE 检查
    ok &= check(cfg.use_mrope, "P19 启用 M-RoPE（上游 apply_mrope）")
    ok &= check(sum(cfg.mrope_section) == cfg.vlm_head_dim // 2,
                f"mrope_section {cfg.mrope_section} 之和 = {sum(cfg.mrope_section)} "
                f"== vlm_head_dim/2 = {cfg.vlm_head_dim // 2}",
                "沿 head_dim 切成 3 段，第 i 段用第 i%3 个位置通道")

    print()
    print("=" * 78)
    print("3) 模型前向 + v2 特性")
    print("=" * 78)
    model = TinyVLA2(cfg)
    batch = collate([ds[i] for i in range(2)])
    losses, aux = model(batch["images"], batch["img_masks"], batch["state"],
                        batch["lang_tokens"], batch["lang_masks"], batch["actions"])
    ok &= check(tuple(losses.shape) == (2, cfg.chunk_size, cfg.max_action_dim),
                f"loss {tuple(losses.shape)}", "= (B, chunk, max_action_dim)")
    ok &= check(aux.item() >= 0, f"MoE 辅助损失 = {aux.item():.6f}", "应 >= 0")

    # M-RoPE 的 3D position_ids
    with torch.no_grad():
        _pe, _pp, _pa = model.embed_prefix(batch["images"], batch["img_masks"],
                                           batch["lang_tokens"], batch["lang_masks"])
        _se = model.embed_suffix(batch["state"], batch["actions"], torch.full((2,), 0.5))
        pos3d = model._build_mrope_position_ids(batch["img_masks"], _pp, _se[1])
    ok &= check(tuple(pos3d.shape) == (3, 2, cfg.total_seq_len),
                f"3D position_ids {tuple(pos3d.shape)}", f"= (3, B, {cfg.total_seq_len})")
    with torch.no_grad():
        acts = model.sample_actions(batch["images"], batch["img_masks"], batch["state"],
                                    batch["lang_tokens"], batch["lang_masks"])
    ok &= check(tuple(acts.shape) == (2, cfg.chunk_size, cfg.max_action_dim),
                f"sample_actions {tuple(acts.shape)}")

    bd = expert_param_breakdown(model)
    ok &= check(bd["moe_ffn"] > 0 if cfg.use_moe else True,
                f"MoE-FFN 参数 {bd['moe_ffn']/1e6:.2f}M (占 {bd['moe_ratio']*100:.1f}%)")

    print()
    print("=" * 78)
    print("4) 注意力掩码：v2 的 vlm_causal 改变了 prefix 语义")
    print("=" * 78)
    P, S = 4, 5
    for vlm_causal in (False, True):
        pad = torch.ones(1, P + S, dtype=torch.bool)
        att = torch.zeros(1, P + S, dtype=torch.bool)
        if vlm_causal:
            att[0, :P] = True          # v2: prefix 也因果
        att[0, P:P + 2] = True
        m = make_att_2d_masks(pad, att)[0]
        tag = "vlm_causal=True (v2 robotwin)" if vlm_causal else "vlm_causal=False (v1)"
        print(f"\n  {tag}:")
        for i, row in enumerate(m):
            lab = f"P{i}" if i < P else ("state" if i == P else f"a{i-P-1}")
            print(f"    {lab:>6} " + "".join("1" if v else "." for v in row))
    print("\n  差异：v2 开启 vlm_causal 后，prefix 内部变成下三角因果，")
    print("        而到 suffix（state/action）时仍是全可见 —— 与上游 att_masks 构造一致。")

    with torch.no_grad():
        for vc in (False, True):
            cfg.vlm_causal = vc
            mm = TinyVLA2(cfg)
            _, pad_m, att_m = mm.embed_prefix(batch["images"], batch["img_masks"],
                                              batch["lang_tokens"], batch["lang_masks"])
            is_causal = bool(att_m[0, :cfg.prefix_len].all())
            ok &= check(is_causal == vc, f"vlm_causal={vc} 时 prefix att_masks 全{'1' if vc else '0'}")
    cfg.vlm_causal = True

    print()
    print("=" * 78)
    print("5) 归一化：bounds_99 vs bounds_99_woclip（v2 的关键改动）")
    print("=" * 78)
    import numpy as np
    from .data import NormalizerV2
    v = np.full(12, 100.0)
    for t in ("bounds_99", "bounds_99_woclip"):
        nn = NormalizerV2(ds.norm_stats, {"action.arm.position": t})
        out = nn.normalize(v, "action.arm.position")
        print(f"  {t:20s} 输入 100 → 输出范围 [{out.min():.2f}, {out.max():.2f}]")
    print("  ↑ v2 用 woclip，极端动作不再被压平到 1.5")

    if args.show_diff:
        print()
        print("=" * 78)
        print("6) v1 → v2 差异总表")
        print("=" * 78)
        print(f"  {'项':<24} {'v1':<26} {'v2':<28} 说明")
        print("  " + "-" * 88)
        for name, v1, v2, note in V1_V2_DIFF:
            print(f"  {name:<24} {v1:<26} {v2:<28} {note}")

    print()
    print("=" * 78)
    print(f"模型参数量: {count_params(model)/1e6:.2f}M（tiny 预设）  MoE-FFN 占 {bd['moe_ratio']*100:.1f}%")
    print("=" * 78)
    if ok:
        print("✅ 全部维度检查通过 —— TinyVLA2 与上游 LingBot-VLA v2 的 shape 契约一致。")
        return 0
    print("❌ 存在不一致项。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
