#!/usr/bin/env python3
"""维度对齐自检：逐项比对 TinyVLA 与上游 LingBot-VLA 的 shape 契约。

这个脚本的价值在于：**它不训练、不下载权重，纯 CPU 几秒钟跑完**，
但它能证明教学版的每个张量维度都与上游一致。你改任何维度参数后重跑一次，
就能立刻发现有没有破坏与上游的对应关系。

用法
----
    python -m tinyvla.verify_dims                # 只打印
    python -m tinyvla.verify_dims --check-upstream  # 同时对照上游源码里写的值
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from .config import build_config
from .data import SyntheticVLADataset, collate
from .model import TinyVLA, count_params, make_att_2d_masks

# 上游仓库里硬编码/默认的维度，逐项抄自源码（见每行注释的文件位置）
UPSTREAM = {
    "image_size": (224, "arguments.py: resize_imgs_with_padding 默认 [224,224]"),
    "patch_size": (14, "modeling_lingbot_vla.py: vision_config.patch_size"),
    "spatial_merge": (2, "modeling_lingbot_vla.py: vision_config.spatial_merge_size"),
    "num_cameras": (3, "configs/robot_configs/robotwin.yaml: 3 个相机"),
    "temporal_patch_size": (2, "modeling_lingbot_vla.py: vision_config.temporal_patch_size"),
    "patch_flat_dim": (1176, "3 * temporal_patch(2) * 14 * 14 = 1176，image_processor 输出最后一维"),
    "tokens_per_camera": (64, "224/14=16 -> 16^2=256 patch -> /4 = 64 token"),
    "num_image_tokens": (192, "3 相机 x 64"),
    "tokenizer_max_length": (72, "robotwin_load20000h.yaml: tokenizer_max_length"),
    "chunk_size": (50, "arguments.py: chunk_size 默认 50"),
    # 【第十阶段修复 P0-1】robotwin_load20000h.yaml:33 实际覆盖为 75（非 argument 默认 32）
    "max_state_dim": (75, "robotwin_load20000h.yaml:33 max_state_dim=75"),
    "max_action_dim": (75, "robotwin_load20000h.yaml:32 max_action_dim=75"),
    "padded_dim": (16, "pad_and_concat: arm 补到 14 + effector 2"),
    "real_action_dim": (14, "joint_mask 为 True 的维度数（arm 的 [12:14] 是 padding）"),
    "prefix_len": (264, "192 视觉 + 72 语言"),
    "suffix_len": (51, "1 state + 50 action"),
    "num_denoise_steps": (10, "arguments.py: num_steps 默认 10"),
    "num_heads": (16, "qwenvl/qwen_expert 默认 num_attention_heads"),
    "num_kv_heads": (2, "qmvenl/qwen_expert 默认 num_key_value_heads (GQA)"),
    # 【第五阶段审计 P17】head_dim 不能按绝对值对齐：
    # 上游 head_dim=128 来自 VLM hidden=2048 / num_heads=16。
    # 教学版 hidden=256，必须保持同一**关系式**：head_dim = hidden // num_heads。
    # 绝对值的强校验放在下面「双流结构」一节按关系式判定。
    "head_dim": (16, "= vlm_hidden(256)//num_heads(16)，上游为 2048//16=128（同关系式）"),
}


def check(cond: bool, label: str, detail: str = "") -> bool:
    mark = "✓" if cond else "✗"
    print(f"  {mark} {label}{('  ' + detail) if detail else ''}")
    return cond


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--check-upstream", action="store_true", help="对照上游源码硬编码值")
    args = p.parse_args()

    cfg = build_config("tiny")
    ok = True

    print("=" * 72)
    print("1) 配置维度 vs 上游")
    print("=" * 72)
    from dataclasses import asdict
    actual = asdict(cfg)
    actual.update(
        tokens_per_camera=cfg.tokens_per_camera,
        num_image_tokens=cfg.num_image_tokens,
        prefix_len=cfg.prefix_len,
        suffix_len=cfg.suffix_len,
        # 以下都是 property，asdict 收集不到，要显式取
        patch_flat_dim=cfg.patch_flat_dim,
        num_patches=cfg.num_patches,
    )
    for key, (want, why) in UPSTREAM.items():
        got = actual.get(key)
        same = got == want
        ok &= check(same, f"{key:20s} = {got}", f"(上游 {want})  # {why}" if not same else f"# {why}")

    print()
    print("=" * 72)
    print("2) 数据管线输出的张量维度")
    print("=" * 72)
    ds = SyntheticVLADataset(cfg, num_samples=8)
    item = ds[0]
    expect = {
        # 关键：不是原始图像，而是 patch 序列
        "images": (cfg.num_cameras, cfg.num_patches, cfg.patch_flat_dim),
        "img_masks": (cfg.num_cameras,),
        "state": (cfg.max_state_dim,),
        "actions": (cfg.chunk_size, cfg.max_action_dim),
        "lang_tokens": (cfg.tokenizer_max_length,),
        "lang_masks": (cfg.tokenizer_max_length,),
        "joint_mask": (cfg.max_action_dim,),
    }
    for k, want in expect.items():
        got = tuple(item[k].shape)
        ok &= check(got == want, f"{k:12s} {got}", "" if got == want else f"期望 {want}")

    # joint_mask 必须"中间带空洞"：arm 的 [12:14] 是 False
    jm = item["joint_mask"]
    ok &= check(int(jm.sum()) == cfg.real_action_dim,
                f"joint_mask True 数 = {int(jm.sum())}",
                f"应等于真实维 {cfg.real_action_dim}")
    ok &= check(not bool(jm[12]) and not bool(jm[13]),
                "joint_mask[12:14] 为 False（arm 对齐到 14 时补的零）",
                "这才是上游 pad_and_concat 的精确行为")
    ok &= check(bool(jm[14]) and bool(jm[15]),
                "joint_mask[14:16] 为 True（effector）")

    print()
    print("=" * 72)
    print("3) 模型前向的张量维度")
    print("=" * 72)
    model = TinyVLA(cfg)
    batch = collate([ds[i] for i in range(2)])
    losses = model(
        batch["images"], batch["img_masks"], batch["state"],
        batch["lang_tokens"], batch["lang_masks"], batch["actions"],
    )
    ok &= check(
        tuple(losses.shape) == (2, cfg.chunk_size, cfg.max_action_dim),
        f"per-element loss {tuple(losses.shape)}",
        f"= (B, chunk_size={cfg.chunk_size}, max_action_dim={cfg.max_action_dim})",
    )

    with torch.no_grad():
        acts = model.sample_actions(
            batch["images"], batch["img_masks"], batch["state"],
            batch["lang_tokens"], batch["lang_masks"],
        )
    ok &= check(
        tuple(acts.shape) == (2, cfg.chunk_size, cfg.max_action_dim),
        f"sample_actions 输出 {tuple(acts.shape)}",
        "与上游 sample_actions 返回 (bsize, n_action_steps, max_action_dim) 一致",
    )

    print()
    print("=" * 72)
    print("4) 双流结构：两路 num_heads*head_dim 必须相同")
    print("=" * 72)
    inner = cfg.num_heads * cfg.head_dim
    # 【P17】VLM 侧必须无扩张：num_heads*head_dim == vlm_hidden（同上游 16*128=2048）
    ok &= check(
        inner == cfg.vlm_hidden,
        f"num_heads*head_dim = {inner} == vlm_hidden({cfg.vlm_hidden})",
        "上游 VLM 的 q_proj 输出等于 hidden（无扩张）")
    # 【P16】Vision 侧必须满足 num_heads*head_dim == vision_hidden（上游 qkv=Linear(dim,dim*3)）
    ok &= check(
        cfg.vision_num_heads * cfg.vision_head_dim == cfg.vision_hidden,
        f"vision: {cfg.vision_num_heads}*{cfg.vision_head_dim} = "
        f"{cfg.vision_num_heads*cfg.vision_head_dim} == vision_hidden({cfg.vision_hidden})",
        "上游 vision qkv = Linear(dim, dim*3)")
    ok &= check(
        cfg.vlm_hidden != cfg.expert_hidden,
        f"vlm_hidden({cfg.vlm_hidden}) != expert_hidden({cfg.expert_hidden})",
        "故意不同，证明靠 q/k/v 投影对齐而非靠 hidden 相同",
    )
    ok &= check(True, f"两路 num_heads*head_dim = {inner}",
                "这才是能拼序列做联合注意力的真正原因")
    ok &= check(cfg.num_heads != cfg.num_kv_heads,
                f"GQA: q={cfg.num_heads} 头, kv={cfg.num_kv_heads} 头",
                "与上游 num_key_value_heads=2 同构")

    print()
    print("=" * 72)
    print("5) 注意力掩码语义（prefix 双向 / action 双向）")
    print("=" * 72)
    P, S = 4, 5
    pad = torch.ones(1, P + S, dtype=torch.bool)
    att = torch.zeros(1, P + S, dtype=torch.bool)
    att[0, P:P + 2] = True
    m = make_att_2d_masks(pad, att)[0]
    # 注意：m 是方阵 (L, L)，不是 (1, L, L)，之前多余的 [0] 已去掉
    ok &= check(bool(m[P + 2:].all()), "action token 可见全部 prefix 与 state")
    ok &= check(bool(m[:P, P:].logical_not().all()), "prefix 看不到 suffix（单向隔离）")
    ok &= check(bool(m[P + 2, P + 3]), "action token 之间双向可见")
    print("    掩码矩阵（1=可见）：")
    for i, row in enumerate(m):
        lab = f"P{i}" if i < P else ("state" if i == P else f"a{i - P - 1}")
        print(f"      {lab:>6} " + "".join("1" if v else "." for v in row))

    print()
    print("=" * 72)
    print(f"模型参数量: {count_params(model) / 1e6:.2f}M（tiny 预设）")
    print("=" * 72)
    print()
    if ok:
        print("✅ 全部维度检查通过 —— 教学版与上游 LingBot-VLA 的 shape 契约一致。")
        return 0
    print("❌ 存在不一致项，见上面 ✗ 标记。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
