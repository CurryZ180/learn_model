#!/usr/bin/env python3
"""全量回归验证：审计修复后的十项检查。

对应任务要求的验证清单：
  1. 语法检查        2. 模块导入      3. 前向传播
  4. Tensor Shape    5. 数据流完整性  6. 核心计算机制（注意力）
  7. 梯度传播        8. 推理流程      9. 资源占用
 10. 教学演示回归

用法:
    python -m tinyvla.regression        # v1
    cd ../learn_lingbot_vla_v2 && python -m tinyvla2.regression
"""

from __future__ import annotations

import ast
import resource
import sys
import time
from pathlib import Path

import torch

from .config import build_config
from .data import SyntheticVLADataset, collate
from .model import TinyVLA, count_params, make_att_2d_masks


def head(t: str) -> None:
    print()
    print("=" * 74)
    print(t)
    print("=" * 74)


def chk(cond: bool, label: str, detail: str = "") -> bool:
    print(f"  {'✓' if cond else '✗'} {label}{('  ' + detail) if detail else ''}")
    return cond


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


def main() -> int:
    ok = True
    root = Path(__file__).resolve().parent

    head("1) 语法检查（AST 解析所有源文件）")
    for py in sorted(root.glob("*.py")):
        try:
            ast.parse(py.read_text())
            ok &= chk(True, f"{py.name} 语法正确")
        except SyntaxError as e:
            ok &= chk(False, f"{py.name} 语法错误: {e}")

    head("2) 模块导入检查")
    import tinyvla.config, tinyvla.data, tinyvla.model, tinyvla.train  # noqa: F401
    ok &= chk(True, "tinyvla.{config,data,model,train} 全部导入成功")

    cfg = build_config("tiny")
    torch.manual_seed(0)
    model = TinyVLA(cfg)
    model.eval()
    ds = SyntheticVLADataset(cfg, num_samples=16)
    batch = collate([ds[i] for i in range(2)])

    head("3) 前向传播检查")
    losses = model(batch["images"], batch["img_masks"], batch["state"],
                   batch["lang_tokens"], batch["lang_masks"], batch["actions"])
    ok &= chk(losses.shape == (2, cfg.chunk_size, cfg.max_action_dim),
              f"训练前向输出 {tuple(losses.shape)}",
              f"= (B, chunk={cfg.chunk_size}, dim={cfg.max_action_dim})")

    head("4) Tensor Shape 检查")
    shapes = {
        "images": ((2, 3, 256, 1176), tuple(batch["images"].shape)),
        "state": ((2, cfg.max_state_dim), tuple(batch["state"].shape)),
        "actions": ((2, cfg.chunk_size, cfg.max_action_dim), tuple(batch["actions"].shape)),
        "prefix_len": (264, cfg.prefix_len),
        "suffix_len": (51, cfg.suffix_len),
        "total_len": (315, cfg.total_seq_len),
        "tok/cam": (64, cfg.tokens_per_camera),
    }
    for k, (want, got) in shapes.items():
        ok &= chk(want == got, f"{k:12s} = {got}", "" if want == got else f"期望 {want}")

    head("5) 数据流完整性（逐环节跟踪）")
    with torch.no_grad():
        v = model.vision(batch["images"].reshape(6, 256, 1176))
        ok &= chk(tuple(v.shape) == (6, 64, cfg.vlm_hidden),
                  f"vision: (6,256,1176) → {tuple(v.shape)}", "每相机 64 token")
        p_emb, p_pad, p_att = model.embed_prefix(
            batch["images"], batch["img_masks"], batch["lang_tokens"], batch["lang_masks"])
        ok &= chk(tuple(p_emb.shape) == (2, 264, cfg.vlm_hidden),
                  f"embed_prefix → {tuple(p_emb.shape)}", "prefix = 192 视觉 + 72 语言")
        s_emb, s_pad, s_att = model.embed_suffix(
            batch["state"], batch["actions"], torch.full((2,), 0.5))
        ok &= chk(tuple(s_emb.shape) == (2, 51, cfg.expert_hidden),
                  f"embed_suffix → {tuple(s_emb.shape)}", "suffix = 1 state + 50 action")

    # 【第八阶段修复】数据管线的语义自洽性：effector 通道必须来自真实夹爪数据、
    # 不能是常数。此前 compute_norm_stats 从 arm padding 列 [12:14] 取统计量，
    # 导致 [14:16] 通道恒定 -1（模型在学常数）。这条断言防止该 bug 复发。
    eff_actions = batch["actions"][:, :, 14:16]
    eff_states = batch["state"][:, 14:16]
    ok &= chk(eff_actions.std().item() > 1e-3,
              f"effector 动作通道有变化（std={eff_actions.std().item():.4f}）",
              "若为 0 说明统计量取错列、通道被归一化成常数")
    ok &= chk(eff_states.std().item() > 1e-3,
              f"effector state 通道有变化（std={eff_states.std().item():.4f}）")
    # joint_mask 必须恰好点亮 [0:12] ∪ [14:16]，[12:14] 为 False
    jm0 = batch["joint_mask"][0]
    ok &= chk(bool(jm0[:12].all()) and not bool(jm0[12:14].any()) and bool(jm0[14:16].all()),
              "joint_mask 布局 = [0:12]True + [12:14]False + [14:16]True")

    head("6) 核心计算机制：注意力掩码语义")
    P, S = 4, 5
    pad = torch.ones(1, P + S, dtype=torch.bool)
    att = torch.zeros(1, P + S, dtype=torch.bool)
    att[0, P:P + 2] = True
    m = make_att_2d_masks(pad, att)[0]
    ok &= chk(bool(m[P + 2:].all()), "action token 可见全部 prefix+state")
    ok &= chk(bool(m[:P, P:].logical_not().all()), "prefix 看不到 suffix")
    ok &= chk(bool(m[P + 2, P + 3]), "action token 之间双向可见")

    head("7) 梯度传播检查（按双流语义，不是「全都有梯度」）")
    # 【重要】不能简单要求「所有参数都有梯度」。
    # 原版 loss 只由 suffix_out（expert 路径）算出
    # （modeling_lingbot_vla.py:1714/1732-1735：只有 suffix_out 进 action_out_proj），
    # outputs_embeds[0]（VLM 路径）不进入主 loss。因此：
    #   - 最后一层 VLM 的输出侧残差分支（vlm_o/n2/up/down）在所有模型上都得不到梯度
    #   - 其余 VLM 层通过 attention 影响 expert，能正常拿到梯度
    # 这正是双流架构的语义，属于「正确行为」，不能判为 bug。
    model.train()
    loss = model(batch["images"], batch["img_masks"], batch["state"],
                 batch["lang_tokens"], batch["lang_masks"], batch["actions"]).mean()
    loss.backward()

    n_layers = len(model.blocks)
    last_vlm_dead = []
    other_dead = []
    for name, prm in model.named_parameters():
        if prm.grad is not None and prm.grad.norm().item() > 0:
            continue
        # 末层 VLM 输出侧 = 末层 vlm_* 参数 + 最终的 vlm_norm
        # （vlm_norm 只处理 VLM 流的最终输出，该输出不进入 loss）
        is_last_vlm = (name.startswith(f"blocks.{n_layers - 1}.vlm_")
                       or name == "vlm_norm.weight")
        (last_vlm_dead if is_last_vlm else other_dead).append(name)

    ok &= chk(len(other_dead) == 0, "除末层 VLM 输出侧外，所有参数都有梯度",
              "" if not other_dead else "异常缺失: " + ", ".join(other_dead[:4]))
    ok &= chk(len(last_vlm_dead) > 0,
              f"末层 VLM 输出侧无梯度（{len(last_vlm_dead)} 个）",
              "符合原版：loss 只经 expert 路径反传，VLM 末层残差分支不参与")

    # 逐层确认：非末层的 VLM 参数必须全部有梯度（否则才是真 bug）
    for i in range(n_layers - 1):
        missing = [n for n, prm in model.blocks[i].named_parameters()
                   if "vlm" in n and (prm.grad is None or prm.grad.norm().item() == 0)]
        ok &= chk(len(missing) == 0, f"layer{i} 的 VLM 参数全部有梯度",
                  "" if not missing else f"缺失 {missing}")
    gn = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    ok &= chk(gn > 0, f"梯度总范数 = {gn:.2f}")

    head("8) 推理流程检查（P4：KV cache）")
    model.eval()
    torch.manual_seed(123)
    noise = torch.randn(2, cfg.chunk_size, cfg.max_action_dim)
    with torch.no_grad():
        a_cache = model.sample_actions(batch["images"], batch["img_masks"], batch["state"],
                                       batch["lang_tokens"], batch["lang_masks"],
                                       noise=noise, use_cache=True)
        a_full = model.sample_actions(batch["images"], batch["img_masks"], batch["state"],
                                      batch["lang_tokens"], batch["lang_masks"],
                                      noise=noise, use_cache=False)
    rel = (a_cache - a_full).abs().max().item() / (a_full.abs().max().item() + 1e-9)
    ok &= chk(tuple(a_cache.shape) == (2, cfg.chunk_size, cfg.max_action_dim),
              f"输出 {tuple(a_cache.shape)}")
    ok &= chk(rel < 1e-5, f"KV cache 与完整前向数值等价（相对误差 {rel:.2e}）")

    t = time.time()
    for _ in range(2):
        with torch.no_grad():
            model.sample_actions(batch["images"], batch["img_masks"], batch["state"],
                                 batch["lang_tokens"], batch["lang_masks"], use_cache=True)
    t_cache = (time.time() - t) / 2
    t = time.time()
    for _ in range(2):
        with torch.no_grad():
            model.sample_actions(batch["images"], batch["img_masks"], batch["state"],
                                 batch["lang_tokens"], batch["lang_masks"], use_cache=False)
    t_full = (time.time() - t) / 2
    ok &= chk(t_cache < t_full, f"cache 更快: {t_cache*1000:.0f}ms vs {t_full*1000:.0f}ms",
              f"加速 {t_full/t_cache:.2f}x")

    head("9) 笔记本资源占用")
    mem = rss_gb()
    ok &= chk(mem < 4.0, f"峰值内存 {mem:.2f} GB", "（笔记本可承受上限 4GB）")
    ok &= chk(True, f"模型参数量 {count_params(model)/1e6:.2f}M")

    head("10) 教学演示功能回归")
    ok &= chk(hasattr(model, "build_prefix_cache"), "可观察 KV cache 结构（新增教学点）")
    ok &= chk(hasattr(model, "predict_velocity"), "可观察单步速度场（新增教学点）")
    with torch.no_grad():
        pref, pads, atts = model.embed_prefix(
            batch["images"], batch["img_masks"], batch["lang_tokens"], batch["lang_masks"])
        cache, pos = model.build_prefix_cache(pref, pads, atts)
    ok &= chk(len(cache) == cfg.vlm_layers,
              f"cache 层数 {len(cache)} = 层数 {cfg.vlm_layers}")
    ok &= chk(tuple(cache[0]["k"].shape)[1] == cfg.prefix_len,
              f"cache K 长度 {tuple(cache[0]['k'].shape)[1]} = prefix_len {cfg.prefix_len}")
    ok &= chk(hasattr(model, "sample_actions"), "推理入口可用")
    ok &= chk(hasattr(model, "embed_prefix") and hasattr(model, "embed_suffix"),
              "中间层张量可单独获取（供可视化）")

    print()
    print("=" * 74)
    if ok:
        print("✅ 全量回归通过：10 项检查全部 OK")
        return 0
    print("❌ 存在失败项")
    return 1


if __name__ == "__main__":
    sys.exit(main())
