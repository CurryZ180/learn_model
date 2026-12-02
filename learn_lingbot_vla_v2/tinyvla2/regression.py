#!/usr/bin/env python3
"""全量回归验证：审计修复后的十项检查。

对应任务要求的验证清单：
  1. 语法检查        2. 模块导入      3. 前向传播
  4. Tensor Shape    5. 数据流完整性  6. 核心计算机制（注意力）
  7. 梯度传播        8. 推理流程      9. 资源占用
 10. 教学演示回归

用法:
    python -m tinyvla2.regression        # v1
    cd ../learn_lingbot_vla_v2 && python -m tinyvla2.regression
"""

from __future__ import annotations

import ast
import resource
import sys
import time
from pathlib import Path

import torch

from .config import build_config, TinyVLA2Config
from .data import SyntheticVLADatasetV2 as SyntheticVLADataset, collate
from .model import TinyVLA2 as TinyVLA, count_params, make_att_2d_masks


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
    import tinyvla2.config, tinyvla2.data, tinyvla2.model, tinyvla2.train  # noqa: F401
    ok &= chk(True, "tinyvla2.{config,data,model,train} 全部导入成功")

    cfg = build_config("tiny")
    torch.manual_seed(0)
    model = TinyVLA(cfg)
    model.eval()
    ds = SyntheticVLADataset(cfg, num_samples=16)
    batch = collate([ds[i] for i in range(2)])

    head("3) 前向传播检查")
    losses, _aux = model(batch["images"], batch["img_masks"], batch["state"],
                         batch["lang_tokens"], batch["lang_masks"], batch["actions"])
    ok &= chk(losses.shape == (2, cfg.chunk_size, cfg.max_action_dim),
              f"训练前向输出 {tuple(losses.shape)}",
              f"= (B, chunk={cfg.chunk_size}, dim={cfg.max_action_dim})")

    head("4) Tensor Shape 检查")
    shapes = {
        "images": ((2, 3, cfg.num_patches, cfg.patch_flat_dim), tuple(batch["images"].shape)),
        "state": ((2, cfg.max_state_dim), tuple(batch["state"].shape)),
        "actions": ((2, cfg.chunk_size, cfg.max_action_dim), tuple(batch["actions"].shape)),
        "prefix_len": (cfg.prefix_len, cfg.prefix_len),
        "suffix_len": (51, cfg.suffix_len),
        "total_len": (cfg.total_seq_len, cfg.total_seq_len),
        "tok/cam": (cfg.tokens_per_camera, cfg.tokens_per_camera),
    }
    for k, (want, got) in shapes.items():
        ok &= chk(want == got, f"{k:12s} = {got}", "" if want == got else f"期望 {want}")

    head("5) 数据流完整性（逐环节跟踪）")
    with torch.no_grad():
        v = model.vision(batch["images"].reshape(6, cfg.num_patches, cfg.patch_flat_dim))
        ok &= chk(tuple(v.shape) == (6, cfg.tokens_per_camera, cfg.vlm_hidden),
                  f"vision: (6,{cfg.num_patches},{cfg.patch_flat_dim}) → {tuple(v.shape)}",
                  f"每相机 {cfg.tokens_per_camera} token")
        p_emb, p_pad, p_att = model.embed_prefix(
            batch["images"], batch["img_masks"], batch["lang_tokens"], batch["lang_masks"])
        ok &= chk(tuple(p_emb.shape) == (2, cfg.prefix_len, cfg.vlm_hidden),
                  f"embed_prefix → {tuple(p_emb.shape)}",
                  f"prefix = {cfg.num_image_tokens} 视觉 + {cfg.tokenizer_max_length} 语言")
        _suf = model.embed_suffix(
            batch["state"], batch["actions"], torch.full((2,), 0.5))
        s_emb = _suf[0]
        ok &= chk(tuple(s_emb.shape) == (2, 51, cfg.expert_hidden),
                  f"embed_suffix → {tuple(s_emb.shape)}", "suffix = 1 state + 50 action")

    # 【第十阶段修复 P0-2】v2 的 effector 通道必须来自真实夹爪数据、不能是常数。
    # 上游 v2 布局：arm[0:14] | end 占位[14:28] | effector[28:30]。
    # 之前 compute_norm_stats / normalize 都取 [12:14]（arm padding，恒 0），
    # 导致 [28:30] 退化成常数 -1，而 joint_mask 又把它计入 loss。
    eff_act = batch["actions"][:, :, 28:30]
    eff_st = batch["state"][:, 28:30]
    ok &= chk(eff_act.std().item() > 1e-3,
              f"effector 动作通道有变化（std={eff_act.std().item():.4f}）",
              "若为 0 说明统计量取错列、通道被归一化成常数")
    ok &= chk(eff_st.std().item() > 1e-3,
              f"effector state 通道有变化（std={eff_st.std().item():.4f}）")
    ok &= chk(bool((batch["state"][:, 14:28] == 0).all()),
              "end.position 占位 [14:28] 全零（上游 pad_and_concat 语义）")
    _jm0 = batch["joint_mask"][0, 0]
    ok &= chk(bool(_jm0[:12].all()) and not bool(_jm0[12:28].any())
              and bool(_jm0[28:30].all()),
              "joint_mask 布局 = [0:12]T + [12:28]F + [28:30]T")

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
    losses_g, aux_g = model(batch["images"], batch["img_masks"], batch["state"],
                            batch["lang_tokens"], batch["lang_masks"], batch["actions"])
    (losses_g.mean() + aux_g).backward()

    n_layers = len(model.blocks)
    last_vlm_dead = []
    other_dead = []
    for name, prm in model.named_parameters():
        if prm.grad is not None and prm.grad.norm().item() > 0:
            continue
        # 【第十阶段修复 P2-1】末层 VLM 的梯度分布是**非对称**的：
        #   - vlm_k / vlm_v / vlm_n1 **有**梯度：它们喂给 expert 的注意力
        #     （expert query 能看到 prefix 的 key/value）
        #   - vlm_o / vlm_n2 / vlm_mlp / vlm_norm **无**梯度：VLM 输出不进入 loss
        #   - vlm_q 梯度为 0（在图中但不影响 loss）
        # 之前用「末层所有 vlm_* 无梯度」一刀切，靠 vlm_norm 凑数，是弱断言。
        # 现在精确区分：只有**输出侧**算 dead。
        _last = f"blocks.{n_layers - 1}."
        is_last_vlm = (
            name == "vlm_norm.weight"
            or name.startswith(_last + "vlm_o.")
            or name.startswith(_last + "vlm_n2.")
            or name.startswith(_last + "vlm_mlp.")
            # 末层 vlm_q / vlm_q_norm 也只影响 VLM 自身输出 → 梯度恒 0
            or name.startswith(_last + "vlm_q.")
            or name.startswith(_last + "vlm_q_norm.")
        )
        (last_vlm_dead if is_last_vlm else other_dead).append(name)

    # MoE 专家在某个 batch 里可能没被路由到 -> 梯度为 0 是**正常稀疏性**，
    # 不是 bug。原版用 eager 循环同样如此。单独区分出来。
    moe_dead = [n for n in other_dead if "exp_ffn.experts" in n]
    real_dead = [n for n in other_dead if "exp_ffn.experts" not in n]
    ok &= chk(len(real_dead) == 0, "除末层 VLM 输出侧与 MoE 未激活专家外，所有参数都有梯度",
              "" if not real_dead else "异常缺失: " + ", ".join(real_dead[:4]))
    if moe_dead:
        n_experts = len(model.blocks[0].exp_ffn.experts)
        dead_experts = len({n.split("experts.")[1].split(".")[0] for n in moe_dead})
        print(f"  ~ MoE: {dead_experts}/{n_experts} 个专家本 batch 未被路由（正常稀疏性）")
    else:
        print("  ~ MoE: 本 batch 全部专家都被路由到")
    # 精确断言：末层输出侧必须全部无梯度（vlm_o + vlm_n2 + vlm_mlp + vlm_norm）
    _lastp = f"blocks.{n_layers - 1}."
    _expect_dead = (
        {f"{_lastp}vlm_o.weight", "vlm_norm.weight",
         f"{_lastp}vlm_q.weight", f"{_lastp}vlm_q_norm.weight"}
        | {f"{_lastp}vlm_n2.weight"}
        | {f"{_lastp}vlm_mlp.{k}.weight"
           for k in ("gate_proj", "up_proj", "down_proj")}
    )
    ok &= chk(set(last_vlm_dead) == _expect_dead,
              f"末层 VLM 输出侧无梯度且集合精确匹配（{len(last_vlm_dead)} 个）",
              f"实际 {sorted(last_vlm_dead)}" if set(last_vlm_dead) != _expect_dead else "")
    # 反向断言：末层 vlm_k / vlm_v / vlm_n1 **必须**有梯度（供给 expert 注意力）
    _must_have = [f"blocks.{n_layers - 1}.vlm_k.weight",
                  f"blocks.{n_layers - 1}.vlm_v.weight",
                  f"blocks.{n_layers - 1}.vlm_n1.weight"]
    _has = {n: (dict(model.named_parameters())[n].grad is not None
                and dict(model.named_parameters())[n].grad.norm().item() > 0)
            for n in _must_have}
    ok &= chk(all(_has.values()),
              "末层 VLM 的 k/v/n1 有梯度（喂给 expert 注意力）",
              "" if all(_has.values()) else f"缺失: {[k for k,v in _has.items() if not v]}")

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
        a1 = model.sample_actions(batch["images"], batch["img_masks"], batch["state"],
                                  batch["lang_tokens"], batch["lang_masks"], noise=noise)
        a2 = model.sample_actions(batch["images"], batch["img_masks"], batch["state"],
                                  batch["lang_tokens"], batch["lang_masks"], noise=noise)
    ok &= chk(tuple(a1.shape) == (2, cfg.chunk_size, cfg.max_action_dim),
              f"输出 {tuple(a1.shape)}")
    ok &= chk(torch.allclose(a1, a2), "推理确定性（同 noise 同输出）")
    # 【第八阶段修复 P7】此前只测"两次相同输入输出一致"，无法发现 cache 实现错误。
    # 补一条真正的数值对照：cache 路径 vs 每步全量重算路径。
    with torch.no_grad():
        a_full = model.sample_actions(batch["images"], batch["img_masks"], batch["state"],
                                      batch["lang_tokens"], batch["lang_masks"],
                                      noise=noise, use_cache=False)
    d_cache = (a1 - a_full).abs().max().item()
    ok &= chk(d_cache < 1e-4,
              f"KV cache 与全量重算数值等价（max|diff|={d_cache:.2e}）",
              "cache 路径必须与逐步全量前向给出相同动作")

    head("9) 笔记本资源占用")
    mem = rss_gb()
    ok &= chk(mem < 4.0, f"峰值内存 {mem:.2f} GB", "（笔记本可承受上限 4GB）")
    ok &= chk(True, f"模型参数量 {count_params(model)/1e6:.2f}M")

    head("10) 教学演示功能回归")
    # v2 的推理仍是「每步完整前向」（P4 的 cache 优化只在 v1 实现，
    # v2 部分见审计报告「未解决问题」）
    with torch.no_grad():
        v = model.vision(batch["images"].reshape(6, cfg.num_patches, cfg.patch_flat_dim))
    ok &= chk(tuple(v.shape) == (6, cfg.tokens_per_camera, cfg.vlm_hidden), f"vision 输出 {tuple(v.shape)}")
    if cfg.use_moe:
        moe_params = sum(p.numel() for n, p in model.named_parameters() if "exp_ffn" in n)
        ok &= chk(moe_params > 0, f"MoE 参数 {moe_params/1e6:.2f}M（可观察专家路由）")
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
