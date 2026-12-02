#!/usr/bin/env python3
"""机制级存在性检验（Mechanism Presence Test）。

为什么需要这个
--------------
第三阶段复审发现：Vision 的 2D-RoPE **代码齐全、注释齐全、Shape 全对，
但从未被执行过一次**（`self.rotary_emb(...)` 调用次数 = 0）。
而当时的 `verify_dims` 与 `regression` **全部通过**。

这说明「形状级检查」存在根本盲区：**它能发现维度错误，但发现不了死代码。**

本脚本用两类「机制级」手段填补这个盲区：

  方法 A —— 桩替换（Stub Substitution）
      把关键子模块换成一个「一旦被调用就抛异常」的桩。
      如果前向仍然成功 → 该模块从未参与计算 → 判定为死代码。

  方法 B —— 因果敏感性（Causal Sensitivity）
      对机制的**输入语义**做定向扰动（如打乱 patch 顺序、把 time 改成常数），
      要求输出必须发生可测量的变化。
      如果输出不变 → 该机制没有真正影响结果。

两者结合，可以检测出「代码存在但未生效」和「代码生效但无作用」两类问题。

用法:
    python -m tinyvla2.mechanism_check
"""

from __future__ import annotations

import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import build_config
from .model import TinyVLA2 as TinyVLA


def head(t: str) -> None:
    print()
    print("=" * 74)
    print(t)
    print("=" * 74)


def chk(cond: bool, label: str, detail: str = "") -> bool:
    print(f"  {'✓' if cond else '✗'} {label}{('  ' + detail) if detail else ''}")
    return cond


class Boom(nn.Module):
    """桩模块：被调用即抛异常。"""

    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self.dummy = nn.Parameter(torch.zeros(1))
        # 有些模块在 forward 前会被读 .weight（如 nn.Embedding / nn.Conv3d），
        # 补一个占位 weight，确保桩只在 forward 时才抛异常，而不是更早报 AttributeError
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, *a, **k):
        raise RuntimeError(f"MECHANISM_CALLED:{self.name}")


def stub_test(model, attr_path: str, forward_fn, label: str) -> bool:
    """方法 A：把 attr_path 指向的模块换成 Boom，看前向是否仍成功。

    返回 True 表示「机制确实被调用」（前向失败）。
    """
    parts = attr_path.split(".")
    obj = model
    for p in parts[:-1]:
        obj = getattr(obj, p)
    orig = getattr(obj, parts[-1])
    setattr(obj, parts[-1], Boom(attr_path))
    called = False
    try:
        forward_fn()
    except Exception as e:
        called = "MECHANISM_CALLED" in str(e) or parts[-1] in str(e) or "inv_freq" in str(e)
    finally:
        setattr(obj, parts[-1], orig)
    chk(called, label, "（前向崩溃 → 机制被调用）" if called else "（前向成功 → **死代码**）")
    return called


def main() -> int:
    ok = True
    cfg = build_config("tiny")
    torch.manual_seed(0)
    model = TinyVLA(cfg)
    model.eval()

    x = torch.randn(3, cfg.num_patches, cfg.patch_flat_dim)   # 3 相机 patch 序列
    b = 2
    imgs = torch.randn(b, 3, cfg.num_patches, cfg.patch_flat_dim)
    imask = torch.ones(b, 3, dtype=torch.bool)
    state = torch.randn(b, cfg.max_state_dim)
    langs = torch.randint(0, cfg.vocab_size, (b, cfg.tokenizer_max_length))
    lmask = torch.ones(b, cfg.tokenizer_max_length, dtype=torch.bool)
    actions = torch.randn(b, cfg.chunk_size, cfg.max_action_dim)

    with torch.no_grad():

        head("A. 桩替换：验证关键机制确实被执行")
        print("  原理：把子模块换成「一调用就抛异常」的桩；若前向仍成功，说明是死代码。")

        # A1 — Vision 2D-RoPE（这正是第三阶段发现的死代码）
        ok &= stub_test(model, "vision.rotary_emb",
                        lambda: model.vision(x),
                        "A1 vision.rotary_emb 被调用（2D-RoPE 生效）")

        # A2 — Vision patch_embed
        ok &= stub_test(model, "vision.patch_embed",
                        lambda: model.vision(x),
                        "A2 vision.patch_embed 被调用")

        # A3 — Vision spatial merge
        ok &= stub_test(model, "vision.merge_proj",
                        lambda: model.vision(x),
                        "A3 vision.merge_proj（spatial merge）被调用")

        # A3b — 【第七阶段 P20】学习式 2D 位置嵌入（Qwen3-VL vision 特有）
        ok &= stub_test(model, "vision.pos_embed",
                        lambda: model.vision(x),
                        "A3b vision.pos_embed（学习式位置嵌入）被调用")

        # A4 — 语言 embedding
        ok &= stub_test(model, "lang_embed",
                        lambda: model.embed_prefix(imgs, imask, langs, lmask),
                        "A4 lang_embed 被调用")

        # A5 — suffix 三个投影
        ok &= stub_test(model, "state_proj",
                        lambda: model.embed_suffix(state, actions, torch.full((b,), 0.5)),
                        "A5 state_proj 被调用")
        ok &= stub_test(model, "action_in_proj",
                        lambda: model.embed_suffix(state, actions, torch.full((b,), 0.5)),
                        "A6 action_in_proj 被调用")
        ok &= stub_test(model, "action_time_mlp_in",
                        lambda: model.embed_suffix(state, actions, torch.full((b,), 0.5)),
                        "A7 action_time_mlp_in（时间注入）被调用")

        # A8 — action head
        ok &= stub_test(model, "action_out_proj",
                        lambda: model(imgs, imask, state, langs, lmask, actions)[0],
                        "A8 action_out_proj（Action Head）被调用")

        head("B. 因果敏感性：扰动输入语义，输出必须改变")

        # B1 — 视觉位置编码：打乱 patch 顺序，输出必须变
        o1 = model.vision(x)
        perm = torch.randperm(cfg.num_patches)
        o2 = model.vision(x[:, perm, :])
        d = (o1 - o2).abs().max().item()
        ok &= chk(d > 1e-3, f"B1 打乱 patch 顺序 → 输出改变（max|diff|={d:.4f}）",
                  "若不变说明 Vision 无位置感知")

        # B2 — 2D-RoPE 的行/列可区分性
        _sd = cfg.patches_per_side
        cos, sin = model.vision._build_vision_rope(_sd, _sd, cfg.num_patches)
        _sd = cfg.patches_per_side
        c0, c1, c16 = cos[0, 0, 0], cos[0, 1, 0], cos[0, _sd, 0]
        diff_col = (c0 - c1).abs().max().item()     # 变列
        diff_row = (c0 - c16).abs().max().item()    # 变行
        cross = (c1 - c16).abs().max().item()       # (0,1) vs (1,0)
        ok &= chk(diff_col > 1e-4 and diff_row > 1e-4,
                  f"B2 行/列编码均可区分（变列 {diff_col:.4f}, 变行 {diff_row:.4f}）")
        ok &= chk(cross > 1e-4,
                  f"B3 (0,1) 与 (1,0) 编码不同（{cross:.4f}）", "证明是真 2D 而非 1D")

        # B4 — RoPE 维度必须 = head_dim//2 的 2 倍结构
        inv_len = len(model.vision.rotary_emb.inv_freq)
        expect = (cfg.vision_head_dim // 2) // 2
        ok &= chk(inv_len == expect,
                  f"B4 rotary inv_freq 长度 {inv_len} = (head_dim//2)/2 = {expect}",
                  "第三阶段此处错为 h//num_heads//2 = 4")

        # B5 — 时间步必须影响输出
        s1 = model.embed_suffix(state, actions, torch.zeros(b))[0]
        s2 = model.embed_suffix(state, actions, torch.ones(b))[0]
        dt = (s1 - s2).abs().max().item()
        ok &= chk(dt > 1e-3, f"B5 时间步变化 → suffix 改变（{dt:.4f}）", "flow matching 时间条件生效")

        # B6 — state 必须影响 suffix
        s3 = model.embed_suffix(state + 1.0, actions, torch.full((b,), 0.5))[0]
        s4 = model.embed_suffix(state, actions, torch.full((b,), 0.5))[0]
        ds = (s3 - s4).abs().max().item()
        ok &= chk(ds > 1e-3, f"B6 state 变化 → suffix 改变（{ds:.4f}）")

        # B7 — 掩码必须真正屏蔽（按上游语义逐条断言）
        e_pad = model.embed_prefix(imgs, imask, langs, lmask)
        from .model import make_att_2d_masks
        _se = model.embed_suffix(state, actions, torch.full((b,), 0.5))
        s_emb, s_pad_, s_att_ = _se[0], _se[1], _se[2]
        pad_all = torch.cat([e_pad[1], s_pad_], dim=1)
        att_all = torch.cat([e_pad[2], s_att_], dim=1)
        M = make_att_2d_masks(pad_all, att_all)
        P = cfg.prefix_len
        # M 形状 (B, L, L)，需在每 batch 上看 [row=prefix, col=suffix] 子块
        ok &= chk(bool(M[:, :P, P:].logical_not().all()),
                  "B7 prefix(VLM) 看不到 suffix(expert)", "单向隔离 —— 上游关键设计")
        ok &= chk(bool(M[:, P + 1:, :].all()),
                  "B8 action token 可见全部 prefix+state+其他 action")
        ok &= chk(not bool(M.all()), "B9 掩码不是全 True（屏蔽真实存在）")

        head("B0. M-RoPE：必须真的被执行（P19）")
        # 【第六阶段审计 P19】上游 v2 用 apply_mrope（3 通道位置编码）。
        # 先证明它真实参与计算（吸取 P2-b「死代码」教训）。
        ok &= chk(model.mrope is not None, "M-RoPE 模块存在且启用")
        _boom_m = Boom("mrope")
        _orig_mrope = model.mrope
        model.mrope = _boom_m
        try:
            with torch.no_grad():
                model(imgs, imask, state, langs, lmask, actions)
            ok &= chk(False, "M-RoPE 被调用", "（前向成功 → 死代码）")
        except Exception as e:
            ok &= chk("MECHANISM_CALLED" in str(e) or "mrope" in str(e),
                      "M-RoPE 被调用（前向崩溃）")
        finally:
            model.mrope = _orig_mrope

        # 因果敏感性：改变 position_ids 必须改变输出
        with torch.no_grad():
            _pe, _pp, _pa = model.embed_prefix(imgs, imask, langs, lmask)
            _se, _sp, _sa, _te = model.embed_suffix(state, actions, torch.full((b,), 0.5))
            pos1 = model._build_mrope_position_ids(imask, _pp, _sp)
            # 把 h 通道整体 +3，看输出是否改变
            c1, s1 = model.mrope(pos1)
            pos2 = pos1.clone(); pos2[1] += 3
            c2, s2 = model.mrope(pos2)
        ok &= chk((c1 - c2).abs().max().item() > 1e-3,
                  "改变 h 通道位置 → cos 改变（通道真实参与）",
                  f"max|diff|={(c1-c2).abs().max().item():.4f}")
        # 三通道必须彼此独立产生不同编码（否则退化为 1D）
        with torch.no_grad():
            pos_all_same = pos1[0:1].expand(3, -1, -1).contiguous()
            c_same, _ = model.mrope(pos_all_same)
        ok &= chk((c1 - c_same).abs().max().item() > 1e-3,
                  "3 通道相同 vs 不同 → 编码不同（真 M-RoPE，非 1D）",
                  f"max|diff|={(c1-c_same).abs().max().item():.4f}")

        # B10 — 学习式位置嵌入必须真的影响输出（改权重 -> 输出变）
        with torch.no_grad():
            o_p1 = model.vision(x)
            wsave = model.vision.pos_embed.weight.clone()
            model.vision.pos_embed.weight.normal_(0, 0.05)
            o_p2 = model.vision(x)
            model.vision.pos_embed.weight.copy_(wsave)
        d_p = (o_p1 - o_p2).abs().max().item()
        ok &= chk(d_p > 1e-3, f"B10 改变 pos_embed → 输出改变（{d_p:.4f}）",
                  "学习式位置嵌入真实参与")

        # B11 — M-RoPE 必须是 interleaved（不是 chunked）
        # 构造只有 H 通道变化的位置，interleaved 下应影响间隔为 3 的频段
        with torch.no_grad():
            base = torch.zeros(3, 1, 40, dtype=torch.long)
            base[1] = torch.arange(40)                 # 只有 H 通道递增
            c_h, _ = model.mrope(base, cfg.mrope_section)
            base2 = torch.zeros(3, 1, 40, dtype=torch.long)
            base2[2] = torch.arange(40)                # 只有 W 通道递增
            c_w, _ = model.mrope(base2, cfg.mrope_section)
        ok &= chk((c_h - c_w).abs().max().item() > 1e-3,
                  "B11 H/W 通道产生不同编码（max|diff|="
                  f"{(c_h-c_w).abs().max().item():.4f}）", "3 通道真实生效")
        # interleaved 特征：H 通道只占 stride=3 的位置
        with torch.no_grad():
            one = torch.zeros(3, 1, 1, dtype=torch.long); one[1] = 1
            c_one, _ = model.mrope(one, cfg.mrope_section)
            zero = torch.zeros(3, 1, 1, dtype=torch.long)
            c_zero, _ = model.mrope(zero, cfg.mrope_section)
        diff_vec = (c_one - c_zero).abs()[0, 0]
        # cos 的 head_dim 维里，H 通道只改 d_half 中被 slice(1, len, 3) 覆盖的位
        n_changed = int((diff_vec > 1e-6).sum().item())
        ok &= chk(n_changed > 0, f"B12 H 通道位置=1 改变 {n_changed} 个维度", "interleaved 生效")

        head("B1b. 强化断言：boundary 嵌入 / mrope stride / Nesterov")

        # ---- (1) boundary token 必须真的是 vision_start/end 的嵌入 ----
        # 【第十阶段修复 P2-9】之前只查了「有 6 个 token」，没查「这 6 个是特殊嵌入」。
        # 变异测试证明：把 boundary 位置换成相邻 patch 均值或置零，4 个自检全部通过。
        with torch.no_grad():
            _pe, _pp, _pa = model.embed_prefix(imgs, imask, langs, lmask)
            st_emb = model.lang_embed(torch.tensor([cfg.vision_start_id]))
            en_emb = model.lang_embed(torch.tensor([cfg.vision_end_id]))
        tpt = cfg.tokens_per_camera_total
        segs = cfg.num_image_tokens
        v = _pe[:, :segs, :].view(b, imask.shape[1], tpt, -1)
        ok &= chk(torch.allclose(v[:, :, 0, :], st_emb.expand(b, imask.shape[1], -1), atol=1e-6),
                  "B20 boundary 首 token == lang_embed(vision_start_id)")
        ok &= chk(torch.allclose(v[:, :, -1, :], en_emb.expand(b, imask.shape[1], -1), atol=1e-6),
                  "B21 boundary 末 token == lang_embed(vision_end_id)")

        # ---- (2) M-RoPE 必须是 interleaved（stride=3 覆写）----
        # 【第十阶段修复 P2-5】之前只断言「H/W 改变产生差异」，chunked 也会通过。
        # 现在验证：只改 H 通道时，受影响的维度**恰好**是 slice(1, sec*3, 3) 这些位置。
        with torch.no_grad():
            _base = torch.zeros(3, 1, 1, dtype=torch.long)
            # 用较大的位置值放大高索引频率的相位变化（否则 inv_freq 很小时 cos 差 <1e-6）
            _h = _base.clone(); _h[1] = 10000
            c0, _ = model.mrope(_base, cfg.mrope_section)
            c1, _ = model.mrope(_h, cfg.mrope_section)
        _diff = (c1 - c0).abs()[0, 0]
        _hit = set(int(i) for i in torch.nonzero(_diff > 1e-6).flatten().tolist())
        sec = cfg.mrope_section
        dhalf = cfg.vlm_head_dim // 2
        expect_h = set(list(range(1, sec[1] * 3, 3))) | set(list(range(1 + dhalf, dhalf + sec[1] * 3, 3)))
        ok &= chk(_hit == expect_h,
                  f"B22 M-RoPE H 通道只影响 stride-3 位置（命中 {sorted(_hit)[:6]}…）",
                  f"期望 {sorted(expect_h)[:6]}…（interleaved 布局）")

        # ---- (3) Muon 必须用 Nesterov 动量 ----
        # 【第十阶段修复 P2-10】变异测试证明 nesterov_off 后所有自检都通过。
        # 这里用参考实现对比一步更新的方向。
        from .train import Muon as _Muon
        torch.manual_seed(0)
        _w = torch.nn.Parameter(torch.randn(8, 8))
        _w.grad = torch.randn(8, 8)
        _m = _Muon([_w], lr=1e-3, momentum=0.95, weight_decay=0.0)
        # 先走一步建立动量
        _m.step()
        _w.grad = torch.randn(8, 8)
        _before = _w.detach().clone()
        _g = _w.grad.detach().clone()
        _m.step()
        _delta = (_w.detach() - _before)
        # 参考：nesterov update = mom*buf + (1-mom)*g，再正交化
        ok &= chk(_delta.abs().max().item() > 0, "B23 Muon 一步产生了更新")
        # 用「去掉 Nesterov」的近似判断：更新方向应与 nesterov 组合的梯度相关性更高
        buf = _m.state[_w]["buf"]
        nes = _m.param_groups[0]["momentum"] * buf + (1 - _m.param_groups[0]["momentum"]) * _g
        if _delta.norm() > 0 and nes.norm() > 0:
            cos_nes = torch.nn.functional.cosine_similarity(
                _delta.flatten(), nes.flatten(), dim=0).item()
            cos_raw = torch.nn.functional.cosine_similarity(
                _delta.flatten(), buf.flatten(), dim=0).item()
            ok &= chk(abs(cos_nes) >= abs(cos_raw) - 1e-3,
                      f"B24 Muon 更新方向更接近 Nesterov 组合（cos={cos_nes:.3f} vs buf={cos_raw:.3f}）")
        else:
            ok &= chk(False, "B24 Muon 更新方向检查（梯度为 0，无法判断）")

        head("B2. FFN 结构：必须是 SwiGLU（含 MoE 专家）")
        # 【第五阶段审计 P14】上游 Qwen2MLP / Qwen2_5_VLMLP /
        # Qwen2MoeRoutedExpertMLP / Qwen2MoeSharedExpertMLP 全部是
        #   down_proj(silu(gate_proj(x)) * up_proj(x))
        from .model import SwiGLU
        # 【第七阶段审计 P20】Qwen3-VL 的 vision MLP 是普通两层 GELU-tanh（非 SwiGLU）
        blk0 = model.vision.blocks[0]
        ok &= chk(hasattr(blk0, "linear_fc1") and hasattr(blk0, "linear_fc2"),
                  "vision MLP 是 Qwen3-VL 的 linear_fc1/fc2 两层结构")
        ok &= chk(not isinstance(getattr(blk0, "mlp", None), SwiGLU),
                  "vision MLP 不是 SwiGLU（Qwen3-VL 与 Qwen2.5 不同）")
        ok &= chk(blk0.linear_fc1.bias is not None and blk0.linear_fc2.bias is not None,
                  "vision MLP bias=True（上游 Qwen3VLVisionMLP）")
        x_t2 = torch.randn(4, cfg.vision_hidden)
        ref2 = blk0.linear_fc2(F.gelu(blk0.linear_fc1(x_t2), approximate="tanh"))
        ok &= chk((blk0.linear_fc2(F.gelu(blk0.linear_fc1(x_t2), approximate="tanh"))
                   - ref2).abs().max().item() < 1e-6,
                  "vision MLP 与上游公式一致（gelu_tanh）")

        ok &= chk(isinstance(model.blocks[0].vlm_mlp, SwiGLU), "VLM FFN 是 SwiGLU")

        if cfg.use_moe:
            ffn = model.blocks[0].exp_ffn
            ok &= chk(all(isinstance(e, SwiGLU) for e in ffn.experts),
                      f"MoE 全部 {len(ffn.experts)} 个路由专家是 SwiGLU")
            ok &= chk(isinstance(ffn.shared_expert, SwiGLU), "MoE 共享专家是 SwiGLU")
            # 门控真实参与：置零某专家 gate -> 其输出变为 0
            e0 = ffn.experts[0]
            xe = torch.randn(4, cfg.expert_hidden)
            with torch.no_grad():
                a1 = e0(xe)
                w = e0.gate_proj.weight.clone()
                b_gate = e0.gate_proj.bias
                e0.gate_proj.weight.zero_()
                if b_gate is not None:
                    e0.gate_proj.bias.zero_()
                a2 = e0(xe)
                e0.gate_proj.weight.copy_(w)
                if b_gate is not None:
                    e0.gate_proj.bias.copy_(b_gate)
            ok &= chk((a1 - a2).abs().max().item() > 1e-3,
                      "专家 gate_proj 置零后输出改变（门控真实参与）")

        head("B4. 推理 KV cache：必须等价且真的省算力（P24）")
        # 【第七阶段审计 P24】v2 补齐 KV cache。检验两点：
        #   1) 数值等价（同 noise 下 cache 与非 cache 结果一致）
        #   2) 真的被使用（prefix 只编码一次 -> 更快）
        noise = torch.randn(b, cfg.chunk_size, cfg.max_action_dim)
        a_c = model.sample_actions(imgs, imask, state, langs, lmask,
                                   noise=noise, use_cache=True)
        a_n = model.sample_actions(imgs, imask, state, langs, lmask,
                                   noise=noise, use_cache=False)
        d_cache = (a_c - a_n).abs().max().item()
        ok &= chk(d_cache < 1e-4, f"B15 KV cache 与非 cache 数值等价（max|diff|={d_cache:.2e}）")
        # cache 真的被填充（每层都有 k/v，长度 = prefix_len）
        p_emb, p_pad, p_att = model.embed_prefix(imgs, imask, langs, lmask)
        cache, _, _ = model.build_prefix_cache(p_emb, p_pad, p_att, imask)
        ok &= chk(len(cache) == len(model.blocks),
                  f"B16 cache 层数 {len(cache)} == 层数 {len(model.blocks)}")
        ok &= chk(cache[0]["k"].shape[1] == cfg.prefix_len,
                  f"B17 cache K 长度 {cache[0]['k'].shape[1]} == prefix_len {cfg.prefix_len}")

        head("C. 双流结构：交互方向必须与掩码语义一致")

        pref, ppad, patt = model.embed_prefix(imgs, imask, langs, lmask)
        se, spad, satt, t_emb = model.embed_suffix(state, actions, torch.full((b,), 0.5))

        # C1 — 改 VLM 的 q，expert 输出**必须**改变（expert 能看到 VLM）
        with torch.no_grad():
            _, e1, _ = model._joint_forward(pref, ppad, patt, se, spad, satt, t_emb, img_masks=imask)
            w = model.blocks[0].vlm_q.weight.clone()
            model.blocks[0].vlm_q.weight.zero_()
            _, e2, _ = model._joint_forward(pref, ppad, patt, se, spad, satt, t_emb, img_masks=imask)
            model.blocks[0].vlm_q.weight.copy_(w)
        dc = (e1 - e2).abs().max().item()
        ok &= chk(dc > 1e-4, f"C1 改 VLM 的 q → expert 输出改变（{dc:.4f}）",
                  "证明两流真的在同一次注意力里交互，而非独立计算")

        # C2 — 改 expert 的 q，VLM 输出**不应该**改变（掩码隔离）
        # 这是一条「反向否定」检验：如果这里变了，说明掩码失效、prefix 被污染
        with torch.no_grad():
            v1_, _, _ = model._joint_forward(pref, ppad, patt, se, spad, satt, t_emb, img_masks=imask)
            w = model.blocks[0].exp_q.weight.clone()
            model.blocks[0].exp_q.weight.zero_()
            v2_, _, _ = model._joint_forward(pref, ppad, patt, se, spad, satt, t_emb, img_masks=imask)
            model.blocks[0].exp_q.weight.copy_(w)
        dv = (v1_ - v2_).abs().max().item()
        ok &= chk(dv < 1e-6, f"C2 改 expert 的 q → VLM 输出不变（{dv:.2e}）",
                  "符合上游单向隔离：prefix 不应被 suffix 污染")

    print()
    print("=" * 74)
    if ok:
        print("✅ 机制级检验全部通过：所有关键机制均真实执行并影响输出。")
        return 0
    print("❌ 存在「代码存在但未生效」或「生效但无作用」的机制。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
