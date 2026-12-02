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
    python -m tinyvla.mechanism_check
"""

from __future__ import annotations

import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import build_config
from .model import TinyVLA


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

    x = torch.randn(3, 256, 1176)     # 3 相机 patch 序列
    b = 2
    imgs = torch.randn(b, 3, 256, 1176)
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
                        lambda: model(imgs, imask, state, langs, lmask, actions),
                        "A8 action_out_proj（Action Head）被调用")

        head("B. 因果敏感性：扰动输入语义，输出必须改变")

        # B1 — 视觉位置编码：打乱 patch 顺序，输出必须变
        o1 = model.vision(x)
        perm = torch.randperm(256)
        o2 = model.vision(x[:, perm, :])
        d = (o1 - o2).abs().max().item()
        ok &= chk(d > 1e-3, f"B1 打乱 patch 顺序 → 输出改变（max|diff|={d:.4f}）",
                  "若不变说明 Vision 无位置感知")

        # B2 — 2D-RoPE 的行/列可区分性
        cos, sin = model.vision._build_vision_rope(16, 16, 256)
        c0, c1, c16 = cos[0, 0, 0], cos[0, 1, 0], cos[0, 16, 0]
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
                  f"B4 rotary inv_freq 长度 {inv_len} = (vision_head_dim//2)/2 = {expect}")

        # B5 — 时间步必须影响输出
        s1, _, _ = model.embed_suffix(state, actions, torch.zeros(b))
        s2, _, _ = model.embed_suffix(state, actions, torch.ones(b))
        dt = (s1 - s2).abs().max().item()
        ok &= chk(dt > 1e-3, f"B5 时间步变化 → suffix 改变（{dt:.4f}）", "flow matching 时间条件生效")

        # B6 — state 必须影响 suffix
        s3, _, _ = model.embed_suffix(state + 1.0, actions, torch.full((b,), 0.5))
        s4, _, _ = model.embed_suffix(state, actions, torch.full((b,), 0.5))
        ds = (s3 - s4).abs().max().item()
        ok &= chk(ds > 1e-3, f"B6 state 变化 → suffix 改变（{ds:.4f}）")

        # B7 — 掩码必须真正屏蔽（按上游语义逐条断言）
        e_pad = model.embed_prefix(imgs, imask, langs, lmask)
        from .model import make_att_2d_masks
        s_emb, s_pad_, s_att_ = model.embed_suffix(state, actions, torch.full((b,), 0.5))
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

        head("B2. FFN 结构：必须是 SwiGLU，而非两层 GELU MLP")
        # 【第五阶段审计 P14】上游 Qwen2MLP / Qwen2_5_VLMLP 都是
        #   down_proj(silu(gate_proj(x)) * up_proj(x))
        # 教学版曾写成 down(gelu(up(x)))，丢掉门控并换了激活。
        from .model import SwiGLU
        sg = model.vision.blocks[0].mlp
        ok &= chk(isinstance(sg, SwiGLU), "vision block 的 MLP 是 SwiGLU")
        ok &= chk(hasattr(sg, "gate_proj") and hasattr(sg, "up_proj") and hasattr(sg, "down_proj"),
                  "SwiGLU 含 gate/up/down 三个投影（门控机制存在）")
        x_t_ = torch.randn(4, cfg.vision_hidden)
        ref = sg.down_proj(F.silu(sg.gate_proj(x_t_)) * sg.up_proj(x_t_))
        d_ffn = (sg(x_t_) - ref).abs().max().item()
        ok &= chk(d_ffn < 1e-6, f"vision SwiGLU 与上游公式一致（max|diff|={d_ffn:.2e}）")

        vlm_mlp = model.blocks[0].vlm_mlp
        ok &= chk(isinstance(vlm_mlp, SwiGLU), "VLM FFN 是 SwiGLU")
        exp_mlp = model.blocks[0].exp_mlp
        ok &= chk(isinstance(exp_mlp, SwiGLU), "Expert FFN 是 SwiGLU")

        # 门控必须真的起作用：把 gate_proj 置零 -> silu(0)=0 -> 输出变为 0 向量
        xv = torch.randn(4, cfg.vlm_hidden)
        with torch.no_grad():
            o1 = vlm_mlp(xv)
            w_save = vlm_mlp.gate_proj.weight.clone()
            b_save = vlm_mlp.gate_proj.bias
            vlm_mlp.gate_proj.weight.zero_()
            if b_save is not None:
                vlm_mlp.gate_proj.bias.zero_()
            o2 = vlm_mlp(xv)
            vlm_mlp.gate_proj.weight.copy_(w_save)
            if b_save is not None:
                vlm_mlp.gate_proj.bias.copy_(b_save)
        ok &= chk((o1 - o2).abs().max().item() > 1e-3,
                  "gate_proj 置零后输出改变（门控真实参与计算）",
                  f"max|diff|={(o1-o2).abs().max().item():.4f}")

        head("B3. 窗口注意力：必须真的限制可见范围（P22）")
        # 【第七阶段审计 P22】Qwen2.5-VL vision 用 window + full 混合注意力。
        # 因果检验：把窗口掩码置空（退化为全局注意力），输出必须改变。
        _orig_bwm = model.vision._build_window_mask
        with torch.no_grad():
            o_win = model.vision(x)
            model.vision._build_window_mask = lambda *a, **k: None
            o_full = model.vision(x)
            model.vision._build_window_mask = _orig_bwm
        d_win = (o_win - o_full).abs().max().item()
        ok &= chk(d_win > 1e-4, f"B13 窗口注意力 vs 全注意力输出不同（{d_win:.4f}）",
                  "窗口掩码真实生效，非死代码")
        # 窗口结构本身：4 个窗口 x 64 token
        mk = model.vision._build_window_mask(cfg.patches_per_side, 1, x.device)[0, 0]
        n_vis = int(mk.sum().item())
        win = cfg.vision_window_size // cfg.patch_size
        n_win = (cfg.patches_per_side // win) ** 2
        tok_per_win = win * win          # 每窗口覆盖的 patch 数（8x8=64）
        ok &= chk(n_win == 4 and n_vis == n_win * tok_per_win ** 2
                  and int(mk.sum(1)[0].item()) == tok_per_win,
                  f"B14 窗口结构：{n_win} 窗口 x {tok_per_win} token = {n_vis} 可见对",
                  f"窗口边长 {win} patch，每 token 可见 {int(mk.sum(1)[0].item())} 个")

        head("C. 双流结构：交互方向必须与掩码语义一致")

        pref, ppad, patt = model.embed_prefix(imgs, imask, langs, lmask)
        se, spad, satt = model.embed_suffix(state, actions, torch.full((b,), 0.5))

        # C1 — 改 VLM 的 q，expert 输出**必须**改变（expert 能看到 VLM）
        with torch.no_grad():
            _, e1 = model._joint_forward(pref, ppad, patt, se, spad, satt)
            w = model.blocks[0].vlm_q.weight.clone()
            model.blocks[0].vlm_q.weight.zero_()
            _, e2 = model._joint_forward(pref, ppad, patt, se, spad, satt)
            model.blocks[0].vlm_q.weight.copy_(w)
        dc = (e1 - e2).abs().max().item()
        ok &= chk(dc > 1e-4, f"C1 改 VLM 的 q → expert 输出改变（{dc:.4f}）",
                  "证明两流真的在同一次注意力里交互，而非独立计算")

        # C2 — 改 expert 的 q，VLM 输出**不应该**改变（掩码隔离）
        # 这是一条「反向否定」检验：如果这里变了，说明掩码失效、prefix 被污染
        with torch.no_grad():
            v1, _ = model._joint_forward(pref, ppad, patt, se, spad, satt)
            w = model.blocks[0].exp_q.weight.clone()
            model.blocks[0].exp_q.weight.zero_()
            v2, _ = model._joint_forward(pref, ppad, patt, se, spad, satt)
            model.blocks[0].exp_q.weight.copy_(w)
        dv = (v1 - v2).abs().max().item()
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
