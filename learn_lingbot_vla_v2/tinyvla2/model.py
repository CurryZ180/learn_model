"""TinyVLA2 模型：LingBot-VLA **v2** 的同构缩小版。

相对 v1 教学版的四个关键新增
============================
1. **MoE 动作专家**（`qwen2_action_expert.py::Qwen2TokenMoeBlock`）
   每个 token 独立路由到 top-k 个专家，另有 1 个共享专家。
   v2 配置：32 专家 / top-4 / sigmoid 路由 / routed_scaling_factor=4.0。

2. **AdaRMSNorm 时间注入**（`adanorm_time: true`）
   v1 是把 time_emb 拼进 action token；v2 改成用 time 生成 FiLM 参数，
   调制每层 RMSNorm 的 scale/shift —— 时间信息进入**每一层**而不是只在入口。

3. **动作专家独立的 attention 头数**
   v2 显式区分 `vlm_num_heads=16` 与 `action_num_attention_heads=32`。
   两路仍做序列维拼接后共享一次注意力，但各自用独立的 q/k/v/o 投影。

4. **vlm_causal**
   v2 的 robotwin 配置开 `vlm_causal: true`，即 prefix 内部也改因果注意力，
   而 v1 是双向的。体现在 `att_masks` 由全 0 变成全 1。

flow matching 数学与 v1 **完全相同**（这一点很重要，论文核心没变）：
    x_t = t * noise + (1 - t) * actions
    u_t = noise - actions
    loss = |u_t - v_t|                      # L1_fm
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TinyVLA2Config


# ==========================================================================
# 基础组件
# ==========================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x.to(dtype) * self.weight


class AdaRMSNorm(nn.Module):
    """v2 的时间注入方式：RMSNorm + FiLM。

    对应上游 `AdaRMSNorm`（modeling_lingbot_vla_v2.py 里 `replace_lnorm_with_adanorm`
    会把 expert 里每层的 Qwen2RMSNorm 替换成它）。

        y = RMSNorm(x) * (1 + gamma(cond)) + beta(cond)

    上游的 DiT 风格初始化：gamma.weight=0, gamma.bias=1 → 初始时等价于恒等调制，
    这样训练初期不会破坏预训练权重。**这个初始化细节很关键**，容易漏。
    """

    def __init__(self, hidden_size: int, cond_dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
        self.gamma = nn.Linear(cond_dim, hidden_size)
        self.beta = nn.Linear(cond_dim, hidden_size)
        # 【第六阶段审计 P18】DiT style init 必须与上游逐字一致：
        #   modeling_lingbot_vla.py:212-260
        #       nn.init.zeros_(self.gamma.weight)
        #       nn.init.zeros_(self.gamma.bias)     ← 0，不是 1
        #       nn.init.zeros_(self.beta.weight)
        #       nn.init.zeros_(self.beta.bias)
        # 且 forward 用 (1 + gamma)：
        #       hidden_states = (1 + gamma) * hidden_states + beta
        # 教学版原来把 gamma.bias 设为 1 并用 g*x（无 1+），
        # 虽然「从零训练」数值等价，但**加载上游权重会得到 0 输出**
        # （上游 bias=0 → g=0 → 若直接乘 g 则输出全 0）。故必须改成上游写法。
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        xf = xf * self.weight
        if cond is not None:
            # cond: (b, cond_dim) → (b, 1, hidden) 广播到所有 token
            g = self.gamma(cond.float()).unsqueeze(1)
            b = self.beta(cond.float()).unsqueeze(1)
            # 上游：(1 + gamma) * x + beta
            xf = (1 + g) * xf + b
        return xf.to(dtype)


class SwiGLU(nn.Module):
    """对应上游 `Qwen2MLP` / `Qwen2MoeRoutedExpertMLP` / `Qwen2MoeSharedExpertMLP`
    的 FFN 结构（三者代码完全相同）：

        down_proj( act_fn(gate_proj(x)) * up_proj(x) )      # act_fn = SiLU

    【第五阶段审计 P14】教学版此前把 FFN 写成 down(gelu(up(x)))，
    丢掉门控且换了激活 —— 属系统性架构偏差，不是规模缩小。
    """

    def __init__(self, hidden: int, intermediate: int, bias: bool = False):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=bias)
        self.up_proj = nn.Linear(hidden, intermediate, bias=bias)
        self.down_proj = nn.Linear(intermediate, hidden, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def sample_beta(alpha: float, beta: float, bsize: int, device) -> torch.Tensor:
    """与上游一致：Beta(1.5, 1.0) 采样时间步。"""
    g1 = torch.rand((bsize,), device=device).pow(1 / alpha)
    g2 = torch.rand((bsize,), device=device).pow(1 / beta)
    return g1 / (g1 + g2)


def make_att_2d_masks(pad_masks: torch.Tensor, att_masks: torch.Tensor) -> torch.Tensor:
    """逐字复刻上游 utils.make_att_2d_masks（v1/v2 相同）。"""
    cumsum = torch.cumsum(att_masks.to(torch.int32), dim=1)
    att_2d = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d = pad_masks[:, None, :] & pad_masks[:, :, None]
    return att_2d & pad_2d


def create_sinusoidal_pos_embedding(
    time: torch.Tensor, dimension: int,
    min_period: float = 4e-3, max_period: float = 4.0, device="cpu",
) -> torch.Tensor:
    """时间步正弦编码，与上游一致（sin/cos 是拼接而非交错）。"""
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float32, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling = 1.0 / period * 2 * math.pi
    sin_input = scaling[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


class MRotaryEmbedding(nn.Module):
    """M-RoPE 的频率表，对应 Qwen-VL 系列的 `Qwen3VLTextRotaryEmbedding`。

    【第六阶段审计 P19】与 1D RoPE 的区别：
      - 位置 id 是 **3 通道**（temporal / height / width）：shape (3, B, L)
      - 每个通道各自算一套 freqs -> (3, B, L, head_dim)
      - 再按 `mrope_section` 沿 head_dim 切段，第 i 段取第 i%3 个通道
    这让不同频段分别感知时间/行/列位置，是 Qwen-VL 理解图像 2D 结构的基础。
    """

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor):
        """position_ids: (3, B, L) → cos, sin: (3, B, L, head_dim)"""
        c, b, l = position_ids.shape
        assert c == 3, f"M-RoPE 需要 3 个位置通道，得到 {c}"
        inv = self.inv_freq[None, None, :, None].float().expand(3, b, -1, 1)   # (3,B,d/2,1)
        pos = position_ids[:, :, None, :].float()                              # (3,B,1,L)
        freqs = (inv @ pos).transpose(2, 3)                                    # (3,B,L,d/2)
        emb = torch.cat((freqs, freqs), dim=-1)                                # (3,B,L,d)
        return emb.cos(), emb.sin()


def apply_mrope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                mrope_section) -> tuple[torch.Tensor, torch.Tensor]:
    """逐行对应 transformers 的 `apply_multimodal_rotary_pos_emb`。

        mrope_section = list(section) * 2          # [2,3,3] -> [4,6,6]，和为 head_dim
        cos = cat([chunk[i % 3] for i, chunk in enumerate(cos.split(mrope_section, -1))], -1)
        q_embed = q * cos + rotate_half(q) * sin

    q/k 形状：(B, H, L, D)；cos/sin 形状 (3, B, L, D)。
    """
    sec = list(mrope_section) * 2
    assert sum(sec) == cos.shape[-1], f"mrope_section*2 之和 {sum(sec)} 应等于 head_dim {cos.shape[-1]}"
    cos_cat = torch.cat([chunk[i % 3] for i, chunk in enumerate(cos.split(sec, dim=-1))], dim=-1)
    sin_cat = torch.cat([chunk[i % 3] for i, chunk in enumerate(sin.split(sec, dim=-1))], dim=-1)
    # cat 后 cos_cat 形状 (B,L,D)。本模型的 q 是 (B,L,H,D)（序列维在 dim=1），
    # 因此扩成 (B,L,1,D) 才能在 H 维广播。
    cos_u = cos_cat.unsqueeze(2).to(q.dtype)
    sin_u = sin_cat.unsqueeze(2).to(q.dtype)
    q_embed = (q * cos_u) + (rotate_half(q) * sin_u)
    k_embed = (k * cos_u) + (rotate_half(k) * sin_u)
    return q_embed, k_embed


def apply_rope(x: torch.Tensor, positions: torch.Tensor, max_wavelength: float = 10_000.0) -> torch.Tensor:
    d = x.shape[-1]
    dh = d // 2
    pos = positions.to(torch.float32)
    freq = (2.0 / d) * torch.arange(dh, dtype=torch.float32, device=x.device)
    timescale = max_wavelength ** freq
    rad = torch.einsum("bl,h->blh", pos, 1.0 / timescale)[..., None, :]
    sin, cos = torch.sin(rad), torch.cos(rad)
    x1, x2 = x.float().split(dh, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


# ==========================================================================
# v2 变化 2：MoE 专家
# ==========================================================================
class MoEFFN(nn.Module):
    """Token 级稀疏 MoE，对应上游 `Qwen2TokenMoeBlock`。

    结构（v2 `qwen2_action_expert.py:222-360`）:
        router_logits = gate(h)                      # (B*T, num_experts)
        scores = sigmoid(router_logits)              # router_activation="sigmoid"
        scores_for_choice = scores + e_score_correction_bias   # 无损失负载均衡
        topk → selected_experts, routing_weights = scores.gather(...)
        routing_weights /= sum                        # norm_topk_prob
        routing_weights *= routed_scaling_factor      # 4.0
        out = sum_k(w_k * expert_k(h)) + shared_expert(h)

    三个容易漏掉的细节：
      1. gate 必须在 **fp32** 下算。上游注释说：bf16 下 top-k 在分数接近时会翻转，
         导致路由抖动、专家"饿死"。
      2. `normalize_topk_prob=True`：top-k 权重归一化后再乘 scaling factor。
      3. `routed_scaling_factor=4.0`：让 routed 部分与 shared expert 量级匹配。
    """

    def __init__(self, cfg: TinyVLA2Config):
        super().__init__()
        self.cfg = cfg
        self.num_experts = cfg.token_num_experts
        self.top_k = cfg.token_top_k
        hidden = cfg.expert_hidden

        # 路由门控（bias=False，与上游一致）
        self.gate = nn.Linear(hidden, self.num_experts, bias=False)
        # 无损失负载均衡的修正偏置（buffer，不参与梯度）
        self.register_buffer("e_score_correction_bias", torch.zeros(self.num_experts))

        # 稀疏专家：每个专家是一个小 MLP
        # 【第五阶段审计 P14】上游 Qwen2MoeRoutedExpertMLP 是 SwiGLU
        self.experts = nn.ModuleList([
            SwiGLU(hidden, cfg.token_moe_intermediate_size, bias=False)
            for _ in range(self.num_experts)
        ])

        # 共享专家：所有 token 都走，保证基础能力
        # 【第五阶段审计 P14】上游 Qwen2MoeSharedExpertMLP 同样是 SwiGLU
        self.shared_expert = SwiGLU(hidden, cfg.token_shared_intermediate_size, bias=False)
        if cfg.use_shared_expert_gate:
            self.shared_expert_gate = nn.Linear(hidden, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor):
        """返回 (output, aux_loss)。aux_loss 含 router_z_loss 与序列均衡损失。"""
        cfg = self.cfg
        orig_shape = hidden_states.shape
        d = orig_shape[-1]
        flat = hidden_states.reshape(-1, d)               # (N, D)，兼容 2D/3D 输入

        # 细节 1：fp32 算 gate，避免 bf16 下 top-k 翻转
        router_logits = F.linear(flat.float(), self.gate.weight.float())
        if cfg.router_activation == "sigmoid":
            scores = router_logits.sigmoid()
        else:
            scores = F.softmax(router_logits, dim=-1)

        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)
        _, selected = torch.topk(scores_for_choice, self.top_k, dim=-1)
        weights = scores.gather(1, selected)              # (B*T, top_k)

        if cfg.norm_topk_prob:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        if cfg.routed_scaling_factor != 1.0:
            weights = weights * cfg.routed_scaling_factor

        # 累加 top-k 专家输出。
        # 朴素写法是 for k: for e: mask... 的两层循环，在 CPU 上极慢（实测单步 8s）。
        # 这里改为「按专家分组、一次算完该专家的所有 token」：
        # 对每个专家只做一次前向，token 用 gather 汇总。
        out = torch.zeros_like(flat)
        for e in range(self.num_experts):
            # 找出把专家 e 选进 top-k 的那些 (token, 槽位)
            hit = (selected == e)                          # (B*T, top_k) bool
            if not hit.any():
                continue
            tok_idx, slot_idx = hit.nonzero(as_tuple=True)
            w = weights[tok_idx, slot_idx].to(flat.dtype)  # (n_hit,)
            # 同一个 token 可能被同一专家命中多次（极少），用 index_add 累加更稳
            expert_out = self.experts[e](flat[tok_idx])    # (n_hit, D)
            contrib = expert_out * w.unsqueeze(-1)
            out.index_add_(0, tok_idx, contrib)

        # 共享专家
        shared = self.shared_expert(flat)
        if cfg.use_shared_expert_gate:
            shared = torch.sigmoid(self.shared_expert_gate(flat)) * shared
        out = out + shared
        out = out.view(*orig_shape)

        # ---- 辅助损失（对应 v2 的 router_z_loss_coeff / sequence_wise_loss_coeff）----
        aux = flat.new_zeros(())
        if cfg.router_z_loss_coeff > 0:
            # z-loss：惩罚 logits 幅度，稳定路由
            log_z = torch.logsumexp(router_logits, dim=-1)
            aux = aux + cfg.router_z_loss_coeff * (log_z ** 2).mean()
        if cfg.sequence_wise_loss_coeff > 0:
            # 序列级均衡：每个专家分到的 token 比例偏离均匀时惩罚
            counts = torch.zeros(self.num_experts, device=flat.device)
            for k in range(self.top_k):
                counts.scatter_add_(0, selected[:, k], torch.ones_like(selected[:, k], dtype=torch.float))
            frac = counts / (flat.shape[0] * self.top_k)
            aux = aux + cfg.sequence_wise_loss_coeff * (frac * self.num_experts - 1).pow(2).mean()
        return out, aux


# ==========================================================================
# 视觉编码器（与 v1 结构相同，Qwen3-VL 的 patch 布局未变）
# ==========================================================================
class VisionEncoder(nn.Module):
    """(n_img, 256, 1176) → (n_img, 64, vlm_hidden)。

    维度链与 v1 完全一致：
        3 * temporal_patch(2) * 14 * 14 = 1176
        224/14 = 16 → 256 patch → spatial merge 2×2 → 64 token
    """

    def __init__(self, cfg: TinyVLA2Config):
        super().__init__()
        self.cfg = cfg
        h = cfg.vision_hidden
        # 【第五阶段审计 P15】上游 Conv3d 为 bias=False
        self.patch_embed = nn.Conv3d(
            cfg.vision_in_channels, h,
            kernel_size=(cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size),
            stride=(cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size),
            bias=False,
        )
        # 【复审修正 P2-b / P10】与 v1 同步：
        # 1) 删除 pos_embed —— 上游 Qwen3-VL vision tower 同样没有可学习位置编码，
        #    位置信息全部来自 2D-RoPE（Qwen3-VL 沿用了 Qwen2.5-VL 的 rot_pos_emb）。
        # 2) rotary_emb 维度用 head_dim // 2（上游 Qwen2_5_VisionRotaryEmbedding 口径）。
        self.rotary_emb = VisionRotaryEmbedding(cfg.vision_head_dim // 2)

        self.blocks = nn.ModuleList([
            _VisionBlock(h, cfg.vision_num_heads, cfg.vision_head_dim)
            for _ in range(cfg.vision_layers)
        ])
        self.norm = RMSNorm(h, cfg.rms_norm_eps)
        m = cfg.spatial_merge
        self.merge_norm = RMSNorm(h, cfg.rms_norm_eps)
        self.merge_proj = nn.Sequential(
            nn.Linear(h * m * m, h * m * m),
            nn.GELU(),
            nn.Linear(h * m * m, cfg.vlm_hidden),
        )
        # 【审计修正 P1】原版训练路径不做 embedding 缩放，此处同样不缩放。
        # 详见 learn_lingbot_vla_v2/../AUDIT_蚂蚁灵波VLA教学版.md 的 P1 条目。

    def _build_vision_rope(self, h: int, w: int, n_tok: int):
        """构造 Vision 2D-RoPE 的 cos/sin，复刻上游 rot_pos_emb + cat 展开。

        （与 v1 中同名方法逐行一致，详见 v1 model.py 的说明。）
        """
        cfg = self.cfg
        m = cfg.spatial_merge
        dev = self.rotary_emb.inv_freq.device

        hp = torch.arange(h, device=dev, dtype=torch.float32).reshape(-1, 1).expand(h, w)
        hp = hp.reshape(h // m, m, w // m, m).permute(0, 2, 1, 3).flatten()
        wp = torch.arange(w, device=dev, dtype=torch.float32).reshape(1, -1).expand(h, w)
        wp = wp.reshape(h // m, m, w // m, m).permute(0, 2, 1, 3).flatten()
        pos_ids = torch.stack([hp.long(), wp.long()], dim=-1)

        max_grid = max(h, w)
        # 【复审修正】直接调用 rotary_emb 模块（上游写法），
        # 避免 forward 成为死代码（与 v1 同一处修正）
        full = self.rotary_emb(max_grid)                        # (max_grid, head_dim/2)

        rope = full[pos_ids].flatten(1)                        # (N, head_dim)
        head_dim = cfg.vision_head_dim
        emb = torch.cat((rope, rope), dim=-1)[..., :head_dim]
        return emb.cos().unsqueeze(0).unsqueeze(2), emb.sin().unsqueeze(0).unsqueeze(2)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        n_img, num_patch, _ = pixel_values.shape
        side, p, m = cfg.patches_per_side, cfg.patch_size, cfg.spatial_merge

        x = pixel_values.reshape(-1, cfg.vision_in_channels, cfg.temporal_patch_size, p, p)
        x = self.patch_embed(x).flatten(1)          # Conv3d 输出 5 维，必须 flatten
        x = x.reshape(n_img, num_patch, cfg.vision_hidden)

        # 【复审修正 P2-b】2D-RoPE 真正接入计算
        # （v1 此前是死代码，v2 此前完全缺失）
        cos, sin = self._build_vision_rope(side, side, num_patch)
        for blk in self.blocks:
            x = blk(x, cos=cos, sin=sin)
        x = self.norm(x)

        # 【复审修正 P9 配套】序列已按 2×2 分组，merge 直接取连续 4 个（同上游）
        unit = m * m
        x = self.merge_norm(x)
        x = x.view(n_img, (side // m) ** 2, unit * cfg.vision_hidden)
        return self.merge_proj(x)


class VisionRotaryEmbedding(nn.Module):
    """Vision 的 rotary frequency，逐行对应上游 `Qwen2_5_VisionRotaryEmbedding`
    （qwenvl_in_vla.py:84-92）。

        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        forward(seqlen): torch.outer(arange(seqlen), inv_freq)

    注意 `dim` 是 **head_dim // 2**（上游 `Qwen2_5_VisionRotaryEmbedding(head_dim // 2)`），
    所以 inv_freq 长度 = (head_dim//2) / 2 = head_dim/4。这与主模型 RoPE 的
    频率构造不同，Vision 侧是「二维坐标各占一半」的设计。
    """

    def __init__(self, dim: int, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seqlen: int) -> torch.Tensor:
        seq = torch.arange(seqlen, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        return torch.outer(seq, self.inv_freq)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """上游 `rotate_half`（transformers 标准实现）：
        x1 = x[..., :D/2];  x2 = x[..., D/2:]
        return cat([-x2, x1], dim=-1)
    """
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope_vision(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor,
                       sin: torch.Tensor):
    """逐行复刻上游 `apply_rotary_pos_emb_vision`（qwenvl_in_vla.py:235-244）：

        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
        q_embed = (q * cos) + (rotate_half(q) * sin)
        k_embed = (k * cos) + (rotate_half(k) * sin)

    这是 **rotate_half 形式**的 RoPE（相邻维配对旋转的等价写法），
    与主模型 `pi0/utils.apply_rope` 的 `x1*cos - x2*sin` 分块写法不同，
    两者数学等价但实现形态不同，必须分别对应，不能混用。
    """
    # 上游：q 是 (L,H,D)，cos 是 (L,D) -> unsqueeze(-2) 得 (L,1,D)，与 q 广播。
    # 教学版 q 是 (B,H,L,D)，所以 cos 要转成 (B,1,L,D) 才能沿 L 维广播：
    # 传入的 cos 是 (1,L,1,D)（(B,L,1,D) 形式），这里 permute 成 (1,1,L,D)。
    cos = cos.permute(0, 2, 1, 3).float()   # (1,L,1,D) -> (1,1,L,D)
    sin = sin.permute(0, 2, 1, 3).float()
    orig_dtype = q.dtype
    q, k = q.float(), k.float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed.to(orig_dtype), k_embed.to(orig_dtype)


class _VisionBlock(nn.Module):
    def __init__(self, hidden: int, num_heads: int, head_dim: int):
        super().__init__()
        inner = num_heads * head_dim
        self.n1 = RMSNorm(hidden)
        self.qkv = nn.Linear(hidden, inner * 3)
        self.o = nn.Linear(inner, hidden)
        self.n2 = RMSNorm(hidden)
        # 【第五阶段审计 P14】SwiGLU（上游 Qwen2_5_VLMLP）
        self.mlp = SwiGLU(hidden, hidden * 4, bias=False)
        self.num_heads, self.head_dim = num_heads, head_dim

    def forward(self, x, cos=None, sin=None):
        b, l, _ = x.shape
        qkv = self.qkv(self.n1(x)).view(b, l, 3, self.num_heads, self.head_dim)
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
        if cos is not None:
            # 【复审修正 P2-b】应用 2D-RoPE（上游 apply_rotary_pos_emb_vision）
            q, k = _apply_rope_vision(q, k, cos, sin)
        att = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, l, -1)
        x = x + self.o(att)
        # 【第五阶段审计 P14】SwiGLU（上游 Qwen2_5_VLMLP）
        return x + self.mlp(self.n2(x))


# ==========================================================================
# v2 联合注意力层：vlm 用 16 头，expert 用 32 头
# ==========================================================================
class JointBlockV2(nn.Module):
    """一层联合注意力。

    与 v1 教学版的区别：
      * v1: 两路共用同一组 num_heads/head_dim（16×128），拼接后直接算注意力。
      * 【审计修正 P3】上游 `cat(dim=1)` 的隐含前提是两路 (num_heads, head_dim)
        完全相等（q 形状 (B,L,H,D)，只有 L 维可不同）。原教学版曾让 VLM=16、
        expert=32，再把 VLM 线性投影到 32 头硬拼——那是教学版自己发明的层，
        原版没有。现已强制两边同头数，并在 config.__post_init__ 加断言。

      * v2 的 expert 每层 norm 换成 AdaRMSNorm（时间注入）。
    """

    def __init__(self, cfg: TinyVLA2Config):
        super().__init__()
        self.cfg = cfg
        # 两路必须同头数（见 config.__post_init__ 的断言）
        H = cfg.action_num_attention_heads
        D = cfg.action_head_dim
        assert H == cfg.vlm_num_heads and D == cfg.vlm_head_dim
        inner = H * D

        # ---- VLM 流：16 头 → 投影到 32 头的空间 ----
        self.vlm_n1 = RMSNorm(cfg.vlm_hidden, cfg.rms_norm_eps)
        self.vlm_q = nn.Linear(cfg.vlm_hidden, inner)
        self.vlm_k = nn.Linear(cfg.vlm_hidden, cfg.vlm_num_kv_heads * D)
        self.vlm_v = nn.Linear(cfg.vlm_hidden, cfg.vlm_num_kv_heads * D)
        self.vlm_o = nn.Linear(inner, cfg.vlm_hidden, bias=False)
        self.vlm_n2 = RMSNorm(cfg.vlm_hidden, cfg.rms_norm_eps)
        # 【第五阶段审计 P14】SwiGLU（上游 Qwen2MLP）
        self.vlm_mlp = SwiGLU(cfg.vlm_hidden, cfg.vlm_ffn, bias=False)

        # ---- Expert 流：32 头，norm 用 AdaRMSNorm（adanorm_time）----
        cond_dim = cfg.expert_hidden
        if cfg.adanorm_time:
            self.exp_n1 = AdaRMSNorm(cfg.expert_hidden, cond_dim, cfg.rms_norm_eps)
            self.exp_n2 = AdaRMSNorm(cfg.expert_hidden, cond_dim, cfg.rms_norm_eps)
        else:
            self.exp_n1 = RMSNorm(cfg.expert_hidden, cfg.rms_norm_eps)
            self.exp_n2 = RMSNorm(cfg.expert_hidden, cfg.rms_norm_eps)
        self.exp_q = nn.Linear(cfg.expert_hidden, inner)
        self.exp_k = nn.Linear(cfg.expert_hidden, cfg.action_num_key_value_heads * D)
        self.exp_v = nn.Linear(cfg.expert_hidden, cfg.action_num_key_value_heads * D)
        self.exp_o = nn.Linear(inner, cfg.expert_hidden, bias=False)

        # ---- Expert FFN：v2 用 MoE ----
        if cfg.use_moe:
            self.exp_ffn = MoEFFN(cfg)
        else:
            # 【第五阶段审计 P14】非 MoE 分支同样用 SwiGLU
            self.exp_ffn = SwiGLU(cfg.expert_hidden, cfg.expert_hidden * 2, bias=False)

    def forward(self, vlm_x, exp_x, att_mask, position_ids, time_cond=None,
                rope_cos=None, rope_sin=None):
        cfg = self.cfg
        b, lv, _ = vlm_x.shape
        le = exp_x.shape[1]
        H, D = cfg.action_num_attention_heads, cfg.action_head_dim

        n1v = self.vlm_n1(vlm_x)
        qv = self.vlm_q(n1v).view(b, lv, H, D)
        kv = self.vlm_k(n1v).view(b, lv, cfg.vlm_num_kv_heads, D)
        vv = self.vlm_v(n1v).view(b, lv, cfg.vlm_num_kv_heads, D)

        n1e = self.exp_n1(exp_x, time_cond)
        qe = self.exp_q(n1e).view(b, le, H, D)
        ke = self.exp_k(n1e).view(b, le, cfg.action_num_key_value_heads, D)
        ve = self.exp_v(n1e).view(b, le, cfg.action_num_key_value_heads, D)

        # 序列维拼接（与 v1/v2 上游一致）
        q = torch.cat([qv, qe], dim=1)
        k = torch.cat([kv, ke], dim=1)
        v = torch.cat([vv, ve], dim=1)

        if rope_cos is not None:
            # 【第六阶段审计 P19】M-RoPE（3 通道位置编码）
            q, k = apply_mrope(q, k, rope_cos, rope_sin, cfg.mrope_section)
        else:
            q = apply_rope(q, position_ids)
            k = apply_rope(k, position_ids)

        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        att = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=att_mask[:, None, :, :],
            enable_gqa=(H != k.shape[1]),
        )
        att = att.transpose(1, 2).reshape(b, lv + le, -1)

        vlm_x = vlm_x + self.vlm_o(att[:, :lv])
        exp_x = exp_x + self.exp_o(att[:, lv:])
        vlm_x = vlm_x + self.vlm_mlp(self.vlm_n2(vlm_x))

        if cfg.use_moe:
            ffn_out, aux = self.exp_ffn(self.exp_n2(exp_x, time_cond))
            exp_x = exp_x + ffn_out
            self._last_aux = aux
        else:
            exp_x = exp_x + self.exp_ffn(self.exp_n2(exp_x, time_cond))
            self._last_aux = exp_x.new_zeros(())
        return vlm_x, exp_x


# ==========================================================================
# 主体
# ==========================================================================
class TinyVLA2(nn.Module):
    def __init__(self, cfg: TinyVLA2Config):
        super().__init__()
        self.cfg = cfg

        self.vision = VisionEncoder(cfg)
        self.lang_embed = nn.Embedding(cfg.vocab_size, cfg.vlm_hidden)
        self.blocks = nn.ModuleList([JointBlockV2(cfg) for _ in range(cfg.vlm_layers)])
        self.vlm_norm = RMSNorm(cfg.vlm_hidden, cfg.rms_norm_eps)
        if cfg.adanorm_time:
            self.exp_norm = AdaRMSNorm(cfg.expert_hidden, cfg.expert_hidden, cfg.rms_norm_eps)
        else:
            self.exp_norm = RMSNorm(cfg.expert_hidden, cfg.rms_norm_eps)

        # 【第六阶段审计 P19】M-RoPE 频率表（3 通道）
        self.mrope = MRotaryEmbedding(cfg.vlm_head_dim) if cfg.use_mrope else None

        self.state_proj = nn.Linear(cfg.max_state_dim, cfg.expert_hidden)
        self.action_in_proj = nn.Linear(cfg.max_action_dim, cfg.expert_hidden)
        self.action_out_proj = nn.Linear(cfg.expert_hidden, cfg.max_action_dim)
        self.action_time_mlp_in = nn.Linear(cfg.expert_hidden * 2, cfg.expert_hidden)
        self.action_time_mlp_out = nn.Linear(cfg.expert_hidden, cfg.expert_hidden)

    def sample_time(self, bsize: int, device) -> torch.Tensor:
        t = sample_beta(self.cfg.time_alpha, self.cfg.time_beta, bsize, device)
        return (t * 0.999 + 0.001).to(torch.float32)

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks):
        """(b,3,256,1176) → (b, 264, H)。

        v2 差异：`vlm_causal: true` 时 att_masks 全 1（因果），否则全 0（双向）。
        """
        cfg = self.cfg
        b, n, npatch, flat = images.shape
        img_emb = self.vision(images.reshape(b * n, npatch, flat))
        img_emb = img_emb.view(b, n * cfg.tokens_per_camera, -1)
        lang_emb = self.lang_embed(lang_tokens)
        embs = torch.cat([img_emb, lang_emb], dim=1)

        img_masks_rep = img_masks.unsqueeze(-1).expand(-1, -1, cfg.tokens_per_camera).reshape(b, -1)
        pad_masks = torch.cat([img_masks_rep, lang_masks], dim=1)

        # ★ v2 的 vlm_causal：prefix 内也因果
        fill = 1 if cfg.vlm_causal else 0
        att_masks = torch.full((b, embs.shape[1]), fill, device=embs.device, dtype=torch.bool)
        return embs, pad_masks, att_masks

    def embed_suffix(self, state, noisy_actions, timestep):
        """与上游 embed_suffix 一致：time 既拼进 action token，也返回给 AdaRMSNorm。"""
        cfg = self.cfg
        b = state.shape[0]
        state_emb = self.state_proj(state).unsqueeze(1)

        time_emb = create_sinusoidal_pos_embedding(
            timestep, cfg.expert_hidden, 4e-3, 4.0, state.device
        )
        action_emb = self.action_in_proj(noisy_actions)
        time_rep = time_emb.unsqueeze(1).expand(-1, action_emb.shape[1], -1)
        at = torch.cat([action_emb, time_rep], dim=-1)
        at = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(at)))

        embs = torch.cat([state_emb, at], dim=1)
        pad_masks = torch.ones((b, embs.shape[1]), device=state.device, dtype=torch.bool)
        att_masks = torch.zeros((b, embs.shape[1]), device=state.device, dtype=torch.bool)
        att_masks[:, :2] = True
        return embs, pad_masks, att_masks, time_emb

    def _build_mrope_position_ids(self, img_masks, prefix_pad, suffix_pad):
        """构造 3D 位置 id（temporal/height/width），复刻上游
        `build_prefix_position_ids`（Qwen3-VL `get_rope_index`）+ `_build_full_position_ids`。

        上游语义（modeling_lingbot_vla_v2.py:741-750）：
            valid_prefix_pos = prefix_position_ids.masked_fill(~prefix_pad_masks.unsqueeze(0), 0)
            prefix_offsets   = valid_prefix_pos.amax(dim=(0, 2)) + 1
            suffix_1d        = prefix_offsets[:, None] + cumsum(suffix_pad_masks) - 1
            suffix_position_ids = suffix_1d.unsqueeze(0).expand(3, -1, -1)   # 3 通道相同

        prefix 部分（get_rope_index 的视觉分支）：
            每张图按 (t, h, w) 生成 llm_grid_t/h/w 网格坐标 + 当前起点 offset；
            该图结束后 offset += max(llm_grid_t, llm_grid_h, llm_grid_w)；
            图像之后的文本 token 用线性位置，3 通道相同。

        教学版对应关系：单帧 -> t=0；spatial merge 后网格 8×8 -> h,w ∈ [0,8)；
        每相机 max(1,8,8)=8。
        """
        cfg = self.cfg
        b = img_masks.shape[0]
        gh = gw = cfg.patches_per_side // cfg.spatial_merge      # 8
        dev = prefix_pad.device

        per_sample = []
        for bi in range(b):
            counter = 0
            parts = []
            for _cam in range(cfg.num_cameras):
                # 单帧：t 恒 0；h/w 为 merge 后网格坐标
                t_idx = torch.zeros(gh * gw, dtype=torch.long, device=dev)
                h_idx = torch.arange(gh, device=dev).view(-1, 1).expand(gh, gw).reshape(-1)
                w_idx = torch.arange(gw, device=dev).view(1, -1).expand(gh, gw).reshape(-1)
                parts.append(torch.stack([t_idx + counter, h_idx + counter, w_idx + counter], 0))
                counter += max(1, gh, gw)
            # 文本：线性位置，3 通道相同
            nt = cfg.tokenizer_max_length
            tp = torch.arange(nt, dtype=torch.long, device=dev) + counter
            parts.append(tp.unsqueeze(0).expand(3, -1))
            per_sample.append(torch.cat(parts, dim=1))

        prefix_pos = torch.stack(per_sample, 0).permute(1, 0, 2)      # (B,3,L) -> (3,B,L)

        # suffix：接在 prefix 有效位置之后，3 通道相同（同上游）
        valid = prefix_pos.masked_fill(~prefix_pad.unsqueeze(0), 0)
        prefix_offsets = valid.amax(dim=2).amax(dim=0) + 1            # (B,)
        suffix_1d = prefix_offsets[:, None] + torch.cumsum(suffix_pad.long(), dim=1) - 1
        suffix_pos = suffix_1d.unsqueeze(0).expand(3, -1, -1)
        return torch.cat([prefix_pos, suffix_pos], dim=-1)            # (3,B,315)

    def _joint_forward(self, prefix_embs, prefix_pad, prefix_att,
                       suffix_embs, suffix_pad, suffix_att, time_emb, img_masks=None):
        pad_masks = torch.cat([prefix_pad, suffix_pad], dim=1)
        att_masks = torch.cat([prefix_att, suffix_att], dim=1)
        att_2d = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks.to(torch.int32), dim=1) - 1

        # 【第六阶段审计 P19】M-RoPE：cos/sin 与层无关，只算一次
        rope_cos = rope_sin = None
        if self.mrope is not None:
            full_pos = self._build_mrope_position_ids(img_masks, prefix_pad, suffix_pad)
            rope_cos, rope_sin = self.mrope(full_pos)                 # (3,B,L,D)

        vlm_x, exp_x = prefix_embs, suffix_embs
        aux = prefix_embs.new_zeros(())
        for blk in self.blocks:
            vlm_x, exp_x = blk(vlm_x, exp_x, att_2d, position_ids, time_emb,
                               rope_cos=rope_cos, rope_sin=rope_sin)
            aux = aux + getattr(blk, "_last_aux", aux)
        vlm_x = self.vlm_norm(vlm_x)
        exp_x = self.exp_norm(exp_x, time_emb)
        return vlm_x, exp_x, aux

    def forward(self, images, img_masks, state, lang_tokens, lang_masks,
                actions, noise=None, time=None, loss_type="l1"):
        cfg = self.cfg
        if noise is None:
            noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        if time is None:
            time = self.sample_time(actions.size(0), actions.device)

        # ★ flow matching 核心（v1/v2 完全相同）
        t = time[:, None, None]
        x_t = t * noise + (1 - t) * actions
        u_t = noise - actions

        p_emb, p_pad, p_att = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        s_emb, s_pad, s_att, t_emb = self.embed_suffix(state, x_t, time)
        _, exp_out, aux = self._joint_forward(p_emb, p_pad, p_att, s_emb, s_pad, s_att,
                                              t_emb, img_masks=img_masks)

        v_t = self.action_out_proj(exp_out[:, -cfg.chunk_size:])
        if loss_type == "l1":
            losses = F.l1_loss(u_t, v_t, reduction="none")
        else:
            losses = F.mse_loss(u_t, v_t, reduction="none")
        return losses, aux

    @torch.no_grad()
    def sample_actions(self, images, img_masks, state, lang_tokens, lang_masks, noise=None):
        cfg = self.cfg
        b = state.shape[0]
        if noise is None:
            noise = torch.randn((b, cfg.chunk_size, cfg.max_action_dim),
                                device=state.device, dtype=state.dtype)
        p_emb, p_pad, p_att = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)

        dt = -1.0 / cfg.num_denoise_steps
        x_t = noise
        time = torch.ones(b, device=state.device, dtype=torch.float32)
        while time[0] >= -dt / 2:
            s_emb, s_pad, s_att, t_emb = self.embed_suffix(state, x_t, time)
            _, exp_out, _ = self._joint_forward(p_emb, p_pad, p_att, s_emb, s_pad, s_att,
                                                t_emb, img_masks=img_masks)
            v_t = self.action_out_proj(exp_out[:, -cfg.chunk_size:])
            x_t = x_t + dt * v_t
            time = time + dt
        return x_t


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def expert_param_breakdown(model: TinyVLA2) -> dict:
    """统计 MoE 相关参数量，用于观察稀疏化的收益。"""
    total = count_params(model)
    moe = sum(p.numel() for n, p in model.named_parameters() if "exp_ffn" in n)
    return {
        "total": total,
        "moe_ffn": moe,
        "moe_ratio": moe / total if total else 0.0,
    }
