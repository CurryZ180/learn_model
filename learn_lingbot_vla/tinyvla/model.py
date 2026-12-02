"""TinyVLA 模型：LingBot-VLA 的「同构缩小版」。

对应上游文件
------------
- `lingbotvla/models/vla/pi0/modeling_lingbot_vla.py`  FlowMatching / LingBotVLA
- `lingbotvla/models/vla/pi0/utils.py`                make_att_2d_masks / sample_beta / RoPE
- `lingbotvla/models/vla/pi0/modeling_pi0.py`         PaliGemmaWithExpertModel（双流）

三个必须理解的要点
------------------
1. **双流结构**：VLM 一路（图像 token + 语言 token）和 Expert 一路（state token +
   chunk 个 action token）各自做 Q/K/V 投影，然后在 **序列维拼接** 共用一次注意力。
   上游 `query_states = torch.cat(query_states, dim=1)` 就是这个意思。

2. **能拼接的真正原因**：不是 hidden 相同，而是两路的
   `num_heads * head_dim` 相同（上游都是 16×128=2048）。所以 VLM 宽 2048、
   Expert 宽 768 也能拼——各自有独立的 q/k/v/o 投影把宽度对齐到 2048。
   本文件里 `tiny` 预设同样让 vlm_hidden≠expert_hidden，结构完全对应。

3. **注意力掩码**：prefix（图像+语言）双向可见；suffix 里 state token 与
   第一个 action token 标记为 1，其余 action token 为 0，再走
   `cumsum[j] <= cumsum[i]` 的规则 —— 结果就是
   prefix ⊂ 互相可见，state 可见 prefix+自身，action 可见 prefix+state+所有 action。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TinyVLAConfig


# ==========================================================================
# 基础组件
# ==========================================================================
class RMSNorm(nn.Module):
    """对应上游 GemmaRMSNorm / Qwen2RMSNorm。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.to(dtype) * self.weight)


class SwiGLU(nn.Module):
    """逐行对应上游 `Qwen2MLP` / `Qwen2_5_VLMLP` / MoE 专家 MLP 的 FFN 结构：

        down_proj( act_fn(gate_proj(x)) * up_proj(x) )

    其中 act_fn = SiLU（即 swish），config.hidden_act = "silu"。
    这是 LLaMA 系（含 Qwen2 / Qwen2.5-VL）的标准 FFN，**不是**两层 GELU MLP。

    【第五阶段审计 P14】教学版此前把所有 FFN 写成
        down(gelu(up(x)))
    即丢掉了**门控机制**（gate_proj）且把激活从 SiLU 换成了 GELU。
    这影响 Vision 每个 block、VLM 每层、Expert 每层 —— 属于系统性架构偏差，
    不是"规模缩小"，必须修正。
    """

    def __init__(self, hidden: int, intermediate: int, bias: bool = False):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=bias)
        self.up_proj = nn.Linear(hidden, intermediate, bias=bias)
        self.down_proj = nn.Linear(intermediate, hidden, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def sample_beta(alpha: float, beta: float, bsize: int, device) -> torch.Tensor:
    """与上游 utils.sample_beta 完全一致（Beta 分布采样，用于时间步）。

    上游用 Beta(1.5, 1.0) 采样 t：偏向取较大值，即更多在「噪声端」训练。
    这是 π0 论文的一个细节——训练时让高噪声区间样本更密集。
    """
    gamma1 = torch.rand((bsize,), device=device).pow(1 / alpha)
    gamma2 = torch.rand((bsize,), device=device).pow(1 / beta)
    return gamma1 / (gamma1 + gamma2)


def make_att_2d_masks(pad_masks: torch.Tensor, att_masks: torch.Tensor) -> torch.Tensor:
    """逐字符复刻自上游 utils.make_att_2d_masks（源自 big_vision）。

    Args:
        pad_masks: bool[B, N]，该位置是否有真实 token
        att_masks: bool[B, N]，1 表示「从这里开始注意力不跨越」，0 表示与上一个 token 同块
    Returns:
        bool[B, N, N]，att_2d_masks[i, q, k] 为 True 表示 query q 可看到 key k
    """
    cumsum = torch.cumsum(att_masks.to(torch.int32), dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] & pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


def create_sinusoidal_pos_embedding(
    time: torch.Tensor,
    dimension: int,
    min_period: float = 4e-3,
    max_period: float = 4.0,
    device="cpu",
) -> torch.Tensor:
    """时间步的正弦位置编码，与上游 utils.create_sinusoidal_pos_embedding 一致。

    上游：proj_width=1024, min_period=4e-3, max_period=4.0
    注意 sin 和 cos 是 **拼接**（cat）而非交错，这与标准 Transformer 的 PE 不同。
    """
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) 必须能被 2 整除")
    if time.ndim != 1:
        raise ValueError("time 需为 (batch_size,) 形状")

    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float32, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def apply_rope(x: torch.Tensor, positions: torch.Tensor, max_wavelength: float = 10_000.0) -> torch.Tensor:
    """RoPE，与上游 utils.apply_rope 一致（前半/后半分量旋转）。"""
    d = x.shape[-1]
    d_half = d // 2
    positions = positions.to(torch.float32)
    freq_exponents = (2.0 / d) * torch.arange(d_half, dtype=torch.float32, device=x.device)
    timescale = max_wavelength ** freq_exponents
    radians = torch.einsum("bl,h->blh", positions, 1.0 / timescale)
    radians = radians[..., None, :]
    sin, cos = torch.sin(radians), torch.cos(radians)
    x1, x2 = x.float().split(d_half, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


# ==========================================================================
# 视觉编码器（Qwen2.5-VL vision tower 的简化）
# ==========================================================================
class VisionEncoder(nn.Module):
    """Qwen2.5-VL vision tower 的简化版。

    **输入格式与上游一致**：不是原始 RGB 图像，而是 image_processor 展平后的
    patch 序列 `(n_img, 256, 1176)`。

    为什么是 1176？
    --------------
    上游 `Qwen2_5_VisionPatchEmbed` 用 `nn.Conv3d(in=3, out=embed_dim,
    kernel=[temporal_patch_size, patch, patch], stride=同)`，其中
    temporal_patch_size=2、patch=14。所以每个 patch 在进入 conv 前要展平成
        in_channels * temporal_patch_size * patch * patch
      = 3 * 2 * 14 * 14 = 1176
    224/14 = 16 → 16² = 256 个 patch（静态图在 temporal 维复制一份）。

    维度走查：
        (n_img, 256, 1176)
        → 重排成 (n_img, 3, 2, 14, 14) → Conv3d(3, vision_hidden, (2,14,14))
        → (n_img, 256, vision_hidden)
        → 2 层 ViT + 位置编码
        → spatial merge 2×2（相邻 4 patch 拼接）
        → (n_img, 64, 4*vision_hidden) → 线性投到 vlm_hidden
        → (n_img, 64, vlm_hidden)

    每相机 64 个 token，正是上游注释里 `768+48`、`image_token_size**2` 的来源。
    """

    def __init__(self, cfg: TinyVLAConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.vision_hidden
        # 对应上游 Conv3d(kernel_size=[temporal_patch_size, patch, patch])
        # 【第五阶段审计 P15】上游 Qwen2_5_VisionPatchEmbed 的 Conv3d 是 bias=False
        self.patch_embed = nn.Conv3d(
            cfg.vision_in_channels,
            h,
            kernel_size=(cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size),
            stride=(cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size),
            bias=False,
        )
        # 【复审修正 P2-b / P10】
        # 1) 删除 pos_embed：上游 Qwen2_5_VisionTransformerPretrainedModel.__init__
        #    （qwenvl_in_vla.py:330-356）**完全没有可学习位置编码参数**，
        #    Vision 的位置信息 100% 来自 2D-RoPE。教学版此前多了一个 pos_embed，
        #    既是原版没有的机制，又掩盖了 RoPE 未生效的事实。
        # 2) rotary_emb 维度修正：上游 `Qwen2_5_VisionRotaryEmbedding(head_dim // 2)`
        #    （qwenvl_in_vla.py:344），head_dim//2 = 64。此前误用
        #    h//num_heads//2 = 4，即使调用也会因维度不匹配而崩溃。
        self.rotary_emb = VisionRotaryEmbedding(cfg.vision_head_dim // 2)

        # 【第五阶段审计 P16】vision 用独立的 head 数与 head_dim
        self.blocks = nn.ModuleList([
            _VisionBlock(h, cfg.vision_num_heads, cfg.vision_head_dim,
                         mlp_intermediate=cfg.vision_mlp_intermediate)
            for _ in range(cfg.vision_layers)
        ])
        self.norm = RMSNorm(h, cfg.rms_norm_eps)

        # spatial merge: 4 个相邻 patch 拼接后降维（对应上游 Qwen2_5_VLPatchMerger）
        m = cfg.spatial_merge
        self.merge_norm = RMSNorm(h, cfg.rms_norm_eps)
        self.merge_proj = nn.Sequential(
            nn.Linear(h * m * m, h * m * m),
            nn.GELU(),
            nn.Linear(h * m * m, cfg.vlm_hidden),
        )
        # 【审计修正 P1】此处原本有 `self.scale = 1/sqrt(vlm_hidden)`。
        # 经逐行核对上游，训练实际走的路径（LingbotVlaPolicy → FlowMatching）
        # 的 embed_prefix（modeling_lingbot_vla.py:1549-1600）**没有任何缩放**：
        #     $ awk 'NR>=1548&&NR<=1600' modeling_lingbot_vla.py | grep 'sqrt'
        #     (空)
        # 那个 "/ sqrt(hidden)" 只出现在 modeling_pi0.py（PaliGemma 分支），
        # 且那里在 embed_prefix 里又乘回了 sqrt(hidden)，
        # 净效果 = 1（见 modeling_pi0.py:363 / 1948 / 1955）。
        # 只保留除法会导致视觉特征被压低 1/sqrt(vlm_hidden)，改变跨模态融合尺度，
        # 属于原理性偏差，故删除。

    def _build_vision_rope(self, h: int, w: int, n_tok: int):
        """构造 Vision 的 2D-RoPE 的 cos/sin，复刻上游 rot_pos_emb + cat 展开。

        上游 qwenvl_in_vla.py:357-382 `rot_pos_emb(grid_thw)`：
            hpos_ids / wpos_ids 分别按 2×2 merge 顺序展开 -> pos_ids (N, 2)
            rotary_pos_emb_full = self.rotary_pos_emb(max_grid_size)   # (max, head_dim/2)
            rotary_pos_emb = rotary_pos_emb_full[pos_ids].flatten(1)   # (N, head_dim)
        然后 forward 里：
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)  # (N, head_dim)
            position_embeddings = (emb.cos(), emb.sin())

        注意 head_dim//2 维 -> 取 [h_pos, w_pos] 后 flatten -> head_dim//2 * 2 = head_dim。
        再 cat 一次自身 -> head_dim * 2 = 2*head_dim？不：上游 rotary_pos_emb 宽度是
        head_dim（因为 pos_ids 有两个分量，各 head_dim/2），cat 后是 2*head_dim，
        而 apply_rotary_pos_emb_vision 里 cos.unsqueeze(-2) 后与 q (...,head_dim) 相乘，
        因此实际生效的是前 head_dim 维。这里按「宽度 = head_dim」构造，与
        apply_rotary_pos_emb_vision 的乘法形状严格一致。
        """
        cfg = self.cfg
        m = cfg.spatial_merge

        # 上游 rot_pos_emb：按 (gh//m, m, gw//m, m) 布局展开 h/w 坐标
        hp = torch.arange(h, device=self.rotary_emb.inv_freq.device, dtype=torch.float32)
        hp = hp.reshape(-1, 1).expand(h, w)
        hp = hp.reshape(h // m, m, w // m, m).permute(0, 2, 1, 3).flatten()

        wp = torch.arange(w, device=self.rotary_emb.inv_freq.device, dtype=torch.float32)
        wp = wp.reshape(1, -1).expand(h, w)
        wp = wp.reshape(h // m, m, w // m, m).permute(0, 2, 1, 3).flatten()

        pos_ids = torch.stack([hp.long(), wp.long()], dim=-1)      # (N, 2)

        # rotary_pos_emb_full: (max_grid, head_dim/2)
        max_grid = max(h, w)
        # 【复审修正】直接调用 rotary_emb 模块（上游写法：
        #   rotary_pos_emb_full = self.rotary_pos_emb(max_grid_size)）
        # 之前用 rotary_emb_forward() 复制了一份计算，导致
        # VisionRotaryEmbedding.forward 成为死代码 —— 虽数学等价，但违反
        # 「唯一实现」原则，且会被死代码扫描标记。
        full = self.rotary_emb(max_grid)                            # (max_grid, head_dim/2)
        rope = full[pos_ids]                                        # (N, 2, head_dim/2)
        rope = rope.flatten(1)                                      # (N, head_dim)

        emb = torch.cat((rope, rope), dim=-1)                       # (N, 2*head_dim) → 取前 head_dim
        emb = emb[..., : cfg.vision_head_dim]
        return emb.cos().unsqueeze(0).unsqueeze(2), emb.sin().unsqueeze(0).unsqueeze(2)

    def _build_window_mask(self, side: int, n_img: int, device) -> torch.Tensor:
        """构造 Qwen2.5-VL 的窗口注意力掩码。

        上游用 cu_window_seqlens 把序列按窗口切段，段内全连接、段间不可见。
        窗口边长 = window_size / patch_size（patch 数），教学版 112/14 = 8。
        注意 patch 序列是 2×2 分组顺序，必须按**真实 patch 坐标**判定窗口，
        不能按序列下标（否则窗口会切错）。
        """
        cfg = self.cfg
        m = cfg.spatial_merge
        w = cfg.vision_window_size // cfg.patch_size      # 每边窗口覆盖的 patch 数（8）
        # 与 RoPE 相同的坐标映射，保证与序列顺序一致
        hp = torch.arange(side).reshape(-1, 1).expand(side, side)
        hp = hp.reshape(side // m, m, side // m, m).permute(0, 2, 1, 3).flatten()
        wp = torch.arange(side).reshape(1, -1).expand(side, side)
        wp = wp.reshape(side // m, m, side // m, m).permute(0, 2, 1, 3).flatten()
        win_id = (hp // w) * (side // w) + (wp // w)                 # (N,)
        mask = win_id[:, None] == win_id[None, :]                     # (N,N)
        return mask[None, None].expand(n_img, 1, -1, -1).to(device)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """pixel_values: (n_img, 256, 1176) → (n_img, 64, vlm_hidden)"""
        cfg = self.cfg
        n_img, num_patch, flat = pixel_values.shape
        side = cfg.patches_per_side
        p = cfg.patch_size

        # 展平的 patch → (n_img, 3, 2, 14, 14)
        # 然后 Conv3d(kernel=(2,14,14), stride=(2,14,14)) 每个 patch 独立卷积
        # → (n_img, 256, h)
        x = pixel_values.reshape(-1, cfg.vision_in_channels, cfg.temporal_patch_size, p, p)
        x = self.patch_embed(x)              # (n_img*256, h, 1, 1, 1) —— Conv3d 5 维输出
        x = x.flatten(1)                     # (n_img*256, h)
        x = x.reshape(n_img, num_patch, self.cfg.vision_hidden)   # (n_img, 256, h)

        # ---- 【复审修正 P2-b】2D-RoPE 真正接入 ----
        # 严格对应上游 qwenvl_in_vla.py:357-382 + 478-480：
        #     rotary_pos_emb = self.rot_pos_emb(grid_thw)     # (seq, head_dim/2)
        #     emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        #     position_embeddings = (emb.cos(), emb.sin())
        # 这里用同一个函数算出 (256, head_dim) 的 cos/sin，并传给每一层。
        cos, sin = self._build_vision_rope(side, side, num_patch)   # (1,N,1,D)

        # 【第七阶段审计 P22】window / full 混合注意力
        win_mask = None
        for i, blk in enumerate(self.blocks):
            if i not in cfg.vision_fullatt_block_indexes:
                if win_mask is None:
                    win_mask = self._build_window_mask(side, n_img, pixel_values.device)
                x = blk(x, cos=cos, sin=sin, attn_mask=win_mask)
            else:
                x = blk(x, cos=cos, sin=sin)
        x = self.norm(x)

        # ---- spatial merge: 16x16 → 8x8 ----
        # 【复审修正 P9 配套】patch 序列现已按上游的 2×2 分组顺序排列，
        # 所以 merge 必须用上游的写法：直接取**连续 4 个** token 作为一组。
        #   qwenvl_in_vla.py:472-473
        #       hidden_states.reshape(seq_len // spatial_merge_unit, spatial_merge_unit, -1)
        # 上游 PatchMerger 也是先 ln_q 再 view(-1, hidden_size) 拼接后过 MLP。
        # 原实现用 view(8,2,8,2)+permute 去临时造分组，在行优先序列下才对；
        # 现在序列已是分组序，必须改成直接 reshape，否则会二次错位。
        m = cfg.spatial_merge
        unit = m * m
        x = self.merge_norm(x)                               # (n, 256, h) —— 先 norm，同上游 ln_q
        x = x.view(n_img, (side // m) ** 2, unit * self.cfg.vision_hidden)
        x = self.merge_proj(x)                               # (n_img, 64, vlm_hidden)
        # 与原版一致：不做额外缩放（见上方 P1 说明）
        return x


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


class _VisionBlock(nn.Module):
    def __init__(self, hidden: int, num_heads: int, head_dim: int,
                 mlp_intermediate: int | None = None):
        super().__init__()
        self.mlp_intermediate = mlp_intermediate if mlp_intermediate is not None else hidden * 4
        inner = num_heads * head_dim
        self.n1 = RMSNorm(hidden)
        self.qkv = nn.Linear(hidden, inner * 3, bias=True)
        self.o = nn.Linear(inner, hidden, bias=True)
        self.n2 = RMSNorm(hidden)
        # 【第五阶段审计 P14】上游 Qwen2_5_VLMLP 是 SwiGLU（gate/up/down + silu）。
        # 【第七阶段审计 P21】上游实例化时传 bias=True
        #   （qwenvl_in_vla.py:262 `self.mlp = Qwen2_5_VLMLP(config, bias=True)`），
        # 且 intermediate_size=3420 / hidden=1280 = 2.67x（不是 4x）。
        self.mlp = SwiGLU(hidden, self.mlp_intermediate, bias=True)
        self.num_heads = num_heads
        self.head_dim = head_dim

    def forward(self, x: torch.Tensor, cos=None, sin=None, attn_mask=None) -> torch.Tensor:
        b, l, _ = x.shape
        qkv = self.qkv(self.n1(x)).view(b, l, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))   # (B,H,L,D)

        # 应用 2D-RoPE（审计修正 P2）。cos/sin 形状 (1,N,1,D/2)，广播到 q/k。
        if cos is not None:
            # 【复审修正 P2-b】必须调用；上游 qwenvl_in_vla.py:168 就是在这里应用
            q, k = _apply_rope_vision(q, k, cos, sin)

        # 【第七阶段审计 P22】窗口注意力：attn_mask 为 (B,1,L,L) bool，True=可见
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        att = att.transpose(1, 2).reshape(b, l, -1)
        x = x + self.o(att)
        return x + self.mlp(self.n2(x))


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


# ==========================================================================
# 双流联合 Transformer（PaliGemmaWithExpertModel 的等价物）
# ==========================================================================
class JointBlock(nn.Module):
    """一层联合注意力：两流各自投影 → 序列维拼接 → 共享注意力 → 各自前馈。

    对应上游 PaliGemmaWithExpertModel.forward 里 for layer_idx 循环的每一步。
    """

    def __init__(self, cfg: TinyVLAConfig):
        super().__init__()
        self.cfg = cfg
        inner = cfg.num_heads * cfg.head_dim

        # ---- VLM 流 ----
        self.vlm_n1 = RMSNorm(cfg.vlm_hidden, cfg.rms_norm_eps)
        self.vlm_q = nn.Linear(cfg.vlm_hidden, inner, bias=True)
        self.vlm_k = nn.Linear(cfg.vlm_hidden, cfg.num_kv_heads * cfg.head_dim, bias=True)
        self.vlm_v = nn.Linear(cfg.vlm_hidden, cfg.num_kv_heads * cfg.head_dim, bias=True)
        self.vlm_o = nn.Linear(inner, cfg.vlm_hidden, bias=False)
        self.vlm_n2 = RMSNorm(cfg.vlm_hidden, cfg.rms_norm_eps)
        # 【第五阶段审计 P14】上游 Qwen2MLP 是 SwiGLU，非两层 GELU MLP
        self.vlm_mlp = SwiGLU(cfg.vlm_hidden, cfg.vlm_ffn, bias=False)

        # ---- Expert 流（宽度可以不同，但 num_heads*head_dim 必须相同）----
        self.exp_n1 = RMSNorm(cfg.expert_hidden, cfg.rms_norm_eps)
        self.exp_q = nn.Linear(cfg.expert_hidden, inner, bias=True)
        self.exp_k = nn.Linear(cfg.expert_hidden, cfg.num_kv_heads * cfg.head_dim, bias=True)
        self.exp_v = nn.Linear(cfg.expert_hidden, cfg.num_kv_heads * cfg.head_dim, bias=True)
        self.exp_o = nn.Linear(inner, cfg.expert_hidden, bias=False)
        self.exp_n2 = RMSNorm(cfg.expert_hidden, cfg.rms_norm_eps)
        # 【第五阶段审计 P14】同上，Expert FFN 也是 SwiGLU
        self.exp_mlp = SwiGLU(cfg.expert_hidden, cfg.expert_ffn, bias=False)

    def forward(self, vlm_x, exp_x, att_mask, position_ids, past_kv=None, use_cache=False,
                fill_kv_cache=False):
        """单层联合注意力。

        【审计修正 P4】新增 KV cache 支持，对应上游 `handle_kv_cache`
        （modeling_lingbot_vla.py 的 QwenvlWithExpertModel.handle_kv_cache）：

            if fill_kv_cache:   past_key_values[layer_idx] = {k, v}      # 首次：写入
            else:               k = cat([cached_k, k], dim=1)            # 后续：拼接

        语义：
          * `fill_kv_cache=True`：只前向 **prefix**，把它的 K/V 存进 cache
          * `use_cache=True, fill_kv_cache=False`：只前向 **suffix**，
            并把 suffix 的 K/V 接到 cache 后面（suffix 之间仍互相可见）
          * 两者都 False：训练时的完整双向计算（原行为不变）
        """
        cfg = self.cfg
        # vlm_x / exp_x 任一可能为 None（KV cache 场景下 prefix 只在首次前向）
        b = vlm_x.shape[0] if vlm_x is not None else exp_x.shape[0]
        lv = vlm_x.shape[1] if vlm_x is not None else 0
        le = exp_x.shape[1] if exp_x is not None else 0

        # 1) 各自算 Q/K/V（先 RMSNorm，与上游 layers[idx](hidden, compute_kqv=True) 一致）
        #    注意：vlm_x/exp_x 任一为 None 时表示该路本次不参与（use_cache 场景）
        qv = kv = vv = qe = ke = ve = None
        if vlm_x is not None:
            qv = self.vlm_q(self.vlm_n1(vlm_x)).view(b, lv, cfg.num_heads, cfg.head_dim)
            kv = self.vlm_k(self.vlm_n1(vlm_x)).view(b, lv, cfg.num_kv_heads, cfg.head_dim)
            vv = self.vlm_v(self.vlm_n1(vlm_x)).view(b, lv, cfg.num_kv_heads, cfg.head_dim)
        if exp_x is not None:
            qe = self.exp_q(self.exp_n1(exp_x)).view(b, le, cfg.num_heads, cfg.head_dim)
            ke = self.exp_k(self.exp_n1(exp_x)).view(b, le, cfg.num_kv_heads, cfg.head_dim)
            ve = self.exp_v(self.exp_n1(exp_x)).view(b, le, cfg.num_kv_heads, cfg.head_dim)

        # 2) 序列维拼接 —— 上游 torch.cat(query_states, dim=1)
        q_parts, k_parts, v_parts = [], [], []
        if qv is not None:
            q_parts.append(qv); k_parts.append(kv); v_parts.append(vv)
        if qe is not None:
            q_parts.append(qe); k_parts.append(ke); v_parts.append(ve)
        q = torch.cat(q_parts, dim=1) if len(q_parts) > 1 else q_parts[0]
        k = torch.cat(k_parts, dim=1) if len(k_parts) > 1 else k_parts[0]
        v = torch.cat(v_parts, dim=1) if len(v_parts) > 1 else v_parts[0]

        # 3) RoPE（两流共用同一套 position_ids，上游如此）
        #    注意顺序：上游先 apply_rope 再 handle_kv_cache，
        #    所以 cached 的 k 已经带过 RoPE，拼接时不能重复施加。
        q = apply_rope(q, position_ids)
        k = apply_rope(k, position_ids)

        # 3.5) KV cache —— 对应上游 handle_kv_cache
        if use_cache:
            if past_kv is None:
                past_kv = {}
            if fill_kv_cache:
                # 首次（prefix）：原样保存 K/V，供后续 suffix 步复用
                past_kv["k"] = k
                past_kv["v"] = v
            else:
                # 后续（suffix）：把缓存的历史 K/V 接在前面
                k = torch.cat([past_kv["k"], k], dim=1)
                v = torch.cat([past_kv["v"], v], dim=1)

        # 4) 共享注意力（att_mask 需 (b,1,Lq,Lk)）
        #    GQA: q 有 num_heads 个头，k/v 只有 num_kv_heads 个，用 enable_gqa 让它们对齐
        q_f = q.transpose(1, 2)   # (b, H,  Lq, D)
        k_f = k.transpose(1, 2)   # (b, Hkv, Lk, D)
        v_f = v.transpose(1, 2)
        att = F.scaled_dot_product_attention(
            q_f, k_f, v_f,
            attn_mask=att_mask[:, None, :, :],
            enable_gqa=(cfg.num_heads != cfg.num_kv_heads),
        )
        att = att.transpose(1, 2).reshape(b, q.shape[1], -1)

        # 5) 拆回两流，各自 o_proj + 残差 + FFN
        #    use_cache 且 fill_kv_cache=False 时只有 suffix 参与，att 全部属于 expert
        if vlm_x is not None:
            vlm_x = vlm_x + self.vlm_o(att[:, :lv])
            vlm_x = vlm_x + self.vlm_mlp(self.vlm_n2(vlm_x))
        if exp_x is not None:
            exp_part = att[:, lv:] if vlm_x is not None else att
            exp_x = exp_x + self.exp_o(exp_part)
            exp_x = exp_x + self.exp_mlp(self.exp_n2(exp_x))
        return vlm_x, exp_x, past_kv


# ==========================================================================
# TinyVLA 主体
# ==========================================================================
class TinyVLA(nn.Module):
    """对应上游 FlowMatching 类。"""

    def __init__(self, cfg: TinyVLAConfig):
        super().__init__()
        self.cfg = cfg

        self.vision = VisionEncoder(cfg)
        self.lang_embed = nn.Embedding(cfg.vocab_size, cfg.vlm_hidden)

        self.blocks = nn.ModuleList([JointBlock(cfg) for _ in range(cfg.vlm_layers)])
        self.vlm_norm = RMSNorm(cfg.vlm_hidden, cfg.rms_norm_eps)
        self.exp_norm = RMSNorm(cfg.expert_hidden, cfg.rms_norm_eps)

        # suffix 端的三个投影（上游同名）
        self.state_proj = nn.Linear(cfg.max_state_dim, cfg.expert_hidden)
        self.action_in_proj = nn.Linear(cfg.max_action_dim, cfg.expert_hidden)
        self.action_out_proj = nn.Linear(cfg.expert_hidden, cfg.max_action_dim)
        # 时间步 + action 的融合 MLP（上游 action_time_mlp_in/out）
        self.action_time_mlp_in = nn.Linear(cfg.expert_hidden * 2, cfg.expert_hidden)
        self.action_time_mlp_out = nn.Linear(cfg.expert_hidden, cfg.expert_hidden)

    # ---------------- 时间采样 ----------------
    def sample_time(self, bsize: int, device) -> torch.Tensor:
        """Beta(1.5,1.0) 采样后压缩到 [0.001, 1.0]，与上游 sample_time 一致。"""
        t = sample_beta(self.cfg.time_alpha, self.cfg.time_beta, bsize, device)
        return (t * 0.999 + 0.001).to(torch.float32)

    # ---------------- prefix ----------------
    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks):
        """图像 + 语言 token 合并成 prefix。

        **与上游一致**：输入是 patch 序列而不是原始图像。
            上游 `embed_prefix`（v1 modeling_lingbot_vla.py:1560-1600）：
                images: (b, n_cam, 256, 1176)
                img_emb = embed_image(images)            → (b*n_cam, 64, vlm_hidden)
                img_emb = rearrange(..., "(b n) l d -> b (n l) d")
                lang_emb = embed_language_tokens(...)     → (b, 72, vlm_hidden)
                embs = cat([img_emb, lang_emb], dim=1)    → (b, 192+72=264, vlm_hidden)
                pad_masks = cat([img_masks重复64次, lang_masks])
                att_masks = zeros(...)  # prefix 双向

        维度：(b, 3, 256, 1176) → (b, 264, H)
        """
        cfg = self.cfg
        b, n, num_patch, flat = images.shape
        img_emb = self.vision(images.reshape(b * n, num_patch, flat))   # (b*n, 64, H)
        img_emb = img_emb.view(b, n * cfg.tokens_per_camera, -1)        # (b, 192, H)

        lang_emb = self.lang_embed(lang_tokens)                          # (b, 72, H)

        embs = torch.cat([img_emb, lang_emb], dim=1)                     # (b, 264, H)
        # 每张图的 mask 复制 tokens_per_camera 次，再与语言 mask 拼接
        img_masks_rep = img_masks.unsqueeze(-1).expand(-1, -1, cfg.tokens_per_camera).reshape(b, -1)
        pad_masks = torch.cat([img_masks_rep, lang_masks], dim=1)        # (b, 264)

        # prefix 双向注意 → att_masks 全 0（上游注释：zeros means bidirection）
        att_masks = torch.zeros((b, embs.shape[1]), device=embs.device, dtype=torch.bool)
        return embs, pad_masks, att_masks

    # ---------------- suffix ----------------
    def embed_suffix(self, state, noisy_actions, timestep):
        """state + 带噪 action + 时间步 → suffix。

        **逐行对应上游** `modeling_lingbot_vla.py:1626-1665`（v1）与
        `lingbot_vla/modeling_lingbot_vla.py:1126-1165`（v2），不做任何改写：

        上游原文（v1）:
            state_emb = self.state_proj(state)
            time_emb  = create_sinusoidal_pos_embedding(timestep, proj_width, 4e-3, 4.0)
            action_emb = self.action_in_proj(noisy_actions)
            time_emb = einops.repeat(time_emb, "b d -> b n d", n=action_emb.shape[1])
            action_time_emb = torch.cat([action_emb, time_emb], dim=-1)
            action_time_emb = self.action_time_mlp_in(action_time_emb)
            action_time_emb = F.silu(action_time_emb)
            action_time_emb = self.action_time_mlp_out(action_time_emb)
            embs = torch.cat([state_emb[:, None], action_time_emb], dim=1)
            pad_masks = torch.ones((bsize, action_time_dim + 1), dtype=torch.bool)
            att_masks = torch.zeros((bsize, action_time_dim + 1), dtype=torch.bool)
            att_masks[:, :2] = True

        ⚠️ 曾经踩的坑（已修正，保留记录以警醒）：
        我一度以为「time_emb 对 50 个位置完全相同，两层 MLP 会把逐位置信息抹平」
        并据此加了一条 `action_time_emb = action_time_emb + action_emb` 的残差。
        这个判断是**错的**：
          * 未训练时 suffix 的跨位置 std 确实会从 0.49 掉到 0.035，但那只是
            随机初始化的自然结果，不代表信息丢失；
          * 训练后网络会**自己学会**放大逐位置信号（实测 std 从 0.035 长到 4.94）；
          * 忠实复现上游写法后，训练完全正常（400 步 loss 0.476），不需要任何 hack。
        教训：**判断"是否有 bug"必须看训练后的行为，不能看未训练网络的中间统计量。**
        """
        cfg = self.cfg
        b = state.shape[0]

        state_emb = self.state_proj(state).unsqueeze(1)                      # (b, 1, E)

        # 正弦位置编码，min_period=4e-3, max_period=4.0（与上游字面一致）
        time_emb = create_sinusoidal_pos_embedding(
            timestep, cfg.expert_hidden, min_period=4e-3, max_period=4.0, device=state.device
        )                                                                    # (b, E)

        action_emb = self.action_in_proj(noisy_actions)                      # (b, 50, E)
        time_emb = time_emb.unsqueeze(1).expand(-1, action_emb.shape[1], -1)
        action_time_emb = torch.cat([action_emb, time_emb], dim=-1)          # (b, 50, 2E)
        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)
        action_time_emb = self.action_time_mlp_out(action_time_emb)          # (b, 50, E)

        embs = torch.cat([state_emb, action_time_emb], dim=1)                # (b, 51, E)
        pad_masks = torch.ones((b, embs.shape[1]), device=state.device, dtype=torch.bool)

        # 前 2 个位置（state 与第一个 action token）标 1，其余 0：与上游一致
        att_masks = torch.zeros((b, embs.shape[1]), device=state.device, dtype=torch.bool)
        att_masks[:, :2] = True
        return embs, pad_masks, att_masks

    # ---------------- 双流前向 ----------------
    def _joint_forward(self, prefix_embs, prefix_pad, prefix_att,
                       suffix_embs, suffix_pad, suffix_att):
        """训练路径：prefix + suffix 一次性完整前向（双向，无 cache）。

        这对应上游训练时 `fill_kv_cache=True` 一次算完的形态，
        数学上等价于「把两流拼起来做一次联合注意力」。
        """
        pad_masks = torch.cat([prefix_pad, suffix_pad], dim=1)
        att_masks = torch.cat([prefix_att, suffix_att], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        # 位置 id = 有效 token 的累积计数-1（上游 position_ids = cumsum(pad_masks)-1）
        position_ids = torch.cumsum(pad_masks.to(torch.int32), dim=1) - 1

        vlm_x, exp_x = prefix_embs, suffix_embs
        for blk in self.blocks:
            vlm_x, exp_x, _ = blk(vlm_x, exp_x, att_2d_masks, position_ids)
        vlm_x = self.vlm_norm(vlm_x)
        exp_x = self.exp_norm(exp_x)
        return vlm_x, exp_x

    # ---------------- 推理：prefix 只算一次（KV cache） ----------------
    def build_prefix_cache(self, prefix_embs, prefix_pad, prefix_att):
        """前向一次 prefix，缓存每层 K/V。对应上游 sample_actions 里的：

            _, past_key_values = self.qwenvl_with_expert.forward(
                attention_mask=prefix_att_2d_masks, position_ids=prefix_position_ids,
                past_key_values=None, inputs_embeds=[prefix_embs, None],
                use_cache=True, fill_kv_cache=True)

        这是原版推理流程的核心优化：**图像+语言只编码一次**，
        之后 10 步去噪都复用这份 cache，而不是每步重算 264 个 token。
        """
        att_2d = make_att_2d_masks(prefix_pad, prefix_att)
        position_ids = torch.cumsum(prefix_pad.to(torch.int32), dim=1) - 1

        vlm_x = prefix_embs
        cache = []
        for blk in self.blocks:
            vlm_x, _, kv = blk(vlm_x, None, att_2d, position_ids,
                               past_kv=None, use_cache=True, fill_kv_cache=True)
            cache.append(kv)
        return cache, position_ids

    def predict_velocity(self, state, x_t, timestep, cache, prefix_pad, prefix_position_ids):
        """给定 cache，只前向 suffix，算出该时间步的速度场 v_t。

        严格对应上游 `predict_velocity`（modeling_lingbot_vla.py）：

            suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
            full_att_2d_masks = cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
            prefix_offsets = sum(prefix_pad_masks, dim=-1)[:, None]
            position_ids = prefix_offsets + cumsum(suffix_pad_masks, dim=1) - 1
            outputs_embeds, _ = forward(attention_mask=full_att_2d_masks,
                                        inputs_embeds=[None, suffix_embs],
                                        past_key_values=past_key_values,
                                        use_cache=..., fill_kv_cache=False)

        三个必须复刻的细节：
          1. 掩码：prefix 部分对 suffix 全部可见 → `prefix_pad[:, None, :].expand(suffix_len, prefix_len)`
          2. position_ids 从 prefix 有效长度**之后**接着编号（不是从 0 开始）
          3. VLM 侧输入为 None —— 它的 K/V 来自 cache，不再重算
        """
        cfg = self.cfg
        suffix_embs, suffix_pad, suffix_att = self.embed_suffix(state, x_t, timestep)

        suffix_len = suffix_pad.shape[1]
        b, prefix_len = prefix_pad.shape

        # 1) suffix 对 prefix 全可见
        prefix_pad_2d = prefix_pad[:, None, :].expand(b, suffix_len, prefix_len)
        suffix_att_2d = make_att_2d_masks(suffix_pad, suffix_att)
        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)

        # 2) position_ids 接在 prefix 有效长度之后
        prefix_offsets = torch.sum(prefix_pad, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad.to(torch.int32), dim=1) - 1

        # 3) 只跑 suffix，prefix 的 K/V 来自 cache
        exp_x = suffix_embs
        for blk, kv in zip(self.blocks, cache):
            _, exp_x, _ = blk(None, exp_x, full_att_2d, position_ids,
                              past_kv=kv, use_cache=True, fill_kv_cache=False)
        exp_x = self.exp_norm(exp_x)
        return self.action_out_proj(exp_x[:, -cfg.chunk_size:])

    # ---------------- 训练前向 ----------------
    def forward(self, images, img_masks, state, lang_tokens, lang_masks, actions,
                noise=None, time=None, loss_type="l1"):
        """返回 per-element loss，形状 (b, chunk_size, max_action_dim)。

        流程严格对应上游 FlowMatching.forward：
            x_t = t*noise + (1-t)*actions
            u_t = noise - actions          ← 目标速度场
            v_t = action_out_proj(expert_out[:, -chunk:])
            loss = |u_t - v_t|
        """
        cfg = self.cfg
        if noise is None:
            noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        if time is None:
            time = self.sample_time(actions.size(0), actions.device)

        t = time[:, None, None]
        x_t = t * noise + (1 - t) * actions      # 直线插值路径
        u_t = noise - actions                     # 该路径上的真实速度

        prefix_embs, prefix_pad, prefix_att = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        suffix_embs, suffix_pad, suffix_att = self.embed_suffix(state, x_t, time)

        _, exp_out = self._joint_forward(prefix_embs, prefix_pad, prefix_att,
                                         suffix_embs, suffix_pad, suffix_att)

        # 只取最后 chunk_size 个 token（丢掉 state token），上游 suffix_out[:, -n_action_steps:]
        suffix_out = exp_out[:, -cfg.chunk_size:]
        v_t = self.action_out_proj(suffix_out)    # (b, 50, 32)

        if loss_type == "l1":
            return F.l1_loss(u_t, v_t, reduction="none")
        return F.mse_loss(u_t, v_t, reduction="none")

    # ---------------- 推理：Euler 积分去噪 ----------------
    @torch.no_grad()
    @torch.no_grad()
    def sample_actions(self, images, img_masks, state, lang_tokens, lang_masks,
                       noise=None, use_cache=True):
        """从纯噪声出发，用 10 步 Euler 积分把动作「流」回来。

        严格对应上游 `sample_actions`（modeling_lingbot_vla.py）：

            # ① prefix 只前向一次，填 KV cache
            prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
            _, past_key_values = self.qwenvl_with_expert.forward(
                attention_mask=prefix_att_2d_masks, position_ids=prefix_position_ids,
                past_key_values=None, inputs_embeds=[prefix_embs, None],
                use_cache=self.config.use_cache, fill_kv_cache=True)

            # ② 循环 10 步 Euler，每步只前向 suffix
            dt = -1.0 / num_steps; x_t = noise; time = 1.0
            while time >= -dt / 2:
                v_t = self.predict_velocity(state, prefix_pad_masks,
                                            past_key_values, x_t, expanded_time)
                x_t += dt * v_t
                time += dt

        【审计修正 P4】原教学版每步都重算整个 prefix（264 token × 10 次），
        与原版推理流程不符。现已改为与原版一致：
          - prefix 编码 + 填 cache：只做 1 次
          - 去噪循环：每步只前向 51 个 suffix token
        设 use_cache=False 可退回旧行为，用于数值对照验证。

        「prefix 只算一次」不影响数学结果（掩码保证 suffix 看不到未来），
        但这是原版推理的核心优化，也是理解部署成本的关键。
        """
        cfg = self.cfg
        b = state.shape[0]
        if noise is None:
            noise = torch.randn((b, cfg.chunk_size, cfg.max_action_dim),
                                device=state.device, dtype=state.dtype)

        prefix_embs, prefix_pad, prefix_att = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks)

        dt = -1.0 / cfg.num_denoise_steps
        x_t = noise
        time = torch.ones(b, device=state.device, dtype=torch.float32)

        if not use_cache:
            # 旧行为：每步完整前向（保留用于对照，不作为默认）
            while time[0] >= -dt / 2:
                suffix_embs, suffix_pad, suffix_att = self.embed_suffix(state, x_t, time)
                _, exp_out = self._joint_forward(prefix_embs, prefix_pad, prefix_att,
                                                 suffix_embs, suffix_pad, suffix_att)
                v_t = self.action_out_proj(exp_out[:, -cfg.chunk_size:])
                x_t = x_t + dt * v_t
                time = time + dt
            return x_t

        # 原版流程：① prefix 填 cache 一次
        cache, prefix_pos = self.build_prefix_cache(prefix_embs, prefix_pad, prefix_att)

        # ② 只前向 suffix 的去噪循环
        while time[0] >= -dt / 2:
            v_t = self.predict_velocity(state, x_t, time, cache, prefix_pad, prefix_pos)
            x_t = x_t + dt * v_t
            time = time + dt
        return x_t


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
