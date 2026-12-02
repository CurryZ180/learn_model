"""TinyVLA2 配置：与上游 LingBot-VLA **v2** 一一对应。

v1 → v2 的关键变化（本文件逐条标注）
====================================

| 项 | v1 | v2 | 影响 |
|---|---|---|---|
| 视觉语言模型 | Qwen2.5-VL-3B | **Qwen3-VL-4B** | 隐层 2048 → **2560** |
| 动作专家 attention | 与 VLM 同（16 头） | **独立配置：32 头** | `action_num_attention_heads: 32` |
| 动作专家 FFN | MLP | **MoE（32 专家 / top-4）** | 稀疏化，容量↑ 算力近似不变 |
| 路由激活 | — | **sigmoid** | `router_activation: "sigmoid"` |
| 时间注入 | 拼进 action token | **AdaRMSNorm（adanorm_time）** | 时间进入每层 LayerNorm |
| 归一化类型 | `bounds_99`（裁剪到±1.5） | **`bounds_99_woclip`（不裁剪）** | 见下 |
| norm_type 形态 | 单个字符串 | **按关节配置的 list** | 每关节可不同 |
| 动作维度 | 32 | **55** | 见下 |
| VLM 因果性 | 双向 | **`vlm_causal: true`** | prefix 也改因果 |
| 损失 | L1_fm | L1_fm（相同） | flow matching 数学不变 |
| 优化器 | adamw | **muon** | |
| 并行 | fsdp2 | fsdp2 + vlm_fsdp | |

**flow matching 的核心数学在 v1/v2 完全一致**（`modeling_lingbot_vla_v2.py:792-794`）：

    time_expanded = time[:, None, None]
    x_t = time_expanded * noise + (1 - time_expanded) * actions
    u_t = noise - actions
    losses = F.l1_loss(u_t, v_t, reduction="none")   # loss_type == "L1_fm"

上面的表格是 v2 真正新增的东西，也是这个教学版要讲的重点。
"""

from dataclasses import dataclass


@dataclass
class TinyVLA2Config:
    # ---------------- 数据维度（与 v2 robotwin 配置一致） ----------------
    image_size: int = 224
    patch_size: int = 14
    temporal_patch_size: int = 2
    vision_in_channels: int = 3
    spatial_merge: int = 2
    num_cameras: int = 3
    tokenizer_max_length: int = 72
    chunk_size: int = 50
    num_denoise_steps: int = 10

    # v2 用 55。它的含义是"跨机器人统一动作空间的最大维度"，
    # robotwin 实际只用到 16（arm 补到 14 + effector 2），其余是 padding。
    # 教学版保留 55 以对齐 shape，但 joint_mask 只点亮真实的 14 维。
    max_state_dim: int = 55
    max_action_dim: int = 55
    padded_dim: int = 16      # arm(补到14) + effector(2)
    real_action_dim: int = 14  # joint_mask 为 True 的数量

    joint_max_dims: tuple = (("arm.position", 14), ("effector.position", 2))
    joint_data_dims: tuple = (("arm.position", 12), ("effector.position", 2))

    # ---------------- attention 头数 ----------------
    # 【审计修正 P3】原 v2 教学版让 VLM=16 头、expert=32 头，并靠把 VLM 线性投影
    # 到 32 头空间来"拼上"。经核对上游源码，这是错的：
    #
    #   modeling_lingbot_vla_v2.py:331-355
    #       q = models[i].layers[layer_idx](hidden_states, compute_kqv=True)  # (B,L,H,D)
    #       query_states = torch.cat(query_states, dim=1)   # dim=1 是序列维
    #   → cat(dim=1) 要求 q 的 dim=2（num_heads）完全相等，否则直接报错：
    #       "Sizes of tensors must match except in dimension 1.
    #        Expected size 16 but got size 32"
    #
    # 上游配置里 action_num_attention_heads=32（configuration_lingbot_vla.py:185），
    # 而 Qwen3-VL-4B 的原生头数在仓库内无法确认（缺 model config 实文件）——证据不足。
    # 因此上游要么本来两边相等，要么另有对齐机制，两种情况教学版原来的做法都不对。
    #
    # 修正方式：强制两边同头数（与 v1 的已验证结构一致），并把 32 头保留为
    # 「若上游确认 VLM 也是 32 头则可整体切换」的可选项。
    vlm_num_heads: int = 16
    vlm_num_kv_heads: int = 2
    # 【第五阶段审计 P17】上游约定 head_dim = hidden // num_heads（VLM 无扩张）。
    # 教学版原来写死 128，导致 vlm_hidden=256 时 q 输出 2048（8x 扩张）。
    vlm_head_dim: int = 16          # = vlm_hidden(256) // vlm_num_heads(16)
    action_num_attention_heads: int = 16   # 必须 == vlm_num_heads（cat(dim=1) 的硬约束）
    action_num_key_value_heads: int = 2
    action_head_dim: int = 16       # 必须 == vlm_head_dim（序列拼接硬约束）

    def __post_init__(self):
        # 硬约束：两路 q 要在序列维拼接，num_heads 与 head_dim 必须一致。
        # 这是上游 cat(dim=1) 的隐含前提，写在这里防止再次配错。
        assert self.vlm_num_heads == self.action_num_attention_heads, (
            f"vlm_num_heads({self.vlm_num_heads}) 必须等于 "
            f"action_num_attention_heads({self.action_num_attention_heads})，"
            "否则无法按上游方式在序列维拼接 q/k/v"
        )
        assert self.vlm_head_dim == self.action_head_dim, (
            f"vlm_head_dim({self.vlm_head_dim}) 必须等于 action_head_dim({self.action_head_dim})"
        )

    # ---------------- v2 关键变化 2：MoE 动作专家 ----------------
    use_moe: bool = True
    token_num_experts: int = 8        # 上游 32，教学版缩小
    token_top_k: int = 4              # 上游 4，保持一致
    token_moe_intermediate_size: int = 128   # 上游 512
    token_shared_intermediate_size: int = 176  # 上游 704
    router_activation: str = "sigmoid"
    routed_scaling_factor: float = 4.0
    norm_topk_prob: bool = True
    use_shared_expert_gate: bool = False

    # ---------------- v2 关键变化 3：adanorm_time ----------------
    adanorm_time: bool = True

    # ---------------- v2 关键变化 4：vlm_causal ----------------
    vlm_causal: bool = True

    # ---------------- v2 关键变化 5：M-RoPE（多模态 3D RoPE）----------------
    # 【第六阶段审计 P19】上游 v2 用 `apply_mrope`
    # （modeling_lingbot_vla_v2.py:275-277）：
    #     position_embeddings = self.qwenvl.model.language_model.rotary_emb(q, position_ids)
    #     apply_rotary_pos_emb(q, k, *position_embeddings)
    # 其中 position_ids 是 **3D**（temporal/height/width 三通道，见
    # _build_full_position_ids 里 suffix_position_ids.unsqueeze(0).expand(3,-1,-1)），
    # 由 Qwen3-VL 的 get_rope_index 生成。这就是 Qwen-VL 系列的 M-RoPE。
    # 教学版此前用普通 1D RoPE，属机制缺失。
    #
    # mrope_section：沿 head_dim 把频段切成 3 段，第 i 段用第 i%3 个位置通道。
    #   上游 Qwen2.5-VL 公开配置为 [16,24,24]（和为 head_dim/2 = 64，head_dim=128）。
    #   ⚠️ 证据不足：Qwen3-VL-4B 的确切 section 值需 transformers 4.57.3 的
    #   qwen3_vl 源码确认，本机为 4.51.3 无法读取。这里**保留同一比例**
    #   16:24:24 并按本教学版 head_dim(16)/2=8 缩放到 (2,3,3)。
    #   若日后确认具体值，只需改这一项。
    mrope_section: tuple = (2, 3, 3)   # 和 = head_dim/2 = 8
    use_mrope: bool = True

    # ---------------- 模型容量（可缩放） ----------------
    vlm_hidden: int = 256
    vlm_layers: int = 2
    vlm_ffn: int = 512
    expert_hidden: int = 192
    expert_layers: int = 2
    vision_hidden: int = 128
    vision_layers: int = 2
    # 【第五阶段审计 P16】上游 vision: head_dim = dim // num_heads 且 qkv = Linear(dim, dim*3)
    vision_num_heads: int = 4
    vocab_size: int = 4096
    rms_norm_eps: float = 1e-6

    # ---------------- 训练超参 ----------------
    batch_size: int = 4
    lr: float = 1e-3
    max_steps: int = 200
    seed: int = 0
    time_alpha: float = 1.5
    time_beta: float = 1.0
    router_z_loss_coeff: float = 1e-4
    sequence_wise_loss_coeff: float = 1e-3

    # -------- 派生维度 --------
    @property
    def vision_head_dim(self) -> int:
        """上游 vision attention 满足 head_dim = dim // num_heads。
        （第五阶段审计 P16）
        """
        return self.vision_hidden // self.vision_num_heads

    @property
    def patches_per_side(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.patches_per_side ** 2

    @property
    def patch_flat_dim(self) -> int:
        """3 * 2 * 14 * 14 = 1176，与 v1 相同（Qwen3-VL 的 patch 布局未变）。"""
        return (self.vision_in_channels * self.temporal_patch_size
                * self.patch_size * self.patch_size)

    @property
    def tokens_per_camera(self) -> int:
        return self.num_patches // (self.spatial_merge ** 2)

    @property
    def num_image_tokens(self) -> int:
        return self.num_cameras * self.tokens_per_camera

    @property
    def prefix_len(self) -> int:
        return self.num_image_tokens + self.tokenizer_max_length

    @property
    def suffix_len(self) -> int:
        return 1 + self.chunk_size

    @property
    def total_seq_len(self) -> int:
        return self.prefix_len + self.suffix_len

    @property
    def joint_layout(self) -> list:
        """各关节在拼接向量中的 (起始位置, 真实维度)，用于构造 joint_mask。

        robotwin → [(0, 12), (14, 2)]，与 v1 相同。
        """
        layout, start = [], 0
        data = dict(self.joint_data_dims)
        for name, maxd in self.joint_max_dims:
            layout.append((start, data[name]))
            start += maxd
        return layout


# 上游 v2 的真实宽度/深度（Qwen3-VL-4B + 32 头 expert），仅用于 shape 对照
MATCH_DIMS_V2 = dict(
    vlm_hidden=2560,
    vlm_layers=36,
    vlm_ffn=11008,
    expert_hidden=768,
    expert_layers=36,
    vision_hidden=1280,
    vision_layers=24,
    vocab_size=151936,
)


def build_config(preset: str = "tiny") -> TinyVLA2Config:
    if preset == "match_dims":
        return TinyVLA2Config(**MATCH_DIMS_V2)
    if preset == "tiny":
        return TinyVLA2Config()
    raise ValueError(f"未知预设: {preset}，可选 tiny / match_dims")


def limit_threads(n: int = 8) -> None:
    """限制 torch 线程数，避免 CPU 过度订阅（见 v1 README 坑 5）。"""
    import torch
    torch.set_num_threads(n)
