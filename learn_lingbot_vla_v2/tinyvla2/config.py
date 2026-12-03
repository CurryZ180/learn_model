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
| 归一化类型 | `bounds_99`（**不裁剪**） | **`bounds_99_woclip`（不裁剪）** | v2 的 `bounds_99` 才裁剪，见下 |
| norm_type 形态 | 单个字符串 | **按关节配置的 list** | 每关节可不同 |
| 动作维度 | 75 | **55** | 见下 |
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
    # 【第七阶段审计 P20】Qwen3-VL-4B 的 vision patch_size 是 16（不是 Qwen2.5 的 14）
    # 来源: Qwen/Qwen3-VL-4B-Instruct config.json  vision_config.patch_size=16
    # => 224/16=14 -> 196 patch -> merge 2 -> 49 token/cam -> 147 image token
    patch_size: int = 16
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
    # 【第十阶段修复 P0-3】上游 v2 robotwin.yaml:15-18 的 joints 是**三段**：
    #     arm.position:14 + end.position:14 + effector.position:2 = 30
    # 而 end.position 在 norm_stats 里不存在（robotwin.json 只有 4 个 key），
    # 上游 pad_and_concat 会为它生成 14 维全零占位 + mask False
    # （实测：joint_mask True = [0..11, 28, 29]，effector 落在 [28:30]）。
    # 之前教学版只声明 arm+effector（16 维），effector 落在 [14:16]，与上游布局不符。
    padded_dim: int = 30      # arm(14) + end 占位(14) + effector(2)
    real_action_dim: int = 14  # joint_mask 为 True 的数量（arm 12 + effector 2）

    joint_max_dims: tuple = (("arm.position", 14), ("end.position", 14),
                             ("effector.position", 2))
    # end.position 没有真实数据 → data_dim=0，只占位、mask 全 False
    joint_data_dims: tuple = (("arm.position", 12), ("end.position", 0),
                              ("effector.position", 2))

    # ---------------- attention 头数（已由真实 config 确认） ----------------
    # 【第七阶段审计 P20】用 Qwen/Qwen3-VL-4B-Instruct/config.json 与
    # LingBot-VLA v2 的 expert 默认值核实，先前两轮的假设需要修正：
    #
    #   Qwen3-VL-4B text_config: hidden_size=2560, num_attention_heads=32,
    #                            num_key_value_heads=8, head_dim=128
    #       => q_proj 输出 = 32*128 = 4096 = 1.60 x hidden（**有扩张**）
    #   LingBot-VLA v2 expert: expert_hidden_size=768, action_num_attention_heads=32,
    #                          action_num_key_value_heads=8, action_head_dim=128
    #       => q_proj 输出 = 32*128 = 4096 = 5.33 x hidden
    #
    # 关键结论：
    #   1) VLM 与 expert **都是 32 头**（所以上游 cat(dim=1) 天然成立）；
    #      第五阶段 P3 把 action heads 从 32 改成 16 是**错的**，这里改回 32。
    #   2) VLM 的 head_dim=128 是**显式配置**，且相对 hidden 有 1.60x 扩张，
    #      不是「head_dim = hidden/heads」。第五阶段 P17 的「无扩张」假设也**是错的**。
    #   3) 为在缩小 hidden 的同时保持同一比例，取
    #      vlm_hidden=640 (=2560/4), head_dim=32 (=640*128/2560)，扩张仍为 1.60x。
    #      expert_hidden=192 (=768*640/2560)，扩张仍为 5.33x。
    vlm_num_heads: int = 32
    vlm_num_kv_heads: int = 8          # 上游 8，GQA 4:1
    vlm_head_dim: int = 32             # = vlm_hidden(640) * 128/2560，扩张 1.60x
    action_num_attention_heads: int = 32   # 必须 == vlm_num_heads（cat(dim=1) 硬约束）
    action_num_key_value_heads: int = 8
    action_head_dim: int = 32          # 必须 == vlm_head_dim（序列拼接硬约束）

    # Qwen3-VL 的 attention_bias=False（q/k/v/o 均无 bias）；
    # 而 expert 走 Qwen2，Qwen2Attention 里 q/k/v 硬编码 bias=True。
    vlm_attn_bias: bool = False
    expert_attn_bias: bool = True

    def __post_init__(self):
        assert self.vlm_num_heads == self.action_num_attention_heads, (
            f"vlm_num_heads({self.vlm_num_heads}) 必须等于 "
            f"action_num_attention_heads({self.action_num_attention_heads})，"
            "否则无法按上游方式在序列维拼接 q/k/v"
        )
        assert self.vlm_head_dim == self.action_head_dim, (
            f"vlm_head_dim({self.vlm_head_dim}) 必须等于 action_head_dim({self.action_head_dim})"
        )
        # M-RoPE 的 section 之和必须等于 head_dim/2（interleaved 实现要求）
        assert sum(self.mrope_section) == self.vlm_head_dim // 2, (
            f"mrope_section {self.mrope_section} 之和 {sum(self.mrope_section)} "
            f"必须等于 vlm_head_dim/2 = {self.vlm_head_dim // 2}"
        )

    # ---------------- v2 关键变化 2：MoE 动作专家 ----------------
    use_moe: bool = True
    token_num_experts: int = 8        # 上游 32，教学版缩小
    token_top_k: int = 4              # 上游 4，保持一致
    # 比例对齐上游：512/768 = 0.667 -> 192*0.667 = 128；704/768 = 0.917 -> 176
    token_moe_intermediate_size: int = 128      # 上游 512
    token_shared_intermediate_size: int = 176   # 上游 704
    router_activation: str = "sigmoid"
    routed_scaling_factor: float = 4.0
    norm_topk_prob: bool = True
    use_shared_expert_gate: bool = False

    # ---------------- v2 关键变化 3：adanorm_time ----------------
    # 【第十一阶段修复 P0-2】上游 `final_norm_adanorm` 默认 False
    #   configuration_lingbot_vla.py:40；robotwin.yaml 未覆盖。
    # replace_lnorm_with_adanorm 在 False 时只替换 Qwen2RMSNorm 层内 norm，
    # 最终的 FixQwen2RMSNorm **保持普通 RMSNorm**（不带 time cond）。
    adanorm_time: bool = True
    final_norm_adanorm: bool = False

    # ---------------- v2 关键变化 4：vlm_causal ----------------
    vlm_causal: bool = True

    # ---------------- v2 关键变化 4b：vision boundary tokens ----------------
    # 【第八阶段修复 P0】LingbotVLAV2Config 默认开启
    #   configuration_lingbot_vla.py:191  kwargs.setdefault("qwen3vl_use_vision_boundaries", True)
    #   modeling_lingbot_vla_v2.py:543-562 每张图前后各插 1 个 vision_start/vision_end token
    #       img_chunks = cat([start_emb, img_emb, end_emb], dim=2)
    #       image_token_len = num_patch + 2
    # robotwin yaml 未覆盖 -> 默认 True 生效。
    # 因此上游真实每相机 token = 49 + 2 = 51，prefix = 3*51 + 72 = 225，total = 276。
    # 之前教学版漏算这 6 个 token（219/270），属数据维度偏差。
    vision_boundaries: bool = True
    # 【第九阶段修复 P9-1】boundary token 必须用**独立保留区**的 id。
    # 之前写死 1/2，但 SimpleTokenizer 里 BOS=1、普通字符映射到 [2, vocab)，
    # 导致 vision_start 与 BOS 撞车、vision_end 与某个字符撞车 ——
    # 同一个 embedding 既当"图像开始标记"又当"文本词"，语义混淆。
    # 现在保留词表最后 2 个槽位，并让 tokenizer 不再产生这两个 id。
    vision_start_token_id: int = -2    # 运行时解析为 vocab_size-2
    vision_end_token_id: int = -1      # 运行时解析为 vocab_size-1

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
    # 【第七阶段审计 P20】已由真实源码确认（transformers v4.57.3 的
    # modeling_qwen3_vl.py 与 Qwen3-VL-4B config.json）：
    #   rope_scaling = {"mrope_interleaved": true, "mrope_section": [24,20,20]}
    #   rope_theta   = 5000000
    # 且 Qwen3-VL 用的是 **interleaved** 版本（不是 Qwen2-VL 的 chunked）：
    #   freqs_t = freqs[0]
    #   for dim, offset in ((1,2)):
    #       idx = slice(offset, mrope_section[dim]*3, 3)
    #       freqs_t[..., idx] = freqs[dim, ..., idx]
    # 本教学版 head_dim=32 => head_dim/2=16，按 24:20:20 缩放为 (6,5,5)（和=16）。
    mrope_section: tuple = (6, 5, 5)   # = [24,20,20] * 16/64
    rope_theta: float = 5_000_000.0    # 上游 5000000
    use_mrope: bool = True
    # 注：【第八阶段】删除了 mrope_interleaved 配置项 —— 它声明后无任何代码读取，
    # Qwen3-VL 固定用 interleaved，留一个无效开关只会误导（见 AUDIT8 §2【P6】）。

    # ---------------- 模型容量（可缩放） ----------------
    # 比例严格对齐上游（第七阶段 P20）：
    #   vlm_hidden      640  = 2560/4
    #   vlm_ffn        2432  = 640 * 9728/2560   (3.80x)
    #   expert_hidden   192  = 768 * 640/2560    (相对 vlm 0.30x)
    #   expert_ffn      688  = 192 * 2752/768    (3.58x)
    #   vision_hidden   128  = 1024/8
    #   vision mlp      512  = 128 * 4           (上游 4096/1024 = 4x)
    vlm_hidden: int = 640
    vlm_layers: int = 2
    vlm_ffn: int = 2432
    expert_hidden: int = 192
    expert_layers: int = 2
    expert_ffn: int = 688
    vision_hidden: int = 128
    vision_layers: int = 2
    # Qwen3-VL vision: hidden 1024, num_heads 16 -> head_dim 64（比例 1/16）
    # 教学版 128/16 = 8，比例一致；qkv = Linear(dim, dim*3)
    vision_num_heads: int = 16
    # 学习式位置嵌入：num_position_embeddings=2304 -> 48x48 网格（双线性插值）
    num_position_embeddings: int = 2304
    vocab_size: int = 4096
    rms_norm_eps: float = 1e-6

    # ---------------- 训练超参 ----------------
    batch_size: int = 4
    # 【第七阶段审计 P23】上游 muon lr=1e-4（robotwin.yaml），lr_min=5e-5
    lr: float = 1e-4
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
        """3 * 2 * 16 * 16 = 1536（Qwen3-VL patch_size=16；v1 才是 1176）。"""
        return (self.vision_in_channels * self.temporal_patch_size
                * self.patch_size * self.patch_size)

    @property
    def tokens_per_camera(self) -> int:
        return self.num_patches // (self.spatial_merge ** 2)

    @property
    def vision_start_id(self) -> int:
        """boundary token 的实际 id（词表末尾保留区，避免与 BOS/字符冲突）。"""
        return self.vocab_size - 2 if self.vision_start_token_id < 0 else self.vision_start_token_id

    @property
    def vision_end_id(self) -> int:
        return self.vocab_size - 1 if self.vision_end_token_id < 0 else self.vision_end_token_id

    @property
    def tokens_per_camera_total(self) -> int:
        """每相机实际占用的 token 数（含 boundary tokens）。"""
        return self.tokens_per_camera + (2 if self.vision_boundaries else 0)

    @property
    def num_image_tokens(self) -> int:
        """视觉部分总 token 数（含 boundary）。"""
        return self.num_cameras * self.tokens_per_camera_total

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

        robotwin → [(0, 12), (14, 0), (28, 2)]（end.position 只占位、无真实数据）。
        """
        layout, start = [], 0
        data = dict(self.joint_data_dims)
        for name, maxd in self.joint_max_dims:
            layout.append((start, data[name]))
            start += maxd
        return layout


# 上游 v2 的真实宽度/深度（Qwen3-VL-4B + 32 头 expert），仅用于 shape 对照
# 【第八阶段修复 P4】之前这里混用了 v1/Qwen2.5-VL 的数值：
#   vlm_ffn 11008（Qwen2.5-VL）应 9728（Qwen3-VL-4B text_config.intermediate_size）
#   vision_hidden 1280（Qwen2.5-VL）应 1024（Qwen3-VL-4B vision_config.hidden_size）
#   且缺 expert_ffn / head 维度，导致 match_dims 下 expert q 输出只有 256（应 4096）。
MATCH_DIMS_V2 = dict(
    vlm_hidden=2560,            # Qwen3-VL-4B text_config.hidden_size
    vlm_layers=36,
    vlm_ffn=9728,               # Qwen3-VL-4B text_config.intermediate_size
    expert_hidden=768,          # LingbotVLAV2Config.expert_hidden_size
    expert_layers=36,
    expert_ffn=2752,            # LingbotVLAV2Config.expert_intermediate_size
    vision_hidden=1024,         # Qwen3-VL-4B vision_config.hidden_size
    vision_layers=24,           # Qwen3-VL-4B vision_config.depth
    vocab_size=151936,
    vlm_head_dim=128,           # Qwen3-VL-4B text_config.head_dim
    action_head_dim=128,        # LingbotVLAV2Config.action_head_dim
    vision_num_heads=16,        # Qwen3-VL-4B vision_config.num_heads
    rope_theta=5_000_000.0,
    mrope_section=(24, 20, 20), # Qwen3-VL-4B rope_scaling.mrope_section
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
