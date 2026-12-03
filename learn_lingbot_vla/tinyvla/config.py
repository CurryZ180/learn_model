"""TinyVLA 配置：所有维度参数与上游 LingBot-VLA 一一对应。

设计原则
--------
**数据维度完全一致**，**模型容量可缩放**：

- 数据侧（图像尺寸 / patch / 相机数 / 语言长度 / chunk / state·action 维度）
  与上游 `configs/vla/robotwin_load20000h.yaml` 完全相同 —— 这是"数据维度一样"。
- 模型侧提供两个预设：
    * ``tiny``      : CPU 上几十秒能跑完一轮，用于学习流程（默认）
    * ``match_dims``: 与上游 checkpoint 完全相同的宽度/深度，只用于核对 shape

上游维度出处（v1 仓库）
------------------------
| 项 | 值 | 出处 |
|---|---|---|
| 图像尺寸 | 224×224 | `resize_imgs_with_padding` 默认 `[224,224]` |
| patch | 14 | `vision_config.patch_size` |
| spatial_merge | 2 | `vision_config.spatial_merge_size` |
| 相机数 | 3 | `camera_top / wrist_left / wrist_right` |
| 视觉 token | 256 patch → 64/相机 | 224/14=16, 16²=256, 256/4=64 |
| 语言长度 | 72 | `tokenizer_max_length` |
| chunk_size | 50 | `chunk_size` 默认 50 |
| max_state_dim | 75 | `robotwin_load20000h.yaml:33`（非 argument 默认值 32） |
| max_action_dim | 75 | `robotwin_load20000h.yaml:32`（非 argument 默认值 32） |
| 关节声明维度 | arm.position:14, effector.position:2 | `configs/vla/robotwin_load20000h.yaml` joints |
| 数据实际维度 | arm 12, effector 2 | `assets/norm_stats/robotwin_50.json` |
| 拼接后向量长度 | 16 | `pad_and_concat`: arm 补到 14 + effector 2 = 14+2 |
| **joint_mask 为 True 的维度** | **14** | 只有真实数据位是 True；arm 的 [12:14] pad 位是 False |
| 去噪步数 | 10 | `num_steps` 默认 10 |
| head_dim | 128 | `qwenvl/qwen_expert` 默认 head_dim |
| num_heads | 16 | 同上 |
| num_kv_heads | 2 | 同上（GQA） |
"""

from dataclasses import dataclass


@dataclass
class TinyVLAConfig:
    # ---------------- 数据维度（与上游完全一致，不要改） ----------------
    image_size: int = 224
    patch_size: int = 14
    temporal_patch_size: int = 2   # Qwen2.5-VL 的 Conv3d 时间维
    vision_in_channels: int = 3
    spatial_merge: int = 2
    num_cameras: int = 3
    tokenizer_max_length: int = 72
    chunk_size: int = 50          # n_action_steps
    # 【第十阶段修复 P0-1】之前写 32，那是 arguments.py 的 **argument 默认值**；
    # 而 robotwin 实际使用的 configs/vla/robotwin_load20000h.yaml:32-33 覆盖为 **75**，
    # Training_Config.md:37-38/111-112 也写 75，全部 4 个 v1 配置都是 75。
    # models/auto.py:94-96 把 yaml 的值赋给 config，modeling_lingbot_vla.py:1472/1475
    # 用它构造 state_proj / action_out_proj。故上游实际是 75 维。
    max_state_dim: int = 75
    max_action_dim: int = 75
    # 拼接后的向量长度 = arm(补到14) + effector(2) = 16（再 pad 到 max_action_dim=75）
    # 注意区分两件事：
    #   padded_dim = 16  → state/actions 张量的前 16 维是"有内容的"（含 pad 零）
    #   real_dim   = 14  → joint_mask 为 True 的维度数（真正参与 loss 的）
    padded_dim: int = 16
    real_action_dim: int = 14

    # robotwin 的关节布局：joints 声明最大维 vs 数据实际维
    # arm.position: 声明 14, 实际 12 -> 占 [0:14]，其中 [12:14] 为 padding
    # effector.position: 声明 2, 实际 2  -> 占 [14:16]
    joint_max_dims: tuple = (("arm.position", 14), ("effector.position", 2))
    joint_data_dims: tuple = (("arm.position", 12), ("effector.position", 2))
    num_denoise_steps: int = 10   # 推理时 Euler 积分步数

    # ---------------- attention 结构（决定双流能否拼接） ----------------
    num_heads: int = 16
    num_kv_heads: int = 2
    # 【第五阶段审计 P17】上游约定 head_dim = hidden // num_heads：
    #   VLM: 2048/16 = 128 -> q_proj 输出 2048 == hidden（**无扩张**）
    #   Expert: 显式 head_dim=128 -> q_proj 输出 2048（相对 768 有 2.67x 扩张）
    # 教学版原来写死 head_dim=128，导致 vlm_hidden=256 时 q 输出 2048（8x 扩张），
    # 与上游"VLM 无扩张"的结构不符。现改为 head_dim = vlm_hidden // num_heads。
    head_dim: int = 16          # = vlm_hidden(256) // num_heads(16)
    # 【第七阶段审计 P21】上游 Qwen2.5-VL-3B vision_config.num_heads = 16，
    # head_dim = 1280/16 = 80；教学版 hidden 缩到 128，保持 head 数 16
    # -> head_dim = 128/16 = 8（比例 1/16 与上游一致）。
    vision_num_heads: int = 16
    # 上游 vision intermediate_size=3420 / hidden=1280 = 2.672x
    # 教学版 128*2.672 = 342
    vision_mlp_intermediate: int = 342
    # 【第七阶段审计 P22】Qwen2.5-VL vision 采用 window + full 混合注意力：
    #   vision_config: window_size=112, fullatt_block_indexes=[7,15,23,31], depth=32
    #   即：除第 7/15/23/31 层用全局注意力外，其余层用 112px 窗口注意力。
    # 窗口覆盖 112/14 = 8 个 patch；教学版 16 patch/边 -> 每边 2 个窗口，共 4 个。
    # 教学版只有 2 层且 0/1 都不在 fullatt 列表里 -> 两层都用窗口注意力（与上游一致）。
    vision_window_size: int = 112
    vision_fullatt_block_indexes: tuple = (7, 15, 23, 31)

    # ---------------- 模型容量（可缩放） ----------------
    # 【第七阶段审计 P21】内部宽度比例严格对齐上游 Qwen2.5-VL-3B / LingBot-VLA v1：
    #   vlm_hidden  256  = 2048/8
    #   vlm_ffn    1376  = 256 * 11008/2048   (5.375x)
    #   expert_hidden 96 = 256 * 768/2048     (0.375x)
    #   expert_ffn   344 = 96  * 2752/768     (3.583x)
    # 关键：expert q_proj 输出必须 = num_heads*head_dim = 256，
    #       上游 768->2048 是 2.67x；教学版 96->256 也是 2.67x ✓ 比例精确一致
    vlm_hidden: int = 256
    vlm_layers: int = 2
    vlm_ffn: int = 1376
    expert_hidden: int = 96       # 上游 768；0.375x 比例与上游一致
    expert_layers: int = 2
    expert_ffn: int = 344
    vision_hidden: int = 128
    vision_layers: int = 2
    vocab_size: int = 4096
    rms_norm_eps: float = 1e-6

    # ---------------- 训练超参 ----------------
    batch_size: int = 4
    # 【第八阶段修复】上游 robotwin_load20000h.yaml:34 lr: 1.0e-4，constant 调度
    lr: float = 1e-4
    max_steps: int = 600   # 上游 lr 更小，教学版用更多步数换取可见收敛
    seed: int = 0
    time_alpha: float = 1.5       # sample_beta(1.5, 1.0)
    time_beta: float = 1.0

    @property
    def proj_width(self) -> int:
        """上游 `proj_width = qwen_expert_config.hidden_size`（expert 宽度）。"""
        return self.expert_hidden

    # -------- 派生维度（自动算出，用于 shape 自检） --------
    @property
    def vision_head_dim(self) -> int:
        """【第五阶段审计 P16】上游 vision attention 满足
            head_dim = dim // num_heads
            qkv    = Linear(dim, dim*3)     -> num_heads*head_dim == dim
        因此这里由 vision_hidden 与 vision_num_heads 推出，不能独立设定。
        """
        return self.vision_hidden // self.vision_num_heads

    @property
    def patches_per_side(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.patches_per_side ** 2

    @property
    def joint_layout(self) -> list:
        """每个关节在拼接向量中的 (起始位置, 真实维度)，用于构造 joint_mask。

        上游构造方式（pad_and_concat）：
            action_joints_pad.append(F.pad(torch.ones(真实维), (0, pad_len)))
        所以关节内部为对齐 joints_max_dim 补的零，在 joint_mask 里也是 False。
        robotwin → [(0, 12), (14, 2)]，前 16 位为
            [T×12, F×2, T×2, F×14]  (再向后是 max_action_dim=75 的 padding)
        """
        layout, start = [], 0
        data_dims = dict(self.joint_data_dims)
        for name, maxd in self.joint_max_dims:
            layout.append((start, data_dims[name]))
            start += maxd
        return layout

    @property
    def patch_flat_dim(self) -> int:
        """每个 patch 展平后的维度 = in_ch * temporal_patch * patch * patch。

        上游：3 * 2 * 14 * 14 = 1176。这是 image_processor 输出的最后一维。
        """
        return (self.vision_in_channels * self.temporal_patch_size
                * self.patch_size * self.patch_size)

    @property
    def tokens_per_camera(self) -> int:
        """每张图经过 spatial merge 后的 token 数：上游 224/14 → 16²=256 → /4 = 64。"""
        return self.num_patches // (self.spatial_merge ** 2)

    @property
    def num_image_tokens(self) -> int:
        return self.num_cameras * self.tokens_per_camera

    @property
    def prefix_len(self) -> int:
        """prefix = 视觉 token + 语言 token（上游 192 + 72 = 264）。"""
        return self.num_image_tokens + self.tokenizer_max_length

    @property
    def suffix_len(self) -> int:
        """suffix = 1 个 state token + chunk_size 个 action token（上游 51）。"""
        return 1 + self.chunk_size

    @property
    def total_seq_len(self) -> int:
        return self.prefix_len + self.suffix_len


# 上游 LingBot-VLA-4B 的真实宽度/深度，用于 shape 对照（CPU 上不训练）
# 【第八阶段修复 P4】补上 head_dim=128 与 vision_mlp_intermediate。
# 之前漏了 head_dim，导致 match_dims 预设下 head_dim 仍是 tiny 的 16，
# q_proj 输出只有 256（应 2048），"与上游相同的 shape 对照"名不副实。
MATCH_DIMS = dict(
    vlm_hidden=2048,
    vlm_layers=36,
    vlm_ffn=11008,
    expert_hidden=768,
    expert_layers=36,
    expert_ffn=2752,
    vision_hidden=1280,
    vision_layers=32,
    vocab_size=151936,
    head_dim=128,               # = 2048/16（上游 q_proj 输出 2048 == hidden）
    vision_mlp_intermediate=3420,   # 上游 vision intermediate_size
)


def build_config(preset: str = "tiny") -> TinyVLAConfig:
    if preset == "match_dims":
        return TinyVLAConfig(**MATCH_DIMS)
    if preset == "tiny":
        return TinyVLAConfig()
    raise ValueError(f"未知预设: {preset}，可选 tiny / match_dims")


def limit_threads(n: int = 8) -> None:
    """限制 torch 线程数，避免 CPU 过度订阅。

    实测：20 核机器上 torch 默认开 14 线程，多个任务并行时
    load average 冲到 29，单步时间从 0.9s 劣化到 6s。
    显式限制到 n 线程能显著改善。
    """
    import torch
    torch.set_num_threads(n)
