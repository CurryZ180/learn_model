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
| max_state_dim | 32 | `max_state_dim` 默认 32 |
| max_action_dim | 32 | `max_action_dim` 默认 32 |
| 真实 action 维度 | 14 (arm12+effector2) | `configs/robot_configs/robotwin.yaml` |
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
    spatial_merge: int = 2
    num_cameras: int = 3
    tokenizer_max_length: int = 72
    chunk_size: int = 50          # n_action_steps
    max_state_dim: int = 32
    max_action_dim: int = 32
    real_action_dim: int = 14     # arm 12 + effector 2
    num_denoise_steps: int = 10   # 推理时 Euler 积分步数

    # ---------------- attention 结构（决定双流能否拼接） ----------------
    num_heads: int = 16
    num_kv_heads: int = 2
    head_dim: int = 128
    # VLM 与 expert 必须同为 16×128，才能把两路序列拼在一起做联合注意力

    # ---------------- 模型容量（可缩放） ----------------
    vlm_hidden: int = 256
    vlm_layers: int = 2
    vlm_ffn: int = 512
    expert_hidden: int = 192      # 上游叫 proj_width 的来源
    expert_layers: int = 2
    expert_ffn: int = 384
    vision_hidden: int = 128
    vision_layers: int = 2
    vocab_size: int = 4096
    rms_norm_eps: float = 1e-6

    # ---------------- 训练超参 ----------------
    batch_size: int = 4
    lr: float = 1e-3
    max_steps: int = 200
    seed: int = 0
    time_alpha: float = 1.5       # sample_beta(1.5, 1.0)
    time_beta: float = 1.0
    # time 编码在 [action, time] 拼接中的缩放系数。
    # 上游宽度大（proj_width=768）时天然没问题；tiny 版必须压小，
    # 否则 time（逐位置恒定）会盖掉 action 的逐位置信息，见 model.embed_suffix 注释。
    time_emb_scale: float = 0.1

    @property
    def proj_width(self) -> str:
        return "expert_hidden"

    # -------- 派生维度（自动算出，用于 shape 自检） --------
    @property
    def patches_per_side(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.patches_per_side ** 2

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
