"""TinyVLA 数据流水线：复刻上游「LeRobot 数据集 → 模型输入」的完整链路。

上游链路（`lingbotvla/data/vla_data/`）
----------------------------------------
    LeRobotDataset (parquet + 视频)
        ↓ __getitem__ 取 chunk_size 帧动作（delta_timestamps）
    FeatureTransform.apply()
        ↓ 1) convert_features  原始键名 → 统一键名（robotwin.yaml 那套映射）
        ↓ 2) 可选 action -= state
        ↓ 3) Normalizer.normalize   bounds_99 / meanstd / minmax
        ↓ 4) pad_and_concat  按 joint 补到各关节最大维，拼成统一向量
        ↓ 5) prepare_state / prepare_action  补到 max_state_dim / max_action_dim
        ↓ 6) prepare_images   resize+pad 到 224×224
        ↓ 7) prepare_language tokenize 到 tokenizer_max_length
    返回 dict: images / img_masks / state / lang_tokens / lang_masks / actions / joint_mask

本文件用**合成机器人数据**替代 LeRobot 视频解码，但**每一步的张量维度与上游完全一致**，
且归一化数学（bounds_99 → [-1,1]）逐字复刻，方便你在 CPU 上理解全流程。
"""

from __future__ import annotations

import zlib

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .config import TinyVLAConfig


# ==========================================================================
# 1) 归一化：与上游 transform.py 的 Normalizer 数学一致
# ==========================================================================
class Normalizer:
    """复刻上游 `lingbotvla/data/vla_data/transform.py::Normalizer`。

    上游支持四种 norm_type，robotwin 数据用 ``bounds_99``：
        normalized = (x - q01) / (q99 - q01) * 2 - 1     → 落在 [-1, 1]
    real 数据用 ``meanstd``：
        normalized = (x - mean) / (std + 1e-6)
    """

    def __init__(self, norm_stats: dict, norm_type: str = "bounds_99"):
        self.norm_stats = norm_stats
        self.norm_type = norm_type

    def normalize(self, value: np.ndarray, key: str) -> np.ndarray:
        if key not in self.norm_stats:
            return value
        s = self.norm_stats[key]
        if self.norm_type == "bounds_99":
            low, high = np.asarray(s["q01"]), np.asarray(s["q99"])
            return (value - low) / (high - low + 1e-6) * 2.0 - 1.0
        if self.norm_type == "meanstd":
            mean, std = np.asarray(s["mean"]), np.asarray(s["std"])
            return (value - mean) / (std + 1e-6)
        if self.norm_type == "minmax":
            lo, hi = np.asarray(s["min"]), np.asarray(s["max"])
            return (value - lo) / (hi - lo + 1e-6) * 2 - 1
        return value

    def unnormalize(self, value: np.ndarray, key: str) -> np.ndarray:
        """反归一化，用于把模型输出转回真实动作空间（评估/部署时必需）。"""
        if key not in self.norm_stats:
            return value
        s = self.norm_stats[key]
        if self.norm_type == "bounds_99":
            low, high = np.asarray(s["q01"]), np.asarray(s["q99"])
            return ((value + 1.0) / 2.0) * (high - low + 1e-6) + low
        if self.norm_type == "meanstd":
            mean, std = np.asarray(s["mean"]), np.asarray(s["std"])
            return value * (std + 1e-6) + mean
        if self.norm_type == "minmax":
            lo, hi = np.asarray(s["min"]), np.asarray(s["max"])
            return (value + 1) / 2.0 * (hi - lo + 1e-6) + lo
        return value


def _hist_quantile(x: np.ndarray, q: float, num_bins: int = 5000) -> list:
    """直方图分位数，逐行对应上游 `lingbotvla/utils/normalize.py:139-150`。

    【第十阶段修复 P2】上游不是用 `np.quantile` 的精确分位数，而是：
        1) 每维在 [min-1e-10, max+1e-10] 上建 5000 个 bin
        2) 统计直方图，cumsum
        3) searchsorted(cumsum, q*N) 取 bin 左边界
    教学版之前用精确分位数，数值略有偏差。这里改为与上游同一算法。
    """
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    n, d = x.shape
    lo = x.min(axis=0) - 1e-10
    hi = x.max(axis=0) + 1e-10
    out = []
    for i in range(d):
        edges = np.linspace(lo[i], hi[i], num_bins + 1)
        hist, _ = np.histogram(x[:, i], bins=edges)
        cumsum = np.cumsum(hist)
        idx = int(np.searchsorted(cumsum, q * n))
        idx = min(idx, num_bins)
        out.append(float(edges[idx]))
    return out


def compute_norm_stats(actions: np.ndarray, states: np.ndarray) -> dict:
    """生成与上游 norm_stats json 同结构的统计量。

    上游 `scripts/compute_norm.py` 输出的字段：mean/std/q01/q99/q02/q98/min/max。
    robotwin 用的是双机械臂，arm 维 12（左右各 6），effector 维 2（左右各 1）。
    """
    def _stats(x: np.ndarray) -> dict:
        return {
            "mean": x.mean(axis=0).tolist(),
            "std": x.std(axis=0).tolist(),
            "q01": _hist_quantile(x, 0.01),
            "q99": _hist_quantile(x, 0.99),
            "q02": _hist_quantile(x, 0.02),
            "q98": _hist_quantile(x, 0.98),
            "min": x.min(axis=0).tolist(),
            "max": x.max(axis=0).tolist(),
        }

    # 【第八阶段修复 P0】earlier 版本这里取 [12:14]，但那是 arm 的 padding 列（恒 0），
    # 真实 effector 在 [14:16]。取错列会导致归一化把恒定 0 映射成常数 -1，
    # 模型学到的"夹爪"通道是死值。见 AUDIT8 报告 §1【v1-A】。
    return {
        "action.arm.position": _stats(actions[:, :12]),
        "action.effector.position": _stats(actions[:, 14:16]),
        "observation.state.arm.position": _stats(states[:, :12]),
        "observation.state.effector.position": _stats(states[:, 14:16]),
    }


# ==========================================================================
# 2) 图像预处理：与上游 prepare_images 一致
# ==========================================================================
def resize_with_pad(img: torch.Tensor, height: int, width: int, pad_value: float = 0.0) -> torch.Tensor:
    """等比缩放 + 左上补边，复刻上游 `resize_with_pad_item` 的几何行为。

    上游用 ``F.pad(..., (pad_w, 0, pad_h, 0))``，即把内容推到**右下角**，
    左上补 pad_value。这里保持一致。
    """
    c, cur_h, cur_w = img.shape
    ratio = max(cur_w / width, cur_h / height)
    new_h, new_w = int(cur_h / ratio), int(cur_w / ratio)
    img = F.interpolate(img.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False).squeeze(0)

    pad_h, pad_w = max(0, height - new_h), max(0, width - new_w)
    return F.pad(img, (pad_w, 0, pad_h, 0), value=pad_value)


def to_patch_sequence(img: torch.Tensor, cfg: TinyVLAConfig) -> torch.Tensor:
    """把 (3, H, W) 图像变成上游 image_processor 输出的 patch 序列。

    这是**维度是否与上游一致的关键一步**。上游交给模型的不是原始图像，
    而是展平的 patch 序列 `(num_patches, 1176)`：

        224×224 图，patch=14 → 16×16 = 256 个 patch
        每个 patch 展平 = in_ch(3) × temporal_patch(2) × 14 × 14 = 1176

    静态图像在 temporal 维上复制一份（temporal_patch_size=2），
    与 Qwen2.5-VL 处理单帧的方式一致。

    真实使用时这一步由 `AutoImageProcessor`（Qwen2.5-VL 的
    `Qwen2_5_VLImageProcessor`）完成，它还会做归一化与 smart_resize。
    这里手写等价变换，让你能看清 1176 是从哪来的。

    Returns:
        (256, 1176) float32
    """
    p = cfg.patch_size
    side = cfg.patches_per_side
    m = cfg.spatial_merge

    # 【复审修正 P9】patch 顺序必须与真实 Qwen2VLImageProcessor 一致。
    # 权威依据：transformers 库 `Qwen2VLImageProcessor._preprocess`（第 114-125 行）
    #     patches = patches.reshape(grid_t, temporal, channel,
    #                               grid_h//merge, merge, patch,
    #                               grid_w//merge, merge, patch)
    #     patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    #     flatten_patches = patches.reshape(N, C*temporal*patch*patch)
    # 实测该变换输出顺序为 **2×2 分组连续**：
    #     [0, 1, 16, 17, 2, 3, 18, 19, ...]   即 (0,0)(0,1)(1,0)(1,1) 为一组
    # 原教学版输出为行优先 [0,1,2,3,...]，内部虽自洽，但**无法与真实
    # image_processor 对接**，换成真实数据会静默出错。
    #
    # 等价实现（已用 4x4 小规模逐元素验证，与上游 transpose 输出同序）：
    #   img.view(C, gh, m, p, gw, m, p) -> permute(1,4,2,5,0,3,6)
    #   -> (gh, gw, m, m, C, p, p)   展平即 2×2 分组顺序
    #
    # ⚠️ 这里的轴顺序极易写错（我自己就错了两版）：
    #   - 必须把 p 也拆出来（view 成 7 维），否则 p 与 m 混在一起
    #   - permute 后展平顺序是 gh -> gw -> dr -> dc，对应上游的
    #     "按 merge 后网格遍历，组内按 2×2 展开"
    patches = img.view(cfg.vision_in_channels, side // m, m, p, side // m, m, p)
    patches = patches.permute(1, 4, 2, 5, 0, 3, 6).contiguous()
    # (gh, gw, m, m, C, p, p) -> (N, C, p, p)
    patches = patches.reshape(side * side, cfg.vision_in_channels, p, p)
    # temporal 维复制：Conv3d 的 kernel 第二维是 temporal_patch_size
    patches = patches.unsqueeze(1).expand(-1, cfg.temporal_patch_size, -1, -1, -1)
    # 展平成 (256, C*temporal*p*p) = (256, 1176)，与 Conv3d 输入顺序一致
    patches = patches.permute(0, 2, 1, 3, 4).reshape(side * side, cfg.patch_flat_dim)
    return patches


# 【第十阶段修复 P1-1】图像归一化参数，来自上游 image_processor 的 preprocessor_config：
#   Qwen2.5-VL-3B-Instruct/preprocessor_config.json
#       image_mean = [0.48145466, 0.4578275, 0.40821073]
#       image_std  = [0.26862954, 0.26130258, 0.27577711]
# 上游流程：uint8 图 -> do_rescale(÷255) -> do_normalize((x-mean)/std)。
# 教学版输入已是 [0,1] float，故只需 do_normalize。
IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)


def normalize_image(img: torch.Tensor, mean=IMAGE_MEAN, std=IMAGE_STD) -> torch.Tensor:
    """(3,H,W) [0,1] -> (x-mean)/std，等价上游 image_processor 的 do_normalize。"""
    m = torch.tensor(mean, dtype=img.dtype).view(3, 1, 1)
    s = torch.tensor(std, dtype=img.dtype).view(3, 1, 1)
    return (img - m) / s


def prepare_images(images: list[torch.Tensor], cfg: TinyVLAConfig, pad_value: float = 0.0):
    """多相机图像 → (n_cam, 256, 1176) patch 序列 + (n_cam,) mask。

    上游语义：
      * 缺失相机填零且 mask=False，让模型知道这个视角不存在；
      * 每张图 resize+pad 到 224×224 后过 image_processor。
    """
    out, masks = [], []
    for img in images:
        if img is None:
            out.append(torch.zeros(cfg.num_patches, cfg.patch_flat_dim))
            masks.append(False)
        else:
            resized = resize_with_pad(img, cfg.image_size, cfg.image_size, pad_value)
            # 【P1-1】补齐上游 image_processor 的 do_normalize（含 pad 像素）
            resized = normalize_image(resized)
            out.append(to_patch_sequence(resized, cfg))
            masks.append(True)
    return torch.stack(out, dim=0), torch.tensor(masks, dtype=torch.bool)


# ==========================================================================
# 3) 语言预处理
# ==========================================================================
def _det_hash(text: str) -> int:
    """确定性字符哈希（【第十阶段修复 P1-2】）。

    原实现用 Python 内建 `hash()`，它对 str 默认启用 PYTHONHASHSEED 随机化，
    导致同一文本在**不同进程**里得到不同 token id —— 训练与推理分进程时会对不上。
    这里改用 zlib.crc32，跨进程、跨机器完全确定。
    """
    return zlib.crc32(text.encode("utf-8"))


class SimpleTokenizer:
    """极简"分词器"：按字符 hash 到 vocab 空间。

    上游用 Qwen2.5-VL 的 BPE tokenizer，prompt 格式为：
        <bos>{任务描述}\\n
    并 padding 到 tokenizer_max_length=72。
    这里保持**完全相同的输出形状和 padding 语义**，只是换成了确定性的字符级映射，
    这样无需下载任何权重也能复现数据管线。
    """

    BOS, PAD = 1, 0

    def __init__(self, vocab_size: int, max_length: int = 72):
        self.vocab_size = vocab_size
        self.max_length = max_length

    def __call__(self, prompts: list[str]):
        ids = torch.zeros(len(prompts), self.max_length, dtype=torch.long)      # PAD=0
        masks = torch.zeros(len(prompts), self.max_length, dtype=torch.bool)

        for i, p in enumerate(prompts):
            # 上游约定：以 <bos> 开头、以 \n 结尾
            text = p if p.startswith("<bos>") else f"<bos>{p}"
            text = text if text.endswith("\n") else f"{text}\n"
            tokens = [self.BOS] + [
                (_det_hash(ch) % (self.vocab_size - 4)) + 2 for ch in text[5:]
            ]
            tokens = tokens[: self.max_length]              # 截断
            ids[i, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
            masks[i, : len(tokens)] = True                  # 右侧 padding，mask 对应 False
        return ids, masks


# ==========================================================================
# 4) 合成机器人数据集
# ==========================================================================
@dataclass
class SynthEpisode:
    """一段"演示轨迹"：观测 → 动作 chunk。"""
    images: list[torch.Tensor]   # num_cameras 张 (3, H, W)
    state: np.ndarray            # padded 后的 state
    actions: np.ndarray          # (chunk_size, padded_dim) 真实 action
    task: str
    # 【第十阶段修复 P2-7】视觉线索：一个**独立于 state** 的小量，用来让图像
    # 真正携带额外信息（否则图像只是 state 的确定性函数，视觉编码器形同虚设）。
    visual_cue: np.ndarray | None = None


class SyntheticVLADataset(Dataset):
    """合成数据集，输出与上游 VLADataset.__getitem__ **完全相同的键和维度**。

    为什么用合成数据？
    ------------------
    真实跑通需要：LeRobot v3.0 数据集（几十 GB）+ Qwen2.5-VL 权重（7GB）+ GPU。
    本教学版用可控的合成轨迹替代，目的是让你**看懂并跑通每一步的维度流转**；
    一旦理解，把 ``_generate_episode`` 换成真实的 LeRobot 读取即可直接对接。

    输出形状（与上游一致）：
        images      (3, 3, 224, 224)
        img_masks   (3,)
        state       (32,)             # 14 真实维 + 18 padding
        actions     (50, 32)          # chunk=50, 14 真实维 + 18 padding
        lang_tokens (72,)
        lang_masks  (72,)
        joint_mask  (32,)             # 真实维为 True
    """

    def __init__(
        self,
        cfg: TinyVLAConfig,
        num_samples: int = 256,
        norm_type: str = "bounds_99",
        seed: int = 0,
    ):
        self.cfg = cfg
        self.num_samples = num_samples
        self.norm_type = norm_type
        self.rng = np.random.default_rng(seed)
        self._episodes = {}
        # 只缓存**已经转成 patch 序列**的图像（每个样本 3.4MB），
        # 不缓存原始 224x224 图（每样本也是 0.6MB 但还要多做一次变换）。
        # 注意不要一次性预生成全部样本：256 样本 × 3 相机 × 224×224 会吃掉 GB 级内存，
        # 在 23G 内存的机器上会 OOM（实测 exit 137）。
        self._image_cache = {}

        # 用全部样本算归一化统计量 —— 对应上游 Step 3「Compute Norm Statistics」
        # 这里只取 state/actions，不涉及图像，所以不会占大内存
        all_eps = [self._generate_episode(i) for i in range(num_samples)]
        all_actions = np.concatenate([e.actions for e in all_eps], axis=0)
        all_states = np.stack([e.state for e in all_eps], axis=0)
        del all_eps
        self.norm_stats = compute_norm_stats(all_actions, all_states)
        self.normalizer = Normalizer(self.norm_stats, norm_type)

        self.tokenizer = SimpleTokenizer(cfg.vocab_size, cfg.tokenizer_max_length)

    # -------- 生成一段假轨迹：让"抓取并放置"有可学的规律 --------
    def _generate_episode(self, idx: int) -> SynthEpisode:
        """构造一个**确定可学**的映射，用于验证整条链路端到端正确。

        设计要点（为什么这样造数据）
        ----------------------------
        真实 LeRobot 数据里，动作由「当前状态 + 视觉目标」共同决定。教学版把它
        简化成两条规律，让 8.75M 参数的小模型在 CPU 上几百步就能学会：

        规律 1（占主导，来自 state）：action[t] = state + t * delta(state)
                —— 回归到 state 的非线性函数，模仿"往目标移动"。
        规律 2（来自视觉）：目标斑块位置会给 delta 加一个小的视觉修正项。

        这样 loss 能明显下降，你可以借此确认「数据 → 模型 → 损失 → 反传」这条
        链路是对的。一旦换成真实数据，只需要替换本函数。
        """
        cfg = self.cfg
        rng = np.random.default_rng(1000 + idx)

        # ---- 当前状态：16 维统一空间 ----
        # 布局：arm.position 占 [0:14]（其中 [12:14] 是 pad，因为数据只有 12 维），
        #       effector.position 占 [14:16]
        state = rng.uniform(-1, 1, size=cfg.padded_dim).astype(np.float32)
        state[12:14] = 0.0                                          # arm 的 padding 位恒 0
        state[14:16] = rng.uniform(0, 1, size=2).astype(np.float32)  # 夹爪 [0,1]

        # ---- 规律 1：delta 是 state 的固定非线性函数 ----
        # 用 sin/cos 制造非平凡但可拟合的关系（线性模型无法拟合，能验证 MLP 有效）
        delta = 0.35 * np.sin(state * 2.0) + 0.15 * np.cos(state * 3.0)
        delta[12:14] = 0.0                          # padding 位不产生运动
        delta[14:16] = 0.3 * (1.0 - state[14:16])   # 夹爪趋向闭合

        # 【P2-7】视觉线索：独立随机量（不在 state 里），给 delta 加一个**小**修正项。
        # 这样图像真正携带 state 之外的信息，"规律 2"不再是死声明；
        # 系数 0.08 远小于主项 0.35，保证 state 仍占主导、CPU 上仍好收敛。
        visual_cue = rng.uniform(-1, 1, size=4).astype(np.float32)
        delta[:4] += 0.08 * visual_cue

        t = np.linspace(0, 1, cfg.chunk_size, dtype=np.float32)[:, None]
        actions = (state[None, :] + t * delta[None, :]).astype(np.float32)

        # ---- 图像：把 state 编码成可被视觉读出的"目标斑块" ----
        # 设计意图：图像里的小球位置 = state 的函数，因此视觉与 state **信息一致**，
        # 模型可以从两路任取其一。这样：
        #   1) 数据是完全确定、可学的（flow matching 的 loss 能降到很低）；
        #   2) 图像通路真实参与前向（不是摆设），可以观察 img_masks 的作用。
        # 真实 LeRobot 数据里 visual 携带 state 看不到的信息（物体位置），
        # 结构相同，只是相关性更弱。
        return SynthEpisode(
            images=None,          # 图像改为按需生成，见 _make_images
            state=state,
            actions=actions,
            task="pick up the object and place it in the box",
            visual_cue=visual_cue,
        )

    def _make_images(self, state: np.ndarray, visual_cue=None) -> list:
        """按需生成 3 张相机图像（每张 3x224x224）。

        【P2-7】除 state 决定的斑块位置外，额外把视觉线索编码进斑块亮度，
        使图像携带 state 之外的信息。
        """
        cfg = self.cfg
        imgs = []
        for cam in range(cfg.num_cameras):
            base = torch.zeros(3, cfg.image_size, cfg.image_size)
            yy, xx = torch.meshgrid(
                torch.linspace(0, 1, cfg.image_size),
                torch.linspace(0, 1, cfg.image_size),
                indexing="ij",
            )
            # 用 state 的两个分量决定斑块位置（确定性映射）
            cx = float(state[cam * 2] * 0.35 + 0.5)
            cy = float(state[cam * 2 + 1] * 0.35 + 0.5)
            blob = torch.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / 0.01))
            # 视觉线索编码进斑块亮度（每相机取对应分量）
            cue = 0.0 if visual_cue is None else float(visual_cue[cam % len(visual_cue)])
            base[0] = blob * (1.0 + 0.25 * cue)
            base[1] = yy * 0.3
            base[2] = xx * 0.3
            imgs.append(base)
        return imgs

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        if idx not in self._episodes:
            self._episodes[idx] = self._generate_episode(idx)
        ep = self._episodes[idx]

        # ---- 1) 逐关节归一化 + 按 joints_max_dim 补齐 + 拼接 ----
        # 严格复刻上游 pad_and_concat：
        #   arm     : 12 维数据 → normalize → F.pad 到 14（补 2 个零）
        #   effector:  2 维数据 → normalize → 已是 2 维
        #   拼接     → 16 维，其中 [12:14] 是 arm 的 padding 零
        a_arm = self.normalizer.normalize(ep.actions[:, :12], "action.arm.position")
        # 【第八阶段修复 P0】真实 effector 在 [14:16]（[12:14] 是 arm padding）
        a_eff = self.normalizer.normalize(ep.actions[:, 14:16], "action.effector.position")
        actions = np.concatenate(
            [a_arm, np.zeros((cfg.chunk_size, 2), dtype=np.float32), a_eff], axis=1
        )                                                          # (50, 16)

        s_arm = self.normalizer.normalize(ep.state[:12], "observation.state.arm.position")
        s_eff = self.normalizer.normalize(ep.state[14:16], "observation.state.effector.position")
        state = np.concatenate([s_arm, np.zeros(2, dtype=np.float32), s_eff], axis=0)  # (16,)

        # ---- 2) pad 到 max_state_dim / max_action_dim（上游 prepare_state/action）----
        state_pad = np.zeros(cfg.max_state_dim, dtype=np.float32)
        state_pad[: cfg.padded_dim] = state
        action_pad = np.zeros((cfg.chunk_size, cfg.max_action_dim), dtype=np.float32)
        action_pad[:, : cfg.padded_dim] = actions

        # ---- 3) joint_mask：区分真实维与 padding（上游 prepare_joint_pad）----
        # 注意：上游的 joint_mask **不是**简单的前 N 位 True。
        # robotwin 的实际情况：arm.position 数据 12 维但要补到 14 →
        #   [0:12] True（arm 真实）, [12:14] False（arm 的 pad）, [14:16] True（effector）
        joint_mask = np.zeros(cfg.max_action_dim, dtype=bool)
        for start, n in cfg.joint_layout:
            joint_mask[start:start + n] = True

        # ---- 4) 图像：按需生成 → 转 patch 序列 → 缓存 ----
        # 缓存的是 (3, 256, 1176) 的 patch 序列，每样本约 3.4MB
        if idx not in self._image_cache:
            self._image_cache[idx] = prepare_images(
                self._make_images(ep.state, ep.visual_cue), cfg)
        images, img_masks = self._image_cache[idx]

        # ---- 5) 语言 ----
        lang_tokens, lang_masks = self.tokenizer([ep.task])

        return {
            "images": images,
            "img_masks": img_masks,
            "state": torch.from_numpy(state_pad),
            "actions": torch.from_numpy(action_pad),
            "joint_mask": torch.from_numpy(joint_mask),
            "lang_tokens": lang_tokens[0],
            "lang_masks": lang_masks[0],
        }

    def save_norm_stats(self, path: str | Path) -> None:
        """导出成与上游 assets/norm_stats/*.json 同格式。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"norm_stats": self.norm_stats}, f, indent=2)
        print(f"[norm_stats] 已写入 {path}")


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """批次拼接，对应上游 VLADataCollatorWithPacking。

    上游做法是对 state_features 逐个 unsqueeze(0) 后 cat(dim=0)，
    等价于这里对每个键直接 stack。
    """
    keys = batch[0].keys()
    out = {k: torch.stack([b[k] for b in batch], dim=0) for k in keys}
    return out
