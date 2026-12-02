"""TinyVLA2 数据管线：对应 LingBot-VLA **v2** 的数据链路。

与 v1 教学版的三处实质差异
=========================

1. **norm_type 变成"按关节配置的 list"**
   v1:
       norm_type: bounds_99                 # 一个字符串，所有关节共用
   v2:
       norm_type:
         - arm.position: bounds_99_woclip
         - end.position: bounds_99_woclip
         - effector.position: bounds_99_woclip
   每个关节可以用不同的归一化方式。

2. **新增 `_woclip` 系列：不裁剪**
   v1 的 bounds_99 会把结果 clamp 到 [-1.5, 1.5]；v2 的 `bounds_99_woclip`
   **不裁剪**，允许超出 [-1,1]。
   上游 v2 `transform.py:98-101`：
       elif norm_type == "bounds_99_woclip":
           low  = q01; high = q99
           normalized = (v - low) / (high - low + 1e-6) * 2 - 1
           # 没有 clamp！
   这个改动对动作精度有实际影响：机器人动作常有超出 q01/q99 的极端值，
   裁剪会把这些信息压平。

3. **v2 还有 bounds_98 / minmax 的 _woclip 变体，以及 `std`、`sincos`**
   `sincos` 只允许用于 state（把角度转成 cos/sin，避免 ±π 处不连续）。

数据维度与 v1 相同（robotwin）：图像 224/patch16/merge2 → 49 token/相机。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .config import TinyVLA2Config


# ==========================================================================
# 1) 归一化：v2 版本（支持逐关节配置 + woclip 变体）
# ==========================================================================
class NormalizerV2:
    """复刻上游 v2 `transform.py::Normalizer`。

    支持的类型（上游全部实现）：
        meanstd            (x - mean) / std
        bounds_98          (x - q02)/(q98-q02)*2-1  → clamp [-1.5, 1.5]
        bounds_99          (x - q01)/(q99-q01)*2-1  → clamp [-1.5, 1.5]
        bounds_98_woclip   同上但不裁剪
        bounds_99_woclip   同上但不裁剪   ← v2 robotwin 配置用的就是这个
        minmax             (x-min)/(max-min)*2-1    → clamp [-1, 1]
        minmax_woclip      同上但不裁剪
        std                x / std
        sincos             [cos(x), sin(x)]（仅 state）
        identity           原样
    """

    CLIP_RANGE = {"bounds_98": (-1.5, 1.5), "bounds_99": (-1.5, 1.5), "minmax": (-1.0, 1.0)}

    def __init__(self, norm_stats: dict, norm_type: dict[str, str] | str = "bounds_99_woclip"):
        self.norm_stats = norm_stats
        # v2：norm_type 可以是 {joint: type} 字典
        if isinstance(norm_type, str):
            norm_type = {k: norm_type for k in norm_stats}
        self.norm_type = norm_type

    def _t(self, key: str) -> str:
        return self.norm_type.get(key, "identity")

    def normalize(self, value: np.ndarray, key: str) -> np.ndarray:
        if key not in self.norm_stats:
            return value
        s, t = self.norm_stats[key], self._t(key)
        if t == "meanstd":
            return (value - np.asarray(s["mean"])) / (np.asarray(s["std"]) + 1e-6)
        if t in ("bounds_98", "bounds_98_woclip"):
            return self._bounds(value, s["q02"], s["q98"], t)
        if t in ("bounds_99", "bounds_99_woclip"):
            return self._bounds(value, s["q01"], s["q99"], t)
        if t in ("minmax", "minmax_woclip"):
            lo, hi = np.asarray(s["min"]), np.asarray(s["max"])
            out = (value - lo) / (hi - lo + 1e-6) * 2 - 1
            if t == "minmax":
                out = np.clip(out, *self.CLIP_RANGE["minmax"])
            return out
        if t == "std":
            return value / (np.asarray(s["std"]) + 1e-6)
        if t == "sincos":
            return np.concatenate([np.cos(value), np.sin(value)], axis=-1)
        return value

    def _bounds(self, value, lo, hi, t):
        lo, hi = np.asarray(lo), np.asarray(hi)
        out = (value - lo) / (hi - lo + 1e-6) * 2.0 - 1.0
        if t in self.CLIP_RANGE:                    # 只有不带 _woclip 的才裁剪
            out = np.clip(out, *self.CLIP_RANGE[t])
        return out

    def unnormalize(self, value: np.ndarray, key: str) -> np.ndarray:
        if key not in self.norm_stats:
            return value
        s, t = self.norm_stats[key], self._t(key)
        if t == "meanstd":
            return value * (np.asarray(s["std"]) + 1e-6) + np.asarray(s["mean"])
        if t.startswith("bounds_98"):
            lo, hi = np.asarray(s["q02"]), np.asarray(s["q98"])
        elif t.startswith("bounds_99"):
            lo, hi = np.asarray(s["q01"]), np.asarray(s["q99"])
        elif t.startswith("minmax"):
            lo, hi = np.asarray(s["min"]), np.asarray(s["max"])
            return (value + 1) / 2.0 * (hi - lo + 1e-6) + lo
        elif t == "std":
            return value * (np.asarray(s["std"]) + 1e-6)
        else:
            return value
        return ((value + 1.0) / 2.0) * (hi - lo + 1e-6) + lo


def compute_norm_stats(actions: np.ndarray, states: np.ndarray) -> dict:
    """与上游 `scripts/compute_norm.py` 输出同结构。"""
    def _stats(x):
        return {
            "mean": x.mean(0).tolist(), "std": x.std(0).tolist(),
            "q01": np.quantile(x, .01, 0).tolist(), "q99": np.quantile(x, .99, 0).tolist(),
            "q02": np.quantile(x, .02, 0).tolist(), "q98": np.quantile(x, .98, 0).tolist(),
            "min": x.min(0).tolist(), "max": x.max(0).tolist(),
        }
    return {
        "action.arm.position": _stats(actions[:, :12]),
        "action.effector.position": _stats(actions[:, 12:14]),
        "observation.state.arm.position": _stats(states[:, :12]),
        "observation.state.effector.position": _stats(states[:, 12:14]),
    }


# ==========================================================================
# 2) 图像 → patch 序列（与 v1 相同，Qwen3-VL 布局未变）
# ==========================================================================
def resize_with_pad(img: torch.Tensor, height: int, width: int, pad_value: float = 0.0) -> torch.Tensor:
    c, cur_h, cur_w = img.shape
    ratio = max(cur_w / width, cur_h / height)
    nh, nw = int(cur_h / ratio), int(cur_w / ratio)
    img = F.interpolate(img.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False).squeeze(0)
    return F.pad(img, (max(0, width - nw), 0, max(0, height - nh), 0), value=pad_value)


def to_patch_sequence(img: torch.Tensor, cfg: TinyVLA2Config) -> torch.Tensor:
    """(3,224,224) → (196, 1536)，与 Qwen3-VL 的 image processor 输出一致
    （patch_size=16：224/16=14 → 196 patch；每 patch 3*2*16*16=1536）。"""
    # 【复审修正 P9】与 v1 同步：改为真实 Qwen image_processor 的 2×2 分组顺序。
    # 依据 transformers Qwen2VLImageProcessor._preprocess:114-125 的
    # transpose(0,3,6,4,7,2,1,5,8)，输出为 [0,1,16,17,2,3,18,19,...]。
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
    # 展平成 (num_patch, C*temporal*p*p)，与 Conv3d 输入顺序一致
    patches = patches.permute(0, 2, 1, 3, 4).reshape(side * side, cfg.patch_flat_dim)
    return patches


def prepare_images(images: list, cfg: TinyVLA2Config):
    out, masks = [], []
    for img in images:
        if img is None:
            out.append(torch.zeros(cfg.num_patches, cfg.patch_flat_dim))
            masks.append(False)
        else:
            out.append(to_patch_sequence(resize_with_pad(img, cfg.image_size, cfg.image_size), cfg))
            masks.append(True)
    return torch.stack(out, 0), torch.tensor(masks, dtype=torch.bool)


# ==========================================================================
# 3) 分词器
# ==========================================================================
class SimpleTokenizer:
    """确定性字符级分词器，输出形状与上游 BPE 一致（72 维）。"""

    BOS = 1

    def __init__(self, vocab_size: int, max_length: int = 72):
        self.vocab_size, self.max_length = vocab_size, max_length

    def __call__(self, prompts: list[str]):
        ids = torch.zeros(len(prompts), self.max_length, dtype=torch.long)
        masks = torch.zeros(len(prompts), self.max_length, dtype=torch.bool)
        for i, p in enumerate(prompts):
            text = p if p.startswith("<bos>") else f"<bos>{p}"
            text = text if text.endswith("\n") else f"{text}\n"
            # 【第九阶段修复 P9-1】最后 2 个 id 保留给 vision_start/end boundary token，
            # 普通字符映射到 [2, vocab-2)，避免与 boundary 语义冲突。
            toks = [self.BOS] + [(hash(c) % (self.vocab_size - 4)) + 2 for c in text[5:]]
            toks = toks[: self.max_length]
            ids[i, :len(toks)] = torch.tensor(toks, dtype=torch.long)
            masks[i, :len(toks)] = True
        return ids, masks


# ==========================================================================
# 4) 数据集
# ==========================================================================
@dataclass
class SynthEpisode:
    state: np.ndarray
    actions: np.ndarray
    task: str


class SyntheticVLADatasetV2(Dataset):
    """输出键与维度与上游 v2 VLADataset 一致。

    与 v1 教学版的区别：
      * max_state_dim / max_action_dim 是 **55**（v1 是 32）
      * norm_type 按关节配置，默认 `bounds_99_woclip`
      * joint_mask 只点亮真实 14 维（55 维里其余都是 padding）
    """

    def __init__(self, cfg: TinyVLA2Config, num_samples: int = 256,
                 norm_type: str = "bounds_99_woclip", seed: int = 0):
        self.cfg = cfg
        self.num_samples = num_samples
        self._episodes: dict[int, SynthEpisode] = {}
        self._image_cache: dict[int, tuple] = {}

        eps = [self._generate_episode(i) for i in range(num_samples)]
        all_a = np.concatenate([e.actions for e in eps], 0)
        all_s = np.stack([e.state for e in eps], 0)
        del eps

        self.norm_stats = compute_norm_stats(all_a, all_s)
        # v2：逐关节配置
        per_joint = {
            "action.arm.position": norm_type,
            "action.effector.position": norm_type,
            "observation.state.arm.position": norm_type,
            "observation.state.effector.position": norm_type,
        }
        self.normalizer = NormalizerV2(self.norm_stats, per_joint)
        self.tokenizer = SimpleTokenizer(cfg.vocab_size, cfg.tokenizer_max_length)

    def _generate_episode(self, idx: int) -> SynthEpisode:
        """可学的确定性映射（与 v1 教学版同样的设计思路）。"""
        cfg = self.cfg
        rng = np.random.default_rng(1000 + idx)

        state = rng.uniform(-1, 1, size=cfg.padded_dim).astype(np.float32)
        state[12:14] = 0.0                                    # arm 的 padding 位
        state[14:16] = rng.uniform(0, 1, size=2).astype(np.float32)

        delta = 0.35 * np.sin(state * 2.0) + 0.15 * np.cos(state * 3.0)
        delta[12:14] = 0.0
        delta[14:16] = 0.3 * (1.0 - state[14:16])

        t = np.linspace(0, 1, cfg.chunk_size, dtype=np.float32)[:, None]
        actions = (state[None, :] + t * delta[None, :]).astype(np.float32)
        return SynthEpisode(state=state, actions=actions,
                            task="pick up the object and place it in the box")

    def _make_images(self, state: np.ndarray) -> list:
        cfg = self.cfg
        imgs = []
        for cam in range(cfg.num_cameras):
            base = torch.zeros(3, cfg.image_size, cfg.image_size)
            yy, xx = torch.meshgrid(
                torch.linspace(0, 1, cfg.image_size), torch.linspace(0, 1, cfg.image_size),
                indexing="ij")
            cx = float(state[cam * 2] * 0.35 + 0.5)
            cy = float(state[cam * 2 + 1] * 0.35 + 0.5)
            base[0] = torch.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / 0.01))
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

        # ---- 逐关节归一化 → 按 joint_max_dim 补齐 → 拼接 ----
        a_arm = self.normalizer.normalize(ep.actions[:, :12], "action.arm.position")
        a_eff = self.normalizer.normalize(ep.actions[:, 12:14], "action.effector.position")
        actions = np.concatenate(
            [a_arm, np.zeros((cfg.chunk_size, 2), np.float32), a_eff], 1)      # (50,16)

        s_arm = self.normalizer.normalize(ep.state[:12], "observation.state.arm.position")
        s_eff = self.normalizer.normalize(ep.state[12:14], "observation.state.effector.position")
        state = np.concatenate([s_arm, np.zeros(2, np.float32), s_eff], 0)     # (16,)

        # ---- 补到 max_state_dim / max_action_dim = 55 ----
        state_pad = np.zeros(cfg.max_state_dim, np.float32)
        state_pad[: cfg.padded_dim] = state
        action_pad = np.zeros((cfg.chunk_size, cfg.max_action_dim), np.float32)
        action_pad[:, : cfg.padded_dim] = actions

        # ---- joint_mask：只有真实数据位为 True ----
        # 【审计修正 P5】原版 v2 的 joint_mask 是 **3D** `(chunk, dim)`，
        # 并在 batch 维扩展为 `(B, chunk, dim)`：
        #   data/vla_data/utils.py:611
        #       chunk_joint_mask = action_joint_mask.clone().unsqueeze(0).repeat(chunk_size, 1)
        #   modeling_lingbot_vla_v2.py:1293
        #       assert len(joint_mask.shape) == 3
        # 原教学版用 2D (dim,) 再在 loss 里 expand，数学等价但形状语义不同，
        # 且原版 3D 形式支持「逐 chunk 步使用不同 mask」（为 loss_type 带 repeat 预留）。
        # 这里改为与上游一致的 3D。
        jm_1d = np.zeros(cfg.max_action_dim, dtype=bool)
        for start, n in cfg.joint_layout:
            jm_1d[start:start + n] = True
        jm = np.tile(jm_1d, (cfg.chunk_size, 1))     # (chunk, dim)

        # ---- 图像 ----
        if idx not in self._image_cache:
            self._image_cache[idx] = prepare_images(self._make_images(ep.state), cfg)
        images, img_masks = self._image_cache[idx]

        lang_tokens, lang_masks = self.tokenizer([ep.task])
        return {
            "images": images,
            "img_masks": img_masks,
            "state": torch.from_numpy(state_pad),
            "actions": torch.from_numpy(action_pad),
            "joint_mask": torch.from_numpy(jm),   # (chunk, dim)，collate 后为 (B, chunk, dim)
            "lang_tokens": lang_tokens[0],
            "lang_masks": lang_masks[0],
        }

    def save_norm_stats(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"norm_stats": self.norm_stats}, f, indent=2)
        print(f"[norm_stats] 已写入 {path}")


def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
    return {k: torch.stack([b[k] for b in batch], 0) for k in batch[0]}
