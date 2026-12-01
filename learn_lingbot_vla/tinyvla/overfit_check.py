#!/usr/bin/env python3
"""实现正确性验证：Gradient/Overfit 三级判据。

为什么需要这个脚本
------------------
flow matching 的 loss **不可能降到 0**，因为 `u_t = noise - actions` 里
noise 每次重新采样，模型学的是条件期望速度场。所以"loss 不降"既可能是
实现有 bug，也可能完全正常 —— 光看 loss 曲线分不清。

本脚本用三级递进的受控实验把这两种情况区分开：

  级别 1  固定 noise + 固定 time   → 目标是确定值，**必须**降到接近 0
  级别 2  固定 time，随机 noise    → 需从 x_t 反解
  级别 3  随机 noise + 随机 time   → 真实训练条件

若级别 1 都降不下去，几乎一定是实现 bug（例如逐位置信息被抹平，
见 README「坑 3」）。

用法
----
    python -m tinyvla.overfit_check
    python -m tinyvla.overfit_check --steps 200
"""

from __future__ import annotations

import argparse
import sys

import torch

from .config import build_config
from .data import SyntheticVLADataset, collate
from .model import TinyVLA


def run_level(cfg, dataset, batch, steps: int, fix_noise: bool, fix_time: bool, lr: float = 3e-3):
    torch.manual_seed(0)
    model = TinyVLA(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    b = batch["actions"].shape[0]
    if fix_noise:
        torch.manual_seed(42)
        noise = torch.randn_like(batch["actions"])
    else:
        noise = None
    if fix_time:
        time = torch.full((b,), 0.5)
    else:
        time = None

    losses = []
    for i in range(steps):
        opt.zero_grad()
        loss = model(
            batch["images"], batch["img_masks"], batch["state"],
            batch["lang_tokens"], batch["lang_masks"], batch["actions"],
            noise=noise, time=time,
        ).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    return losses[0], losses[-1], model


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--preset", default="tiny")
    args = p.parse_args()

    cfg = build_config(args.preset)
    ds = SyntheticVLADataset(cfg, num_samples=32)
    batch = collate([ds[i] for i in range(4)])

    print("=" * 70)
    print(f"三级 overfit 判据（每级 {args.steps} 步）")
    print("=" * 70)
    print(f"  {'级别':<34} {'起始':>8} {'结束':>8}   判定")
    print("  " + "-" * 66)

    levels = [
        ("L1 固定 noise + 固定 time", True, True),
        ("L2 随机 noise + 固定 time", False, True),
        ("L3 随机 noise + 随机 time", False, False),
    ]
    finals = {}
    for name, fix_n, fix_t in levels:
        first, last, _ = run_level(cfg, ds, batch, args.steps, fix_n, fix_t)
        finals[name] = last
        print(f"  {name:<34} {first:8.4f} {last:8.4f}")

    l1 = finals["L1 固定 noise + 固定 time"]
    l3 = finals["L3 随机 noise + 随机 time"]
    # 主判据用「相对改善」而非绝对数值：不同 batch/数据集难度下绝对值会漂，
    # 但 L1 结构性地比 L3 收敛得好得多这个关系是稳定的。
    improvement = l3 / max(l1, 1e-9)
    print()
    print(f"  L1={l1:.4f}   L3={l3:.4f}   L3/L1={improvement:.1f}x")
    ok_l1 = l1 < 0.10 and improvement > 3.0
    print(f"  判定：{'✓ L1 明显优于 L3，实现正确' if ok_l1 else '✗ L1 未明显优于 L3，可能有 bug'}")
    results = [ok_l1]

    print()
    print("=" * 70)
    print("说明：L1 必须能明显降下来（目标 < 0.10，且显著优于 L3）。")
    print("      实测收敛轨迹（4 个样本、固定 noise/time、lr=3e-3）：")
    print("        step 0 -> 0.947, 100 -> 0.857, 200 -> 0.390, 300 -> 0.069, 400 -> 0.032")
    print("      所以默认要跑 400 步；只跑 100~150 步会误判为'有 bug'。")
    print("      L3 停在 0.3~0.5 是**正常的**——那是条件期望速度场的固有下限，")
    print("      不是 bug（详见 README「坑 4」）。")
    print("      重要：判断实现对不对要看训练**后**的行为，不能看未训练网络的")
    print("      中间统计量（详见 README「坑 3」的教训）。")
    print("=" * 70)

    if all(results):
        print("✅ 实现正确性检查通过。")
        return 0
    print("❌ 存在问题，请对照 README 第 7 节排查。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
