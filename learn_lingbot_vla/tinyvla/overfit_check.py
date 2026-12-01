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


@torch.no_grad()
def position_collapse_probe(cfg) -> float:
    """检查"逐位置信息是否被抹平"——坑 3 的检测器。

    给 embed_suffix 输入一个在各位置差异明显的 x_t，比较输出 suffix
    的跨位置标准差与输入 x_t 的跨位置标准差。比值过低说明位置信息被压掉了。

    健康值：> 0.4；有 bug 时：~0.07
    """
    torch.manual_seed(0)
    model = TinyVLA(cfg)
    b = 2
    noise = torch.randn(b, cfg.chunk_size, cfg.max_action_dim)
    actions = torch.full((b, cfg.chunk_size, cfg.max_action_dim), 0.3)
    t = torch.full((b,), 0.5)
    x_t = t[:, None, None] * noise + (1 - t[:, None, None]) * actions
    state = torch.randn(b, cfg.max_state_dim)

    suffix, _, _ = model.embed_suffix(state, x_t, t)
    # 只看 action token（跳过第 0 个 state token）
    in_std = x_t[0].std(dim=0).mean().item()
    out_std = suffix[0, 1:].std(dim=0).mean().item()
    return out_std / max(in_std, 1e-9)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--preset", default="tiny")
    args = p.parse_args()

    cfg = build_config(args.preset)
    ds = SyntheticVLADataset(cfg, num_samples=32)
    batch = collate([ds[i] for i in range(4)])

    print("=" * 70)
    print("位置信息保留度检查（检测 README 坑 3）")
    print("=" * 70)
    ratio = position_collapse_probe(cfg)
    healthy = ratio > 0.4
    print(f"  suffix 输出 / x_t 输入 的跨位置 std 比 = {ratio:.3f}")
    print(f"  {'✓ 健康' if healthy else '✗ 位置信息被抹平'}（阈值 0.40）")
    if not healthy:
        print("  → 检查 embed_suffix 里 [action, time] 融合后是否丢了 action 残差")

    print()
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
    ok_l1 = l1 < 0.25 and improvement > 3.0
    print(f"  判定：{'✓ L1 明显优于 L3，实现正确' if ok_l1 else '✗ L1 未明显优于 L3，可能有 bug'}")
    results = [ok_l1]

    print()
    print("=" * 70)
    print("说明：L1 必须能明显降下来（默认阈值 0.30）。修复「坑 3」前后对比：")
    print("      修复前 L1 卡在 ~0.80（怎么加宽加深都无效）")
    print("      修复后 L1 可到 ~0.20 并在更多步数下继续下降")
    print("      L3 停在 0.5 附近是**正常的**——那是条件期望速度场的固有下限，")
    print("      不是 bug（详见 README「坑 4」）。")
    print("=" * 70)

    if all(results) and healthy:
        print("✅ 实现正确性检查通过。")
        return 0
    print("❌ 存在问题，请对照 README 第 7 节排查。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
