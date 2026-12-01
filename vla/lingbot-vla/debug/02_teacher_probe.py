#!/usr/bin/env python3
"""Probe the frozen depth-teacher interface with fake models.

Real path (GPU, requires weights):
    tasks/vla/train_lingbotvla.py:354-358
    lingbotvla/models/vla/vision_models/module_utils.py:76  get_depth_target()

This script copies only the shape-relevant part of ``get_depth_target`` and
replaces MoGe-2 / LingBot-Depth with random tensors.  It lets you verify the
contract that the student side depends on:

    pil_images  (B, 3, 3, H, W) uint8
        -> depth target (B*3, 256, 1024) bfloat16, detached
"""

from __future__ import annotations

import argparse

import einops
import torch

from _debug import maybe_break


class FakeMoGe:
    """Stand-in for MoGe-2: predicts a dense depth map."""

    def infer(self, images, **kwargs):
        n = images.shape[0]
        return {"depth": torch.rand(n, 1, 224, 224)}


class FakeLingBotDepth:
    """Stand-in for LingBot-Depth's feature encoder (code name: MoRGBD)."""

    def __init__(self, num_tokens: int = 256, dim: int = 1024):
        self.num_tokens = num_tokens
        self.dim = dim

    def infer_feat(self, images, depth, **kwargs):
        n = images.shape[0]
        side = int(self.num_tokens**0.5)
        # Real implementation returns (N, C, side, side); get_depth_target()
        # permutes to (N, side, side, C) and flattens to (N, side*side, C).
        feats = torch.randn(n, self.dim, side, side)
        return feats, None


def fake_get_depth_target(
    pil_images: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Same tensor operations as module_utils.get_depth_target()."""
    b, n, c, h, w = pil_images.shape
    images = einops.rearrange(pil_images, "b n c h w -> (b n) c h w", n=3).contiguous().float()
    input_images = images / 255.0

    moge = FakeMoGe()
    morgbd = FakeLingBotDepth()

    output_moge = moge.infer(input_images, resolution_level=3, num_tokens=256, apply_mask=False)
    depth_pred = output_moge["depth"].squeeze().detach().clone()
    depth_pred = torch.nan_to_num(depth_pred, nan=0.0, posinf=0.0, neginf=0.0)

    depth_target, cls_token = morgbd.infer_feat(
        input_images,
        depth_pred,
        depth_down_scale=1,
        resolution_level=3,
        num_tokens=256,
        enable_depth_mask=False,
    )
    depth_target = depth_target.permute(0, 2, 3, 1)
    depth_target = depth_target.view(depth_target.shape[0], -1, depth_target.shape[-1])

    return depth_target.to(dtype=torch.bfloat16), cls_token


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-views", type=int, default=3)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--break-at",
        nargs="*",
        choices=["target", "all"],
        default=None,
        help="enter pdb/ipdb after building the teacher target",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    pil_images = torch.randint(
        0,
        256,
        (args.batch_size, args.num_views, 3, args.height, args.width),
        dtype=torch.uint8,
    )
    print("pil_images:", tuple(pil_images.shape), pil_images.dtype)

    depth_target, cls_token = fake_get_depth_target(pil_images)
    maybe_break("target", args.break_at)

    print("depth_target:", tuple(depth_target.shape), depth_target.dtype)
    print(
        "stats:",
        "min=", depth_target.float().min().item(),
        "max=", depth_target.float().max().item(),
        "mean=", depth_target.float().mean().item(),
    )
    print("cls_token:", None if cls_token is None else tuple(cls_token.shape))

    assert depth_target.shape == (args.batch_size * 3, 256, 1024)
    assert depth_target.dtype == torch.bfloat16
    assert not depth_target.requires_grad

    # Simulate the student loss path: _emb_loss does
    #   smooth_l1_loss(pred, target.detach())
    # so the target must NOT receive gradients.
    pred = torch.randn_like(depth_target, dtype=torch.float32, requires_grad=True)
    target_leaf = depth_target.float().clone().requires_grad_(True)
    loss = torch.nn.functional.smooth_l1_loss(pred, target_leaf.detach())
    loss.backward()
    assert pred.grad is not None
    assert target_leaf.grad is None, "target.detach() failed"

    print("\nTEACHER PROBE OK")
    print("real path: lingbotvla/models/vla/vision_models/module_utils.py:76")


if __name__ == "__main__":
    main()
