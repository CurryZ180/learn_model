#!/usr/bin/env python3
"""Probe the VLA data path without LeRobot / video decoding.

This script exercises the real ``FeatureTransform.apply`` used by
``VLADataset.getdata``.  It replaces the tokenizer and image processor with
tiny fakes so it works on a laptop with no HuggingFace download.

What to look at
---------------
* ``images``     : Qwen2.5-VL pixel patches,          (num_cams, 256, 1176)
* ``pil_images`` : raw uint8 images for the teacher,  (num_cams, 3, H, W)
* ``state``      : padded unified state,              (max_state_dim,)
* ``actions``    : padded action chunk,               (chunk_size, max_action_dim)
* ``img_masks``  : per-camera validity mask,          (num_cams,)
* ``lang_tokens``: tokenized instruction,             (tokenizer_max_length,)

The important number is ``images.shape[1] == 256`` (14x14 patches at 224).
After Qwen's 2x spatial merge that becomes 8x8 = 64 image tokens, which is
exactly what ``depth_emb_forward`` assumes (``llm_image_token_size**2``).
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import torch

import _bootstrap
from _debug import maybe_break


class FakeTokenizer:
    """Minimal stand-in for a HuggingFace tokenizer."""

    def __call__(self, prompts, max_length=8, **kwargs):
        n = len(prompts)
        return {
            "input_ids": torch.zeros(n, max_length, dtype=torch.long),
            "attention_mask": torch.ones(n, max_length, dtype=torch.long),
        }


class FakeImageProcessor:
    """Minimal stand-in for Qwen2.5-VL's image processor.

    A 224x224 image becomes 256 patches of 1176 floats
    (3 channels * 2 temporal * 14 * 14).
    """

    def __init__(self, image_size: int = 224, patch_size: int = 14):
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_dim = 3 * 2 * patch_size * patch_size

    def __call__(self, image):
        # Real processors return roughly normalized values; this is only a shape probe.
        return {"pixel_values": torch.rand(self.num_patches, self.patch_dim) * 2 - 1}


def describe(name: str, value: torch.Tensor) -> None:
    if value.numel() == 0:
        print(f"{name:16s} shape={tuple(value.shape)!s:24s} dtype={value.dtype}")
        return
    v = value.float()
    print(
        f"{name:16s} shape={tuple(value.shape)!s:24s} dtype={str(value.dtype):16s}"
        f" min={v.min().item(): .4f} max={v.max().item(): .4f}"
        f" mean={v.mean().item(): .4f}"
    )


def make_item(chunk_size: int, image_size: int) -> dict:
    return {
        # robotwin: left arm 0:6, left gripper 6, right arm 7:13, right gripper 13
        "observation.state": torch.randn(14),
        "action": torch.randn(chunk_size, 14),
        "action_is_pad": torch.zeros(chunk_size, dtype=torch.bool),
        "observation.images.cam_high": torch.rand(3, image_size, image_size),
        "observation.images.cam_left_wrist": torch.rand(3, image_size, image_size),
        "observation.images.cam_right_wrist": torch.rand(3, image_size, image_size),
        "task": "pick up the block",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-config", default="configs/robot_configs/robotwin.yaml")
    parser.add_argument("--norm-stats", default="assets/norm_stats/robotwin_50.json")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--max-state-dim", type=int, default=75)
    parser.add_argument("--max-action-dim", type=int, default=75)
    parser.add_argument("--tokenizer-max-length", type=int, default=72)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--break-at",
        nargs="*",
        choices=["item", "batch", "all"],
        default=None,
        help="enter pdb/ipdb after building the item / batch",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    utils = _bootstrap.load_vla_data_modules()
    FeatureTransform = utils.FeatureTransform

    data_config = SimpleNamespace(
        # parse_args turns YAML dicts into strings for List[str] fields
        joints=["{'arm.position': 14}", "{'effector.position': 2}"],
        cameras=["camera_top", "camera_wrist_left", "camera_wrist_right"],
        max_state_dim=args.max_state_dim,
        max_action_dim=args.max_action_dim,
        resize_imgs_with_padding=[args.image_size, args.image_size],
        tokenizer_max_length=args.tokenizer_max_length,
        norm_type="bounds_99",
        norm_stats_file=args.norm_stats,
    )

    transform = FeatureTransform(
        robot_config_path=args.robot_config,
        data_config=data_config,
        tokenizer=FakeTokenizer(),
        image_processor=FakeImageProcessor(args.image_size),
        do_nomalize=True,
        chunk_size=args.chunk_size,
        use_depth_align=True,
        norm_stats_path=args.norm_stats,
    )

    item = make_item(args.chunk_size, args.image_size)
    out = transform.apply(item)
    maybe_break("item", args.break_at)

    print("=" * 72)
    print("single sample")
    print("=" * 72)
    for key, value in out.items():
        describe(key, value)

    # ---- contracts that the model relies on --------------------------------
    num_cams = len(data_config.cameras)
    num_patches = (args.image_size // 14) ** 2
    llm_tokens = (args.image_size // 14 // 2) ** 2

    assert out["images"].shape == (num_cams, num_patches, 1176), out["images"].shape
    assert out["pil_images"].shape == (num_cams, 3, args.image_size, args.image_size)
    assert out["pil_images"].dtype == torch.uint8
    assert out["img_masks"].shape == (num_cams,)
    assert out["state"].shape == (args.max_state_dim,)
    assert out["actions"].shape == (args.chunk_size, args.max_action_dim)
    assert out["lang_tokens"].shape == (args.tokenizer_max_length,)
    assert out["joint_mask"].dtype == torch.bool
    assert llm_tokens == 64, (
        f"llm image tokens = {llm_tokens}, but depth_emb_forward hardcodes 8*8=64"
    )

    # ---- collate (equivalent to VLADataCollatorWithPacking for our keys) ---
    samples = [out for _ in range(args.batch_size)]
    batch = {key: torch.stack([sample[key] for sample in samples]) for key in out}
    maybe_break("batch", args.break_at)
    print("\n" + "=" * 72)
    print(f"collated batch (B={args.batch_size})")
    print("=" * 72)
    for key, value in batch.items():
        describe(key, value)

    assert batch["images"].shape[0] == args.batch_size
    assert batch["pil_images"].shape[0] == args.batch_size
    assert batch["img_masks"].shape == (args.batch_size, num_cams)
    assert batch["actions"].shape == (args.batch_size, args.chunk_size, args.max_action_dim)

    print("\nDATA PROBE OK")
    print(
        "note: FeatureTransform.apply runs on CPU; no LeRobot, video decoder, "
        "or model weights were needed."
    )


if __name__ == "__main__":
    main()
