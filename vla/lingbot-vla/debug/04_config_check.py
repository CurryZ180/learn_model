#!/usr/bin/env python3
"""Check a training YAML against the hard-coded assumptions in the model.

The depth-distillation code hardcodes several numbers.  This script makes
them explicit so a config change cannot silently break the tensor slicing:

    cameras == 3
    depth.num_backbone_tokens % num_task_tokens == 0
    depth.token_size ** 2 == depth.num_backbone_tokens
    llm.image_token_size ** 2 == 64

Usage:
    python debug/04_config_check.py
    python debug/04_config_check.py --config configs/vla/real_load20000h_depth.yaml
    python debug/04_config_check.py --config /path/to/lingbot-vla-v2/configs/vla/robotwin/robotwin.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def check_config(path: Path) -> bool:
    print("=" * 72)
    print(path)
    print("=" * 72)

    with path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    model = cfg.get("model", {}) or {}
    data = cfg.get("data", {}) or {}
    train = cfg.get("train", {}) or {}

    cameras = data.get("cameras", []) or []
    align = train.get("align_params", {}) or {}

    print("model.model_path       :", model.get("model_path"))
    print("model.tokenizer_path   :", model.get("tokenizer_path"))
    print("data.train_path        :", data.get("train_path"))
    print("data.cameras           :", cameras, f"({len(cameras)})")
    print("train.micro_batch_size :", train.get("micro_batch_size"))
    print("train.align_params     :", "present" if align else "MISSING (depth disabled)")

    if not align:
        print("\nNo depth distillation in this config; nothing else to check.")
        return True

    mode = align.get("mode")
    num_task_tokens = align.get("num_task_tokens")
    llm = align.get("llm", {}) or {}
    depth = align.get("depth", {}) or {}

    print("\nalign.mode             :", mode)
    print("align.num_task_tokens  :", num_task_tokens)
    print("align.depth_loss_weight:", align.get("depth_loss_weight"))
    print("llm.dim_out            :", llm.get("dim_out"))
    print("llm.image_token_size   :", llm.get("image_token_size"))
    print("depth.model_type       :", depth.get("model_type"))
    print("depth.num_backbone_tokens:", depth.get("num_backbone_tokens"))
    print("depth.token_size       :", depth.get("token_size"))
    print("depth.dim_out          :", depth.get("dim_out"))
    print("depth.use_future_depth :", depth.get("use_future_depth", False))

    assert len(cameras) == 3, f"v1 hardcodes 3 views, got {len(cameras)}"
    assert mode == "query", f"only mode=query is implemented, got {mode!r}"
    assert depth.get("model_type") == "MoRGBD", (
        f"only LingBot-Depth (MoRGBD) is implemented, got {depth.get('model_type')!r}"
    )
    assert num_task_tokens and num_task_tokens > 0
    assert depth.get("num_backbone_tokens") % num_task_tokens == 0, (
        "num_backbone_tokens must be divisible by num_task_tokens"
    )
    assert depth.get("token_size") ** 2 == depth.get("num_backbone_tokens"), (
        "token_size must describe the backbone token grid, e.g. 16*16 == 256"
    )
    assert llm.get("image_token_size") ** 2 == 64, (
        "depth_emb_forward slices image tokens as (image_token_size**2)=64"
    )
    assert float(align.get("depth_loss_weight", 0)) > 0

    print("\nCONFIG CHECK OK")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        nargs="+",
        default=[
            "configs/vla/robotwin_load20000h.yaml",
            "configs/vla/robotwin_load20000h_depth.yaml",
            "configs/vla/real_load20000h_depth.yaml",
        ],
    )
    args = parser.parse_args()

    for raw in args.config:
        check_config(Path(raw))


if __name__ == "__main__":
    main()
