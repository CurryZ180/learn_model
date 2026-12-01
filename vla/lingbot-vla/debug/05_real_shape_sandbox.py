#!/usr/bin/env python3
"""Run the real source code with the REAL dimensions from your YAML.

Why this script exists
----------------------
``03_flow_sandbox.py`` uses tiny dimensions (hidden=32, 4 image tokens) to make
the data flow easy to read.  That is intentional, but it does not prove that
the real config produces the same shapes as the real model.

This script reads ``configs/vla/*_depth.yaml`` and builds the same sandbox with:

    hidden           = align_params.llm.dim_out             (2048)
    image tokens     = llm.image_token_size ** 2            (8*8 = 64)
    task tokens      = num_task_tokens                      (8)
    depth tokens     = depth.num_backbone_tokens            (256)
    depth dim        = depth.dim_out                        (1024)
    state / action   = train.max_state_dim / max_action_dim (75)
    action chunk     = train.chunk_size                     (50)

Only the VLM internals are replaced by a small deterministic ``FakeVLM``.
Everything else is the real code:

    embed_prefix -> make_att_2d_masks_with_query -> forward
                 -> depth_emb_forward -> _emb_loss -> backward -> optimizer.step

So the *shape contract* is the real one.  Weights are not loaded because
weights change values, not shapes; the slicing/mask/loss graph is identical.

Run:
    python debug/05_real_shape_sandbox.py
    python debug/05_real_shape_sandbox.py --steps 5 --batch-size 1
"""

from __future__ import annotations

import argparse
import types

import torch
import torch.nn as nn
import yaml

import _bootstrap
from _debug import maybe_break


class FakeVLM(nn.Module):
    """Deterministic, trainable stand-in for Qwen2.5-VL.

    Real VLM: 256 patches -> 64 tokens (2x spatial merge) -> hidden 2048.
    Fake VLM: mean-pool groups of 4 patches, then a linear layer.
    """

    def __init__(
        self,
        hidden: int,
        image_tokens: int,
        patch_dim: int,
        num_patches: int,
        vocab_size: int = 1000,
    ):
        super().__init__()
        self.hidden = hidden
        self.image_tokens = image_tokens
        self.num_patches = num_patches
        self.image_proj = nn.Linear(patch_dim, hidden)
        self.lang_embed = nn.Embedding(vocab_size, hidden)

    def embed_image(self, images: torch.Tensor) -> torch.Tensor:
        # images: (B*n, num_patches, patch_dim)
        n, p, d = images.shape
        group = p // self.image_tokens
        if group * self.image_tokens != p:
            raise ValueError(f"cannot pool {p} patches into {self.image_tokens} tokens")
        x = images.reshape(n, self.image_tokens, group, d).mean(dim=2)
        return self.image_proj(x)

    def embed_language_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.lang_embed(tokens)

    def forward(self, inputs_embeds, attention_mask=None, **kwargs):
        # Real convention: ([prefix_hidden, suffix_hidden], past_key_values)
        prefix, suffix = inputs_embeds
        # Surrogate for the expert cross-attending to the VLM prefix.
        suffix = suffix + prefix.mean(dim=1, keepdim=True)
        return [prefix, suffix], None


def build_from_config(config_path: str):
    with open(config_path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    align = cfg["train"]["align_params"]
    llm = align["llm"]
    depth_cfg = align["depth"]
    train = cfg["train"]
    data = cfg["data"]

    dims = types.SimpleNamespace(
        hidden=llm["dim_out"],
        image_tokens=llm["image_token_size"] ** 2,
        num_task_tokens=align["num_task_tokens"],
        num_backbone_tokens=depth_cfg["num_backbone_tokens"],
        depth_dim=depth_cfg["dim_out"],
        max_state_dim=train.get("max_state_dim", 75),
        max_action_dim=train.get("max_action_dim", 75),
        n_action_steps=train.get("chunk_size", 50),
        tokenizer_max_length=train.get("tokenizer_max_length", 72),
        num_views=len(data["cameras"]),
        depth_loss_weight=align.get("depth_loss_weight", 1.0),
        depth_cfg=depth_cfg,
    )
    return dims


def build_sandbox(dims):
    FlowMatching, TaskTokenDepthHead = _bootstrap.import_flow_matching()

    m = FlowMatching.__new__(FlowMatching)
    nn.Module.__init__(m)

    m.config = types.SimpleNamespace(
        max_state_dim=dims.max_state_dim,
        max_action_dim=dims.max_action_dim,
        n_action_steps=dims.n_action_steps,
        proj_width=dims.hidden,
        align_params={"depth_loss_weight": dims.depth_loss_weight},
        separate_time_proj=False,
        use_cache=False,
        adanorm_time=False,
    )
    m.steps = 0

    m.qwenvl_with_expert = FakeVLM(
        hidden=dims.hidden,
        image_tokens=dims.image_tokens,
        patch_dim=1176,  # 3 * 2 * 14 * 14, Qwen2.5-VL 224x224
        num_patches=256,  # (224 // 14) ** 2
    )
    m.num_task_tokens = dims.num_task_tokens
    m.llm_image_token_size = int(dims.image_tokens**0.5)
    m.depth_token_size = int(dims.num_backbone_tokens**0.5)
    m.align_type = "query"
    m.model_type = "MoRGBD"
    m.use_depth_align = True

    m.depth_align_embs = nn.Parameter(
        torch.randn(dims.num_backbone_tokens, dims.hidden)
    )
    m.depth_align_head = TaskTokenDepthHead(
        dims.depth_cfg, llm_hidden_size=dims.hidden
    )

    m.state_proj = nn.Linear(dims.max_state_dim, dims.hidden)
    m.action_in_proj = nn.Linear(dims.max_action_dim, dims.hidden)
    m.action_out_proj = nn.Linear(dims.hidden, dims.max_action_dim)
    m.action_time_mlp_in = nn.Linear(dims.hidden * 2, dims.hidden)
    m.action_time_mlp_out = nn.Linear(dims.hidden, dims.hidden)

    for name in (
        "embed_prefix",
        "embed_suffix",
        "forward",
        "depth_emb_forward",
        "_emb_loss",
        "make_att_2d_masks_with_query",
        "sample_time",
    ):
        setattr(m, name, types.MethodType(getattr(FlowMatching, name), m))

    return m


def make_batch(dims, batch_size: int, seed: int):
    torch.manual_seed(seed)
    b, v = batch_size, dims.num_views
    return {
        "images": torch.randn(b, v, 256, 1176),
        "img_masks": torch.ones(b, v, dtype=torch.bool),
        "lang_tokens": torch.randint(0, 1000, (b, dims.tokenizer_max_length)),
        "lang_masks": torch.ones(b, dims.tokenizer_max_length, dtype=torch.bool),
        "state": torch.randn(b, dims.max_state_dim),
        "actions": torch.randn(b, dims.n_action_steps, dims.max_action_dim),
        "depth_targets": torch.randn(
            b * v, dims.num_backbone_tokens, dims.depth_dim
        ),
    }


def grad_norm(obj) -> float:
    if isinstance(obj, torch.Tensor):
        if obj.grad is None:
            return 0.0
        return obj.grad.detach().float().pow(2).sum().item() ** 0.5
    total = 0.0
    for param in obj.parameters():
        if param.grad is not None:
            total += param.grad.detach().float().pow(2).sum().item()
    return total**0.5


def print_dims(dims) -> None:
    prefix_len = (
        dims.num_views * dims.image_tokens
        + dims.num_views * dims.num_task_tokens
        + dims.tokenizer_max_length
    )
    print("=" * 72)
    print("dims from config")
    print("=" * 72)
    print(f"num_views          : {dims.num_views}")
    print(f"hidden             : {dims.hidden}")
    print(f"image tokens/view  : {dims.image_tokens}")
    print(f"task tokens/view   : {dims.num_task_tokens}")
    print(f"depth tokens       : {dims.num_backbone_tokens}")
    print(f"depth dim          : {dims.depth_dim}")
    print(f"max_state_dim      : {dims.max_state_dim}")
    print(f"max_action_dim     : {dims.max_action_dim}")
    print(f"n_action_steps     : {dims.n_action_steps}")
    print(f"lang length        : {dims.tokenizer_max_length}")
    print(f"prefix length      : {prefix_len}")

    expected = 3 * 64 + 3 * 8 + 72
    if prefix_len != expected:
        print(f"WARNING: expected real prefix {expected}, got {prefix_len}")
    else:
        print(f"prefix matches real source layout ({expected})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/vla/robotwin_load20000h_depth.yaml"
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-backward", action="store_true")
    parser.add_argument(
        "--break-at",
        nargs="*",
        choices=["batch", "forward", "loss", "backward", "step", "all"],
        default=None,
        help="enter pdb/ipdb at the named point(s)",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    dims = build_from_config(args.config)
    print_dims(dims)

    m = build_sandbox(dims)
    batch = make_batch(dims, args.batch_size, args.seed)

    print("\n[input shapes]")
    for key, value in batch.items():
        print(f"  {key:14s} {tuple(value.shape)!s:24s} {value.dtype}")
    maybe_break("batch", args.break_at)

    maybe_break("forward", args.break_at)
    print("\n[one training step: forward]")
    losses, loss_depth_weighted, depth_preds = m.forward(
        batch["images"],
        batch["img_masks"],
        batch["lang_tokens"],
        batch["lang_masks"],
        batch["state"],
        batch["actions"],
        vlm_causal=False,
        loss_type="fm",
        depth_targets=batch["depth_targets"],
    )
    loss_vla = losses.mean()
    total = loss_vla + loss_depth_weighted

    print("  vla losses          :", tuple(losses.shape))
    print("  depth_preds         :", tuple(depth_preds.shape))
    print("  depth target        :", tuple(batch["depth_targets"].shape))
    print(
        "  depth loss raw      :",
        (loss_depth_weighted / dims.depth_loss_weight).item(),
    )
    print("  depth loss weighted :", loss_depth_weighted.item())
    print("  vla loss            :", loss_vla.item())
    print("  total loss          :", total.item())
    maybe_break("loss", args.break_at)

    assert tuple(losses.shape) == (
        args.batch_size,
        dims.n_action_steps,
        dims.max_action_dim,
    )
    assert tuple(depth_preds.shape) == (
        args.batch_size * dims.num_views,
        dims.num_backbone_tokens,
        dims.depth_dim,
    )
    assert tuple(depth_preds.shape) == tuple(batch["depth_targets"].shape)

    if args.no_backward:
        print("\nREAL-SHAPE FORWARD OK (backward skipped)")
        return

    maybe_break("backward", args.break_at)
    total.backward()
    print("\n[grad norms after one backward]")
    print(f"  depth_align_embs (Q_t) : {grad_norm(m.depth_align_embs):.4e}")
    print(f"  depth_align_head (Proj): {grad_norm(m.depth_align_head):.4e}")
    print(f"  FakeVLM image_proj     : {grad_norm(m.qwenvl_with_expert.image_proj):.4e}")
    print(f"  FakeVLM lang_embed     : {grad_norm(m.qwenvl_with_expert.lang_embed):.4e}")
    assert m.depth_align_embs.grad is not None
    assert any(p.grad is not None for p in m.depth_align_head.parameters())

    if args.steps <= 0:
        print("\nREAL-SHAPE FORWARD/BACKWARD OK")
        return

    print(f"\n[{args.steps} optimizer steps, batch is fixed]")
    params = [p for p in m.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    for step in range(1, args.steps + 1):
        if step == 1:
            maybe_break("step", args.break_at)
        optimizer.zero_grad(set_to_none=True)
        losses, loss_depth_weighted, _ = m.forward(
            batch["images"],
            batch["img_masks"],
            batch["lang_tokens"],
            batch["lang_masks"],
            batch["state"],
            batch["actions"],
            vlm_causal=False,
            loss_type="fm",
            depth_targets=batch["depth_targets"],
        )
        loss_vla = losses.mean()
        total = loss_vla + loss_depth_weighted
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        print(
            f"  step {step:2d} | vla {loss_vla.item():.4f}"
            f" | depth_raw {(loss_depth_weighted / dims.depth_loss_weight).item():.4f}"
            f" | total {total.item():.4f}"
        )

    print("\nREAL-SHAPE TRAIN STEP OK")
    print("note: FakeVLM is random, so only the *mechanics* are meaningful.")


if __name__ == "__main__":
    main()
