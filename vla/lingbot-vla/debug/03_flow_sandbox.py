#!/usr/bin/env python3
"""CPU sandbox for the LingBot-VLA depth-distillation data flow.

This is the most useful debug script on a laptop.  It bypasses
``FlowMatching.__init__`` (which would build a 3B Qwen model and require
flash-attn) but reuses the **real** methods:

    embed_prefix
    make_att_2d_masks_with_query
    depth_emb_forward
    _emb_loss
    forward

The VLM is replaced by ``FakeVLM``, which returns random hidden states with
the same shapes as the real model.  That is enough to verify:

  * where the 3x task queries enter the prefix;
  * how the per-view attention mask isolates each camera;
  * how ``depth_emb_forward`` slices image/query tokens;
  * that ``Proj = TaskTokenDepthHead`` maps to the teacher dimension;
  * that the loss backpropagates into the queries and the projection head;
  * that teacher targets are detached.

Run:
    conda activate lingbot-debug
    cd lingbot-vla
    python debug/03_flow_sandbox.py
"""

from __future__ import annotations

import argparse
import importlib
import types

import torch
import torch.nn as nn

import _bootstrap
from _debug import maybe_break


class FakeVLM(nn.Module):
    """Minimal stand-in for QwenvlWithExpertModel.

    ``embed_prefix`` only needs these three methods.  ``forward`` mirrors the
    real return convention:

        (outputs_embeds, past_key_values)
        outputs_embeds = [prefix_hidden, suffix_hidden]

    The real model unpacks it as:
        (outputs_embeds, suffix_out), _ = self.qwenvl_with_expert.forward(...)
    """

    def __init__(self, hidden: int, image_tokens: int):
        super().__init__()
        self.hidden = hidden
        self.image_tokens = image_tokens
        self.last_image_emb: torch.Tensor | None = None
        self.last_lang_emb: torch.Tensor | None = None

    def embed_image(self, images: torch.Tensor) -> torch.Tensor:
        out = torch.randn(
            images.shape[0], self.image_tokens, self.hidden, requires_grad=True
        )
        self.last_image_emb = out
        return out

    def embed_language_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        out = torch.randn(
            tokens.shape[0], tokens.shape[1], self.hidden, requires_grad=True
        )
        self.last_lang_emb = out
        return out

    def forward(self, inputs_embeds, attention_mask=None, **kwargs):
        prefix, suffix = inputs_embeds
        # Surrogate for the expert cross-attending to the VLM prefix.  The real
        # model does this inside every Qwen2 layer; here a prefix mean is enough
        # to make gradients flow back into the VLM-side embeddings.
        suffix = suffix + prefix.mean(dim=1, keepdim=True)
        return [prefix, suffix], None


def build_sandbox(args):
    FlowMatching, TaskTokenDepthHead = _bootstrap.import_flow_matching()

    m = FlowMatching.__new__(FlowMatching)  # skip __init__: no 3B model
    nn.Module.__init__(m)

    m.config = types.SimpleNamespace(
        max_state_dim=args.max_state_dim,
        max_action_dim=args.max_action_dim,
        n_action_steps=args.n_action_steps,
        proj_width=args.hidden,
        align_params={"depth_loss_weight": 0.004},
        separate_time_proj=False,
        use_cache=False,
        adanorm_time=False,
    )
    m.steps = 0

    m.qwenvl_with_expert = FakeVLM(args.hidden, args.image_token_size**2)
    m.num_task_tokens = args.num_task_tokens
    m.llm_image_token_size = args.image_token_size
    m.depth_token_size = int(args.num_backbone_tokens**0.5)
    m.align_type = "query"
    m.model_type = "MoRGBD"
    m.use_depth_align = True

    # Q_t: learnable queries, one per teacher depth token
    m.depth_align_embs = nn.Parameter(
        torch.randn(args.num_backbone_tokens, args.hidden)
    )
    # Proj: cross-attention resampler -> teacher dimension
    m.depth_align_head = TaskTokenDepthHead(
        {
            "num_backbone_tokens": args.num_backbone_tokens,
            "dim_out": args.depth_dim,
            "num_layers": 1,
            "num_heads": 2,
            "dim_head": 16,
            "ff_mult": 1,
        },
        llm_hidden_size=args.hidden,
    )

    m.state_proj = nn.Linear(args.max_state_dim, args.hidden)
    m.action_in_proj = nn.Linear(args.max_action_dim, args.hidden)
    m.action_out_proj = nn.Linear(args.hidden, args.max_action_dim)
    m.action_time_mlp_in = nn.Linear(args.hidden * 2, args.hidden)
    m.action_time_mlp_out = nn.Linear(args.hidden, args.hidden)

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


def make_inputs(args):
    B, V = args.batch_size, args.num_views
    # 4-D images hit the "(b n l d) -> (b n) l d" branch in embed_prefix,
    # matching the real collated pixel_values (B, n, num_patches, patch_dim).
    images = torch.randn(B, V, 3, 8)
    img_masks = torch.ones(B, V, dtype=torch.bool)
    lang_tokens = torch.randint(0, 100, (B, args.lang_len))
    lang_masks = torch.ones(B, args.lang_len, dtype=torch.bool)
    state = torch.randn(B, args.max_state_dim)
    actions = torch.randn(B, args.n_action_steps, args.max_action_dim)
    depth_targets = torch.randn(
        B * V, args.num_backbone_tokens, args.depth_dim, requires_grad=True
    )
    return images, img_masks, lang_tokens, lang_masks, state, actions, depth_targets


def inspect_prefix_and_mask(m, images, img_masks, lang_tokens, lang_masks, args):
    prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(
        images, img_masks, lang_tokens, lang_masks, vlm_causal=False, label=None
    )
    print("\n[embed_prefix]")
    print("  prefix_embs    :", tuple(prefix_embs.shape))
    print("  prefix_pad_mask:", tuple(prefix_pad_masks.shape))
    print("  prefix_att_mask:", tuple(prefix_att_masks.shape))
    maybe_break("prefix", args.break_at)

    P = args.image_token_size**2
    T = args.num_task_tokens
    q_start = 3 * P
    q_end = q_start + 3 * T

    utils = importlib.import_module("lingbotvla.models.vla.pi0.utils")
    att = utils.make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    att = m.make_att_2d_masks_with_query(att, prefix_pad_masks.shape[-1], img_masks)

    print("\n[attention mask, batch 0]")
    print(f"  layout: [img x3: 0:{q_start}] [query x3: {q_start}:{q_end}] [lang: {q_end}:]")
    for view in range(3):
        row = q_start + view * T
        cols = torch.nonzero(att[0, row], as_tuple=False).flatten().tolist()
        print(f"  query row {row:2d} (view {view}) -> columns {cols}")

    # View 0 query may only see view 0 image tokens and itself.
    expected = set(range(0, P)) | set(range(q_start, q_start + T))
    actual = set(torch.nonzero(att[0, q_start], as_tuple=False).flatten().tolist())
    assert actual == expected, f"view-0 query mask mismatch: {actual} != {expected}"

    # Language tokens must not read the query block.
    text_block = att[0, q_end:, q_start:q_end]
    assert not text_block.any(), "language tokens can see depth queries"

    maybe_break("mask", args.break_at)
    return prefix_embs, att


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-views", type=int, default=3)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--image-token-size", type=int, default=2)
    parser.add_argument("--num-task-tokens", type=int, default=2)
    parser.add_argument("--num-backbone-tokens", type=int, default=4)
    parser.add_argument("--depth-dim", type=int, default=8)
    parser.add_argument("--n-action-steps", type=int, default=4)
    parser.add_argument("--max-state-dim", type=int, default=8)
    parser.add_argument("--max-action-dim", type=int, default=8)
    parser.add_argument("--lang-len", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-backward", action="store_true")
    parser.add_argument(
        "--break-at",
        nargs="*",
        choices=["build", "prefix", "mask", "forward", "depth", "loss", "backward", "all"],
        default=None,
        help="enter pdb/ipdb at the named point(s)",
    )
    args = parser.parse_args()

    if args.num_views != 3:
        raise SystemExit("v1 hardcodes 3 views in embed_prefix/depth_emb_forward")
    if args.num_backbone_tokens % args.num_task_tokens != 0:
        raise SystemExit("num_backbone_tokens must be divisible by num_task_tokens")
    if int(args.num_backbone_tokens**0.5) ** 2 != args.num_backbone_tokens:
        raise SystemExit("this sandbox expects num_backbone_tokens to be a square")

    torch.manual_seed(args.seed)
    m = build_sandbox(args)
    images, img_masks, lang_tokens, lang_masks, state, actions, depth_targets = make_inputs(args)
    maybe_break("build", args.break_at)

    inspect_prefix_and_mask(m, images, img_masks, lang_tokens, lang_masks, args)

    maybe_break("forward", args.break_at)
    print("\n[FlowMatching.forward]")
    losses, loss_depth, depth_preds = m.forward(
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        actions,
        vlm_causal=False,
        loss_type="fm",
        depth_targets=depth_targets,
    )
    print("  vla losses  :", tuple(losses.shape))
    print("  depth_preds :", tuple(depth_preds.shape))
    print("  depth loss  :", loss_depth.item())
    maybe_break("depth", args.break_at)
    maybe_break("loss", args.break_at)

    assert losses.shape == (args.batch_size, args.n_action_steps, args.max_action_dim)
    assert depth_preds.shape == (args.batch_size * 3, args.num_backbone_tokens, args.depth_dim)
    assert loss_depth.ndim == 0 and torch.isfinite(loss_depth)

    if args.no_backward:
        print("\nSANDBOX FORWARD OK (backward skipped)")
        return

    total = losses.mean() + loss_depth
    maybe_break("backward", args.break_at)
    total.backward()

    print("\n[gradients after backward]")
    checks = {
        "depth_align_embs (Q_t)": m.depth_align_embs.grad is not None,
        "depth_align_head (Proj)": any(
            p.grad is not None for p in m.depth_align_head.parameters()
        ),
        "FakeVLM image embedding": m.qwenvl_with_expert.last_image_emb is not None
        and m.qwenvl_with_expert.last_image_emb.grad is not None,
        "FakeVLM language embedding": m.qwenvl_with_expert.last_lang_emb is not None
        and m.qwenvl_with_expert.last_lang_emb.grad is not None,
        "teacher target detached": depth_targets.grad is None,
    }
    for name, ok in checks.items():
        print(f"  {name:32s}: {'OK' if ok else 'MISSING'}")
        assert ok, name

    print("\nSANDBOX OK")
    print("formula: L_distill = E|Proj(Q_t) - D_t|")
    print("  Q_t      -> depth_align_embs")
    print("  D_t      -> depth_targets (detached)")
    print("  Proj(.)  -> TaskTokenDepthHead / TaskTokenResampler")
    print("  loss     -> _emb_loss -> smooth_l1_loss")


if __name__ == "__main__":
    main()
