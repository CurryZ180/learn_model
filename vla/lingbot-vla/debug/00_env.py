#!/usr/bin/env python3
"""Check that the CPU debug environment can import the real model code."""

from __future__ import annotations

import platform
import sys

import torch

import _bootstrap


def main() -> None:
    print("=" * 72)
    print("Python :", sys.version.split()[0])
    print("Platform:", platform.platform())
    print("torch  :", torch.__version__)
    print("threads:", torch.get_num_threads())

    try:
        import transformers

        print("transformers:", transformers.__version__)
    except Exception as exc:  # noqa: BLE001 - diagnostic script
        print("transformers: FAILED ->", repr(exc))

    try:
        import einops

        print("einops :", einops.__version__)
    except Exception as exc:  # noqa: BLE001
        print("einops : FAILED ->", repr(exc))

    try:
        print("cuda available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("cuda device   :", torch.cuda.get_device_name(0))
            print("cuda capability:", torch.cuda.get_device_capability(0))
    except Exception as exc:  # noqa: BLE001 - a broken driver often raises here
        print("cuda check FAILED ->", repr(exc))

    print("-" * 72)
    try:
        flow_matching, depth_head = _bootstrap.import_flow_matching()
        print("FlowMatching       :", flow_matching)
        print("TaskTokenDepthHead :", depth_head)
        print("IMPORT OK")
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print("IMPORT FAILED ->", repr(exc))
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
