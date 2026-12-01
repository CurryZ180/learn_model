"""Small helper for optional breakpoints in the debug scripts.

The debugger is started in the **caller's frame**, so local variables such as
``att`` or ``prefix_embs`` are directly visible.

Usage:
    python debug/03_flow_sandbox.py --break-at mask
    PYTHONBREAKPOINT=ipdb.set_trace python debug/03_flow_sandbox.py --break-at mask

Without ``--break-at`` the scripts run normally.
"""

from __future__ import annotations

import os
import sys
from typing import Iterable


def maybe_break(point: str, points: Iterable[str] | None) -> None:
    if not points:
        return
    points = set(points)
    if "all" not in points and point not in points:
        return

    print(
        f"\n[breakpoint:{point}] "
        "n=next, s=step, c=continue, p expr, pp expr, l=list, w=where, q=quit",
        flush=True,
    )

    frame = sys._getframe(1)
    if os.environ.get("PYTHONBREAKPOINT", "").startswith("ipdb"):
        import ipdb

        ipdb.set_trace(frame)
    else:
        import pdb

        pdb.Pdb().set_trace(frame)
