"""Shared bootstrap for the CPU-only LingBot-VLA debug scripts.

Why this file exists
--------------------
The real training stack imports ``lerobot`` and executes
``lingbotvla/models/__init__.py`` at import time.  Both pull in a lot of
training-only machinery (diffusers loaders, distributed helpers, ...).
For shape/loss debugging we do not need any of it, so we:

1. inject a tiny ``lerobot`` stub before importing the model file;
2. register ``lingbotvla.models`` with its real ``__path__`` so Python
   skips the heavy ``__init__.py`` but can still find the real modules;
3. load ``vla_data.transform`` / ``vla_data.utils`` directly, bypassing
   ``lingbotvla/data/__init__.py``.

Nothing here changes the repository code.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def install_lerobot_stub() -> None:
    """Install the minimal lerobot surface used by modeling_lingbot_vla.py."""
    if "lerobot.policies.pretrained" in sys.modules:
        return

    import torch

    lerobot = types.ModuleType("lerobot")
    policies = types.ModuleType("lerobot.policies")
    pi0 = types.ModuleType("lerobot.policies.pi0")
    pi0_config = types.ModuleType("lerobot.policies.pi0.configuration_pi0")
    pretrained = types.ModuleType("lerobot.policies.pretrained")

    class PI0Config:  # only used as a base class in this debug harness
        pass

    class PreTrainedPolicy(torch.nn.Module):
        def __init__(self, config=None, *args, **kwargs):
            super().__init__()
            self.config = config

    pi0_config.PI0Config = PI0Config
    pretrained.PreTrainedPolicy = PreTrainedPolicy

    lerobot.policies = policies
    policies.pi0 = pi0
    policies.pretrained = pretrained
    pi0.configuration_pi0 = pi0_config

    sys.modules.update(
        {
            "lerobot": lerobot,
            "lerobot.policies": policies,
            "lerobot.policies.pi0": pi0,
            "lerobot.policies.pi0.configuration_pi0": pi0_config,
            "lerobot.policies.pretrained": pretrained,
        }
    )


def bypass_models_package_init() -> None:
    """Let ``lingbotvla.models`` resolve submodules without running its __init__."""
    import lingbotvla  # noqa: F401  (ensures the top-level package is importable)

    current = sys.modules.get("lingbotvla.models")
    if current is not None and getattr(current, "__path__", None):
        return

    models = types.ModuleType("lingbotvla.models")
    models.__path__ = [str(REPO_ROOT / "lingbotvla" / "models")]
    sys.modules["lingbotvla.models"] = models


def import_flow_matching():
    """Import the real FlowMatching and TaskTokenDepthHead on CPU."""
    install_lerobot_stub()
    bypass_models_package_init()

    modeling = importlib.import_module("lingbotvla.models.vla.pi0.modeling_lingbot_vla")
    depth_head = importlib.import_module(
        "lingbotvla.models.vla.vision_models.align_heads.depth_head"
    )
    return modeling.FlowMatching, depth_head.TaskTokenDepthHead


def load_vla_data_modules():
    """Load vla_data.transform/utils without executing lingbotvla.data.__init__."""
    pkg_name = "_lb_vla_data"
    if f"{pkg_name}.utils" in sys.modules:
        return sys.modules[f"{pkg_name}.utils"]

    src = REPO_ROOT / "lingbotvla" / "data" / "vla_data"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(src)]
    sys.modules[pkg_name] = pkg

    for name in ("transform", "utils"):
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.{name}", src / f"{name}.py")
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {src / (name + '.py')}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[f"{pkg_name}.{name}"] = module
        spec.loader.exec_module(module)

    return sys.modules[f"{pkg_name}.utils"]
