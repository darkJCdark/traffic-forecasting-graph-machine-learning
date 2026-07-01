"""Environment compatibility shims for importing STD-MAE's bundled code
under OUR torch 2.12 / numpy 2.4 environment (STD-MAE's own requirements.txt
pins torch==1.13.1 / numpy==1.21.5 / easy_torch==1.2.12).

Verified by direct import testing (not assumed):
- basicts (bundled BasicTS copy) and stdmae's own archs/runners/data all
  import and run cleanly under torch 2.12 / numpy 2.4 / easytorch 1.3.3 --
  no deprecated numpy aliases (np.float etc.) or removed torch APIs in the
  code paths we use. No environment downgrade needed.
- The ONE real blocker: `stdmae/stdmae_arch/mask/mask.py` does
  `from timm.models.vision_transformer import trunc_normal_`, and importing
  `timm` at all transitively imports `torchvision`, whose compiled ops
  (`torchvision::nms`) don't match our torch build
  (`RuntimeError: operator torchvision::nms does not exist`). We only need
  the one `trunc_normal_` function, which is just a thin wrapper around
  `torch.nn.init.trunc_normal_` (present natively in our torch version) --
  so we inject fake `timm`/`timm.models`/`timm.models.vision_transformer`
  modules into sys.modules exposing that one function, bypassing the
  torchvision import chain entirely. This is a compatibility shim for a
  broken import, not a change to STD-MAE's architecture/hyperparameters.
- `positional_encodings==6.0.1` (pinned) wasn't installed at all; added via
  `uv add positional_encodings` (resolved to 6.0.3, works fine -- it's a
  small standalone package unrelated to the torch/torchvision conflict).
"""

import sys
import types

import torch.nn.init as _init

from ..preprocessor.protocol import REPO_ROOT

STDMAE_ROOT = REPO_ROOT / "external" / "STD-MAE"

_SHIMMED = False


def setup_stdmae_imports() -> None:
    global _SHIMMED
    if not _SHIMMED:
        fake_vit = types.ModuleType("timm.models.vision_transformer")
        fake_vit.trunc_normal_ = _init.trunc_normal_
        fake_models = types.ModuleType("timm.models")
        fake_timm = types.ModuleType("timm")
        sys.modules["timm"] = fake_timm
        sys.modules["timm.models"] = fake_models
        sys.modules["timm.models.vision_transformer"] = fake_vit
        _SHIMMED = True

    if str(STDMAE_ROOT) not in sys.path:
        sys.path.insert(0, str(STDMAE_ROOT))
