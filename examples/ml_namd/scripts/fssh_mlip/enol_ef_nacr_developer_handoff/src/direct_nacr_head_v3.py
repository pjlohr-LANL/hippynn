"""Compatibility imports for legacy checkpoints loaded from the FSSH predictor directory."""

import sys as _sys
from pathlib import Path as _Path

# Make training's sibling imports (including joint_state_nacr_loss) available to pickle.
_scripts = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_scripts / "training"), str(_scripts)]

from training.direct_nacr_head_v3 import DirectScaledNACRV3Layer, DirectScaledNACRV3Node, V3_MODES  # noqa: E402,F401,F403
