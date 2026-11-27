"""fblp: Facebook friend recommendation as leakage-safe link prediction."""

import os
import sys

MPS_FALLBACK_VAR = "PYTORCH_ENABLE_MPS_FALLBACK"

# PyTorch reads this variable once, while it is being imported, so it has to be set
# before the first ``import torch``. A value chosen by the user is never overridden.
MPS_FALLBACK_TOO_LATE = "torch" in sys.modules and MPS_FALLBACK_VAR not in os.environ
os.environ.setdefault(MPS_FALLBACK_VAR, "1")

__version__ = "0.1.0"
