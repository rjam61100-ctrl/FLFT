"""One-command launcher for the FLFT CLI.

Usage:
    python run.py               # Interactive wizard
    python run.py train ...     # Scriptable training with live monitor
    python run.py export ...    # Export adapter to HF package or GGUF
    python run.py inspect-gguf <file.gguf>
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from flft.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
