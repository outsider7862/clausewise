"""Resolve where heavy artifacts live (datasets, checkpoints, indexes, caches).

Everything large goes under DATA_ROOT so it survives Colab session resets:
  * DATA_ROOT env var, if set
  * /content/drive/MyDrive/ds462 when running on Colab with Drive mounted
  * <repo>/data otherwise (local CPU development and smoke tests)
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COLAB_DATA_ROOT = Path("/content/drive/MyDrive/ds462")


def on_colab() -> bool:
    import sys
    return "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules


def data_root() -> Path:
    env = os.environ.get("DATA_ROOT")
    if env:
        root = Path(env)
    elif on_colab():
        root = COLAB_DATA_ROOT
    else:
        root = REPO_ROOT / "data"
    root.mkdir(parents=True, exist_ok=True)
    return root


def subdir(*parts: str) -> Path:
    """Return (and create) a sub-directory of DATA_ROOT, e.g. subdir('raw', 'manual')."""
    p = data_root().joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def results_dir(*parts: str) -> Path:
    """Committed results live in the repo, not in DATA_ROOT."""
    p = REPO_ROOT.joinpath("results", *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
