"""Centralised path configuration.

The experiments were originally driven by per-machine absolute paths.  For
public release every path is derived from two environment variables instead:

``AMP_MIC_BASE``
    Directory that holds the per-species experiment folders
    (``Linear_experiments/``, ``SA_experiments/``, ``PA_experiments/``,
    ``KP_experiments/``) and their embedding caches.
    Defaults to the repository root.

``AMP_MIC_WORK``
    Directory for generated artefacts (splits, tuning grids, test results).
    Defaults to ``$AMP_MIC_BASE/AMP_MIC_ESM2_final``.

Nothing here needs to be edited to reproduce the paper: set the two
variables, or simply place the data folders next to this repository.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

BASE = Path(os.environ.get("AMP_MIC_BASE", REPO_ROOT)).resolve()
WORK = Path(os.environ.get("AMP_MIC_WORK", BASE / "AMP_MIC_ESM2_final")).resolve()

SPECIES = ("EC", "SA", "PA", "KP")

#: Folder holding each species' cached ESM-2 embeddings.
EXPERIMENT_DIRS = {
    "EC": "Linear_experiments",
    "SA": "SA_experiments",
    "PA": "PA_experiments",
    "KP": "KP_experiments",
}


def embedding_cache(species: str) -> Path:
    """Return the directory containing ``embeddings.npy`` for *species*."""
    return BASE / EXPERIMENT_DIRS[species] / "cache"


__all__ = ["REPO_ROOT", "BASE", "WORK", "SPECIES", "EXPERIMENT_DIRS", "embedding_cache"]
