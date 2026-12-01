"""EBB&Flow cell classes.

ebbf labels every cell nucleus_anchored, denovo or fragment (`cell_category`).
The analyses use three classes:

    anchored  attached to a segmented nucleus
    denovo    not nucleus-anchored, with n_tx >= DENOVO_MIN_NTX
    fragment  not nucleus-anchored, with n_tx <  DENOVO_MIN_NTX
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ANCHORED = "anchored"
DENOVO = "denovo"
FRAGMENT = "fragment"
CELL_CLASSES = (ANCHORED, DENOVO, FRAGMENT)

# ebbf's cell_category values; the anchored one is ANCHORED_LABELS.
EBBF_CATEGORIES = frozenset({"nucleus_anchored", "denovo", "fragment"})
ANCHORED_LABELS = frozenset({"nucleus_anchored"})

# Below ~50 transcripts neither anchored nor de novo cells can be typed
# reliably, so this is a hygiene floor rather than a de-novo-specific cut.
DENOVO_MIN_NTX = 50

CELL_CLASS_COL = "cell_class"


def is_anchored(cell_category) -> np.ndarray:
    """Boolean mask: the cell is nucleus-anchored."""
    cat = pd.Series(cell_category).astype(str)
    unknown = set(cat.unique()) - EBBF_CATEGORIES
    if unknown:
        raise ValueError(f"unknown EBB&Flow cell_category values {sorted(unknown)}; "
                         f"expected {sorted(EBBF_CATEGORIES)}")
    return cat.isin(ANCHORED_LABELS).to_numpy()


def cell_class(cell_category, n_tx, min_denovo_ntx: float = DENOVO_MIN_NTX) -> np.ndarray:
    """Per-cell class (ANCHORED / DENOVO / FRAGMENT)."""
    anchored = is_anchored(cell_category)
    big = np.asarray(n_tx) >= min_denovo_ntx
    return np.where(anchored, ANCHORED, np.where(big, DENOVO, FRAGMENT))
