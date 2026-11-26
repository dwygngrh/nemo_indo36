# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
# Beginner guide: Calculate depths for the partial-step vertical grid.
"""INDO36 ZPS depth utilities. Uses native T depths and NEMO W-metric recurrence for U/V.

U/V bottom-cell centre depths are reconstructed estimates: NEMO does not store
native gdepu_0/gdepv_0 in the supplied domain files. Do not claim exactness.
"""
import numpy as np


def velocity_depth_from_w_metric(e3w):
    """Integrate U/V W-level scale factors like NEMO depth_e3:e3_to_depth_3d.

    e3w shape: (level, horizontal points...). The last wet level can differ
    from native T-grid ZPS cell-centre placement; caller must retain wet masks.
    """
    e3w = np.asarray(e3w, dtype=np.float64)
    if e3w.ndim < 2 or e3w.shape[0] == 0:
        raise ValueError('Expected (level, horizontal...) W-metric array')
    z = np.empty_like(e3w)
    z[0] = 0.5 * e3w[0]
    for k in range(1, e3w.shape[0]):
        z[k] = z[k - 1] + e3w[k]
    return z
