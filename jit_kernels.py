# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
# Beginner guide: Compiled numerical loops for speed. Keep these calculations unchanged unless testing the model.
"""Memory-bounded Numba kernels for NEMO preprocessing.
Preserves linear vertical interpolation and constant endpoint extrapolation.
"""
import os
import config
os.environ.setdefault("NUMBA_NUM_THREADS", str(max(int(config.BOUNDARY_NUMBA_THREADS), int(config.INITIAL_NUMBA_THREADS_PER_WORKER))))
import numpy as np
from numba import njit, prange, set_num_threads

@njit(parallel=True, cache=True)
def _vertical(depth, values, target, wet, output, invalid):
    nz, nc = target.shape
    ns = depth.size
    for c in prange(nc):
        active = False
        for k in range(nz):
            if wet[k, c]:
                active = True
                break
        if not active:
            continue
        zz = np.empty(ns, dtype=np.float64)
        vv = np.empty(ns, dtype=np.float64)
        n = 0
        for k in range(ns):
            if np.isfinite(depth[k]) and np.isfinite(values[k,c]):
                z = depth[k]
                v = values[k,c]
                j = n
                while j > 0 and zz[j-1] > z:
                    zz[j] = zz[j-1]
                    vv[j] = vv[j-1]
                    j -= 1
                zz[j] = z
                vv[j] = v
                n += 1
        if n == 0:
            invalid[c] = 1
            continue
        for k in range(nz):
            if not wet[k,c]:
                continue
            z = target[k,c]
            if n == 1 or z <= zz[0]:
                v = vv[0]
            elif z >= zz[n-1]:
                v = vv[n-1]
            else:
                lo = 0
                hi = n - 1
                while hi - lo > 1:
                    mid = (hi + lo) // 2
                    if zz[mid] <= z:
                        lo = mid
                    else:
                        hi = mid
                if zz[hi] == zz[lo]:
                    v = vv[hi]
                else:
                    f = (z - zz[lo]) / (zz[hi] - zz[lo])
                    v = vv[lo] + f * (vv[hi] - vv[lo])
            output[k,c] = v

def vertical_interpolate(depth, values, target, wet, threads=1):
    set_num_threads(max(1, int(threads)))
    depth = np.ascontiguousarray(depth, dtype=np.float64).reshape(-1)
    values = np.ascontiguousarray(values, dtype=np.float64)
    target = np.ascontiguousarray(target, dtype=np.float64)
    wet = np.ascontiguousarray(wet, dtype=np.bool_)
    if values.ndim != 2 or target.shape != wet.shape or values.shape != (depth.size, target.shape[1]):
        raise ValueError('Vertical interpolation input dimensions are inconsistent')
    out = np.zeros(target.shape, dtype=np.float32)
    invalid = np.zeros(target.shape[1], dtype=np.uint8)
    _vertical(depth, values, target, wet, out, invalid)
    bad = np.flatnonzero(invalid)
    if bad.size:
        raise ValueError(f'No valid source vertical profile at wet column {int(bad[0])}')
    return out
