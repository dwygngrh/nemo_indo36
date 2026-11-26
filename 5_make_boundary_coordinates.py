#!/usr/bin/env python3
# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
# Beginner guide: Run this processing step after its required input files are ready. Read the configuration in config.py first.

import logging
import time
from pathlib import Path

import numpy as np
from netCDF4 import Dataset
import config

LOG = logging.getLogger('make_boundary')


def rmdup(seq):
    """Remove duplicates while retaining the first occurrence (reference behavior)."""
    seen = set()
    result = []
    indices = []
    for index, point in enumerate(seq):
        if point not in seen:
            seen.add(point)
            result.append(point)
            indices.append(index)
    return result, indices


def build():
    start = time.monotonic()
    filemask = Path(config.MESH_MASK)
    fileout = Path(config.COORDINATES_BDY)
    nbrim = int(config.RIM_WIDTH)
    if nbrim < 1:
        raise ValueError('RIM_WIDTH must be >= 1')
    if not filemask.is_file():
        raise FileNotFoundError(filemask)
    LOG.info('Reference: Jouanno / Morvan (2019) bdy_create_coordinates.py')
    LOG.info('Input mesh_mask=%s output=%s nbrim=%d', filemask, fileout, nbrim)
    LOG.info('Existing output will be replaced after successful generation')

    with Dataset(filemask, 'r') as ncmask:
        # The reference uses surface wet masks and grid variables from mesh_mask.nc.
        masks = {g: np.asarray(ncmask.variables[g + 'mask'][0, 0, :, :]) >= 1
                 for g in 'tuvf'}
        nj, ni = masks['t'].shape
        LOG.info('Mesh dimensions: ni=%d nj=%d', ni, nj)
        if ni <= 2 * nbrim or nj <= 2 * nbrim:
            raise ValueError('RIM_WIDTH too large for mesh')

        # Reference: rim=1..nbrim; perimeter ordering south, east, north, west.
        PtT = []
        btype = []
        rims = []
        for rim in range(1, nbrim + 1):
            south = [(x, rim) for x in range(rim, ni - rim)]
            east = [(ni - 1 - rim, y) for y in range(rim, nj - rim)]
            north = [(x, nj - 1 - rim) for x in range(ni - 1 - rim, rim - 1, -1)]
            west = [(rim, y) for y in range(nj - 1 - rim, rim - 1, -1)]
            for side, points in (('s', south), ('e', east), ('n', north), ('w', west)):
                PtT.extend(points)
                btype.extend([side] * len(points))
                rims.extend([rim] * len(points))
            LOG.info('RIM %d/%d: raw T points=%d elapsed=%.1fs', rim, nbrim,
                     len(south) + len(east) + len(north) + len(west),
                     time.monotonic() - start)

        # Reference staggering: U shifts one west on east side, V one south
        # on north side; F shifts south on north side, otherwise west on east.
        PtU = [(x - 1, y) if side == 'e' else (x, y)
               for (x, y), side in zip(PtT, btype)]
        PtV = [(x, y - 1) if side == 'n' else (x, y)
               for (x, y), side in zip(PtT, btype)]
        PtF = [(x, y - 1) if side == 'n' else
               (x - 1, y) if side == 'e' else (x, y)
               for (x, y), side in zip(PtT, btype)]

        selected = {}
        for g, points in zip('tuvf', (PtT, PtU, PtV, PtF)):
            unique, indices = rmdup(points)
            unique_rims = [rims[k] for k in indices]
            wet = [(x, y, r) for (x, y), r in zip(unique, unique_rims)
                   if masks[g][y, x]]
            if not wet:
                raise ValueError('No wet boundary points for ' + g.upper())
            selected[g] = np.asarray(wet, dtype=np.int32)
            LOG.info('%s: raw=%d unique=%d wet=%d elapsed=%.1fs',
                     g.upper(), len(points), len(unique), len(wet),
                     time.monotonic() - start)

        fileout.parent.mkdir(parents=True, exist_ok=True)
        pending = fileout.with_name(fileout.name + '.pending')
        try:
            with Dataset(pending, 'w', format='NETCDF4') as out:
                out.createDimension('yb', 1)
                for g in 'tuvf':
                    pts = selected[g]
                    dim = 'xb' + g.upper()
                    out.createDimension(dim, len(pts))
                    x, y, rim = pts.T
                    for name, data in (('nbi' + g, x + 1),
                                       ('nbj' + g, y + 1),
                                       ('nbr' + g, rim)):
                        var = out.createVariable(name, 'i4', ('yb', dim))
                        var[0, :] = data
                    for prefix in ('glam', 'gphi', 'e1', 'e2'):
                        name = prefix + g
                        # The reference reads [0, ji, ii] from mesh_mask.nc.
                        source = ncmask.variables[name]
                        values = np.asarray(np.ma.filled(source[0, :, :], np.nan))
                        var = out.createVariable(name, 'f4', ('yb', dim))
                        var[0, :] = values[y, x]
                    LOG.info('WRITE %s: %d nodes complete', g.upper(), len(pts))
            pending.replace(fileout)
        finally:
            if pending.exists():
                pending.unlink()
    LOG.info('DONE output=%s elapsed=%.1fs', fileout, time.monotonic() - start)
    return fileout


# Write the same progress messages to the terminal and a persistent log file.
logdir = Path(config.LOG_DIR)
logdir.mkdir(parents=True, exist_ok=True)
logfile = logdir / '4_make_boundary_coordinates.log'
formatter = logging.Formatter('%(asctime)s %(levelname)-7s %(message)s')
LOG.setLevel(logging.INFO)
LOG.propagate = False
LOG.handlers.clear()
for handler in (logging.StreamHandler(), logging.FileHandler(logfile, mode='a', encoding='utf-8')):
    handler.setFormatter(formatter)
    handler.setLevel(logging.INFO)
    LOG.addHandler(handler)

LOG.info('===== BOUNDARY COORDINATE GENERATION START =====')
LOG.info('Log file: %s', logfile)
try:
    build()
    LOG.info('===== BOUNDARY COORDINATE GENERATION SUCCESS =====')
except Exception:
    LOG.exception('Boundary coordinate generation failed')
    raise
finally:
    for handler in LOG.handlers:
        handler.flush()
