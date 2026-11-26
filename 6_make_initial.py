#!/usr/bin/env python3
# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
# Beginner guide: Run this processing step after its required input files are ready. Read the configuration in config.py first.

from pathlib import Path
from contextlib import ExitStack
from datetime import datetime
import logging
import time
import sys
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from netCDF4 import Dataset, date2num
from scipy.spatial import cKDTree
import config
from zps_depth import velocity_depth_from_w_metric

# ------------------------- SHARED CONFIGURATION ---------------------------
SOURCE_TYPE = config.INITIAL_SOURCE_TYPE.upper()
if SOURCE_TYPE not in ("GLORYS", "CMEMS"):
    raise ValueError("INITIAL_SOURCE_TYPE must be GLORYS or CMEMS")
# Select the source directory independently from the scientific grid handling.
# GLORYS uses native ORCA staggered grids; CMEMS uses regular T-point grids.
SOURCE_DIRECTORIES = {
    "GLORYS": Path(config.GLORYS_INITIAL_DIR),
    "CMEMS": Path(config.CMEMS_INITIAL_DIR),
}
DATA_DIR = SOURCE_DIRECTORIES[SOURCE_TYPE]
RUN_DIR = Path(config.RUN_DIR)
COORDINATES = Path(config.COORDINATES)
MESH_MASK = Path(config.MESH_MASK)
DOMAIN_CFG = Path(config.DOMAIN_CFG)
START_DATE = config.START_DATE
NLEVELS = None  # detected from mesh_mask.nc
TILE_ROWS = int(config.INITIAL_TILE_ROWS)
N_WORKERS = int(config.INITIAL_WORKERS)
LOG_EVERY_SOURCE_LEVEL = 1
LOG_PROFILE_EVERY = 2000
SOURCE_MARGIN_DEGREES = float(config.INITIAL_MARGIN_DEGREES)
FILL_VALUE = np.float32(config.INITIAL_FILL_VALUE)
REFERENCE_ZERO_IS_MISSING = True
OUTPUT_FILE = Path(config.INITIAL_OUTPUT_FILE)
AUTHOR = config.AUTHOR
from datetime import timedelta
_day = datetime.fromisoformat(START_DATE).date()
_template = config.GLORYS_FILENAME if SOURCE_TYPE == "GLORYS" else config.CMEMS_FILENAME
SOURCE_FILES = {grid: _template.format(date=_day.strftime("%Y%m%d"),
                 next_date=(_day+timedelta(days=1)).strftime("%Y%m%d"),grid=grid)
                for grid in ("gridT", "gridS", "gridU", "gridV", "grid2D")}

ALIASES = {'gridT': ('votemper', 'thetao'), 'gridS': ('vosaline', 'so'),
           'gridU': ('vozocrtx', 'uo'), 'gridV': ('vomecrty', 'vo'),
           'grid2D': ('sossheig', 'zos')}
OUTPUT_NAMES = {k: v[0] for k, v in ALIASES.items()}
GRID_POINT = {'gridT':'t','gridS':'t','grid2D':'t','gridU':'u','gridV':'v'}
LOG = logging.getLogger('make_initial')


def read_array(v, sl):
    # Avoid netCDF4 warning for mismatched valid_min/valid_max attributes;
    # preserve automatic scale and _FillValue masking, then mask invalid numbers.
    with __import__('warnings').catch_warnings():
        __import__('warnings').filterwarnings('ignore', message='WARNING: valid_(min|max) not used')
        data = np.ma.asarray(v[sl])
    a = np.asarray(np.ma.filled(data, np.nan), dtype=np.float64)
    a[~np.isfinite(a) | (np.abs(a) >= 1e10)] = np.nan
    return a


def read_2d(v, rows=None):
    return read_array(v, (0,)*(v.ndim-2) + (rows if rows is not None else slice(None), slice(None)))


def read_3d(v, rows):
    return read_array(v, (0,)*(v.ndim-3) + (slice(None), rows, slice(None)))


def xyz(lon, lat):
    lon,lat=np.deg2rad(np.asarray(lon)),np.deg2rad(np.asarray(lat))
    return np.column_stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)))


def source_lonlat(ds):
    """Get real source positions; CMEMS 1D coordinates are T-point positions."""
    if "nav_lon" in ds.variables and "nav_lat" in ds.variables:
        return read_2d(ds["nav_lon"]), read_2d(ds["nav_lat"])
    for ln, la in (("longitude", "latitude"), ("lon", "lat")):
        if ln in ds.variables and la in ds.variables:
            x = read_array(ds[ln], slice(None))
            y = read_array(ds[la], slice(None))
            if x.ndim == y.ndim == 1:
                return np.meshgrid(x, y)
            if x.ndim == y.ndim == 2:
                return x, y
    raise KeyError("Missing source longitude/latitude coordinates")


def subset(ds, target_lon, target_lat):
    lon,lat=source_lonlat(ds)
    valid=np.isfinite(target_lon)&np.isfinite(target_lat)
    center=np.median(target_lon[valid])
    def wrap(a):
        return (a - center + 180) % 360 - 180
    margin=SOURCE_MARGIN_DEGREES
    inside=(wrap(lon)>=np.min(wrap(target_lon[valid]))-margin)&(wrap(lon)<=np.max(wrap(target_lon[valid]))+margin)&(lat>=np.min(target_lat[valid])-margin)&(lat<=np.max(target_lat[valid])+margin)
    if not inside.any():
        raise ValueError('GLORYS coordinates do not cover target grid')
    j,i=np.where(inside)
    ys=slice(max(0,int(j.min())-3),min(lon.shape[0],int(j.max())+4))
    xs=slice(max(0,int(i.min())-3),min(lon.shape[1],int(i.max())+4))
    return ys,xs,lon[ys,xs],lat[ys,xs]


def nearest_two_pass(slon,slat,layer,tlon,tlat,wet):
    """Reference: nearest fill on source grid, then nearest to target grid.

    Nearest-source fill and nearest target interpolation compose to the same
    nearest valid source point on a Euclidean metric for interior points; here
    both passes are explicit to preserve the reference's algorithm.
    """
    result=np.full(tlon.size,np.nan,dtype=np.float32)
    wet_ids=np.flatnonzero(wet)
    if not wet_ids.size:
        return result
    valid=np.isfinite(slon)&np.isfinite(slat)&np.isfinite(layer)
    if REFERENCE_ZERO_IS_MISSING:
        valid &= layer!=0
    if not valid.any():
        return result
    # First pass: fill NaNs at all source-grid points from nearest valid values.
    coords=np.isfinite(slon)&np.isfinite(slat)
    tree=cKDTree(xyz(slon[valid],slat[valid]))
    filled=layer.copy()
    missing=coords&~valid
    if missing.any():
        _,ind=tree.query(xyz(slon[missing],slat[missing]),k=1)
        filled[missing]=layer[valid][ind]
    # Second pass: nearest-neighbor mapping from filled source grid.
    tree2=cKDTree(xyz(slon[coords],slat[coords]))
    _,ind=tree2.query(xyz(tlon[wet_ids],tlat[wet_ids]),k=1)
    result[wet_ids]=filled[coords][ind]
    return result


def interpolate_profile(depth, values, target, wet, label=""):
    """JIT-parallel linear interpolation onto NEMO vertical target depths."""
    from jit_kernels import vertical_interpolate
    LOG.info("VERTICAL JIT START %s threads=%d", label, int(config.INITIAL_NUMBA_THREADS_PER_WORKER))
    return vertical_interpolate(depth, values, target, wet, config.INITIAL_NUMBA_THREADS_PER_WORKER)


def source_depth(ds,var):
    for dim in var.dimensions:
        if dim.lower() in ('depth','deptht','depthu','depthv','lev','deptho'):
            if dim not in ds.variables:
                raise KeyError(f'Missing source depth coordinate {dim}')
            z=read_array(ds[dim],slice(None)).squeeze()
            if z.ndim!=1 or np.any(np.diff(z)<=0):
                raise ValueError(f'Invalid {dim} depth')
            return z
    raise ValueError(f'No depth dimension for {var.name}')


def target_depth(mesh, domain, rows, nz, nx, typ='t'):
    """Tile-wise ZPS depths: stored native T depths; reconstructed U/V depths.

    NEMO domain_cfg does not normally provide gdepu_0/gdepv_0. U/V depths
    follow depth_e3's W-metric recurrence, with bottom-cell approximation
    explicitly documented in zps_depth.py.
    """
    if typ == 't':
        for ds in (mesh, domain):
            for name in ('gdept_0', 'gdept'):
                if name in ds.variables:
                    z = read_3d(ds[name], rows)
                    if z.shape != (nz, rows.stop - rows.start, nx):
                        raise ValueError(f'{name}: unexpected ZPS depth shape {z.shape}')
                    return z.reshape(nz, -1)
        raise KeyError('Missing native 3-D gdept_0; cannot guarantee T bottom depths')
    metric = {'u': 'e3uw_0', 'v': 'e3vw_0'}[typ]
    if metric not in domain.variables:
        raise KeyError(f'domain_cfg.nc missing {metric} for {typ.upper()} depths')
    e3w = read_3d(domain[metric], rows)
    if e3w.shape != (nz, rows.stop - rows.start, nx):
        raise ValueError(f'{metric}: unexpected ZPS shape {e3w.shape}')
    return velocity_depth_from_w_metric(e3w).reshape(nz, -1)


# Each worker opens its own read-only NetCDF handles. NetCDF handles are never
# passed between processes. Only the parent creates/writes the output file.
_WORKER = {}


def init_worker():
    global _WORKER
    sources = {k: Dataset(DATA_DIR / name) for k, name in SOURCE_FILES.items()}
    coords = Dataset(COORDINATES)
    mesh = Dataset(MESH_MASK)
    domain = Dataset(DOMAIN_CFG)
    vars_ = {}
    for key, ds in sources.items():
        name = next((n for n in ALIASES[key] if n in ds.variables), None)
        if name is None:
            raise KeyError(f'{SOURCE_FILES[key]}: expected {ALIASES[key]}')
        vars_[key] = ds[name]
    lon, lat = read_2d(coords['glamt']), read_2d(coords['gphit'])
    subsets = {k: subset(ds, lon, lat) for k, ds in sources.items()}
    _WORKER = dict(sources=sources, vars=vars_, coords=coords,
                   mesh=mesh, domain=domain, subsets=subsets,
                   ny=lon.shape[0], nx=lon.shape[1], nz=mesh["tmask"].shape[-3])
    # Log messages are emitted to stdout, and the main process records
    # per-tile summaries to make_initial.log. Each worker also has its own
    # logfile to avoid unsafe concurrent writes to the same file.
    logging.basicConfig(level=logging.INFO,
        format='%(asctime)s %(process)d %(levelname)-7s %(message)s',
        handlers=[logging.FileHandler(Path(config.LOG_DIR) / f'make_initial_worker_{os.getpid()}.log', mode='w')],
        force=True)
    LOG.info('WORKER READY pid=%d source=%s input_dir=%s levels=%d', os.getpid(), SOURCE_TYPE, DATA_DIR, _WORKER['nz'])


def process_tile(j0):
    w = _WORKER
    ny, nx, nz = w['ny'], w['nx'], w["nz"]
    rows = slice(j0, min(ny, j0 + TILE_ROWS))
    tile_no = j0 // TILE_ROWS + 1
    started = time.monotonic()
    LOG.info('TILE START tile=%d rows=%d:%d pid=%d', tile_no, rows.start, rows.stop, os.getpid())
    result = {}
    for key, var in w['vars'].items():
        t0 = time.monotonic()
        LOG.info('VARIABLE START tile=%d key=%s', tile_no, key)
        typ = GRID_POINT[key]
        zt = target_depth(w['mesh'], w['domain'], rows, nz, nx, typ)
        lon = read_2d(w['coords']['glam' + typ], rows).ravel()
        lat = read_2d(w['coords']['gphi' + typ], rows).ravel()
        wet = (read_3d(w['mesh'][typ + 'mask'], rows) > 0).reshape(nz, -1)
        ys, xs, slon, slat = w['subsets'][key]
        nlev = var.shape[1] if var.ndim == 4 else 1
        sampled = np.full((nlev, lon.size), np.nan, dtype=np.float32)
        for k in range(nlev):
            level_start = time.monotonic()
            sl = (0, k, ys, xs) if var.ndim == 4 else (0, ys, xs)
            layer = read_array(var, sl)
            sampled[k] = nearest_two_pass(slon, slat, layer, lon, lat, wet[0])
            if LOG_EVERY_SOURCE_LEVEL and ((k + 1) % LOG_EVERY_SOURCE_LEVEL == 0 or k == nlev - 1):
                LOG.info('HORIZONTAL LEVEL tile=%d key=%s level=%d/%d elapsed=%.1fs',
                         tile_no, key, k + 1, nlev, time.monotonic() - level_start)
            if not np.isfinite(sampled[k, wet[0]]).any():
                if k == 0:
                    raise ValueError(f'{key}: no valid source data at first level, tile={tile_no}')
                sampled[k] = sampled[k - 1]
        if key == 'grid2D':
            value = np.where(wet[0], sampled[0], 0).reshape(rows.stop - rows.start, nx)
        else:
            depth = source_depth(w['sources'][key], var)
            value = interpolate_profile(depth, sampled, zt, wet,
                                        label=f'tile={tile_no} key={key}').reshape(nz, rows.stop - rows.start, nx)
        if SOURCE_TYPE == "CMEMS" and key in ("gridU", "gridV"):
            # CMEMS uo/vo are eastward/northward at common source T locations.
            # Sample the other geographic component at this SAME destination point.
            other = "gridV" if key == "gridU" else "gridU"
            ov = w["vars"][other]
            oy, ox, olon, olat = w["subsets"][other]
            odepth = source_depth(w["sources"][other], ov)
            osampled = np.full((len(odepth), lon.size), np.nan, dtype=np.float32)
            for k in range(len(odepth)):
                osampled[k] = nearest_two_pass(olon, olat,
                    read_array(ov, (0,k,oy,ox)), lon, lat, wet[0])
            other_value = interpolate_profile(odepth, osampled, zt, wet,
                label=f"tile={tile_no} companion={other}").reshape(value.shape)
            # Destination i-axis angle estimated from destination coordinates.
            full_lon = read_2d(w["coords"]["glam"+typ])
            full_lat = read_2d(w["coords"]["gphi"+typ])
            jidx = np.arange(rows.start,rows.stop)[:,None]
            iidx = np.arange(nx)[None,:]
            left = np.maximum(iidx-1,0)
            right = np.minimum(iidx+1,nx-1)
            dl = (full_lon[jidx,right]-full_lon[jidx,left]+180)%360-180
            dy = full_lat[jidx,right]-full_lat[jidx,left]
            dx = dl*np.cos(np.deg2rad(full_lat[jidx,iidx]))
            norm = np.hypot(dx,dy)
            if np.any((norm<1e-12)&wet[0].reshape(value.shape[1:])):
                raise ValueError("Degenerate NEMO grid angle on wet cell")
            co=np.divide(dx,norm,out=np.ones_like(dx),where=norm>0)
            si=np.divide(dy,norm,out=np.zeros_like(dy),where=norm>0)
            if key == "gridU":
                value = value*co[None,:,:] + other_value*si[None,:,:]
            else:
                value = -other_value*si[None,:,:] + value*co[None,:,:]
            value = np.where(wet.reshape(value.shape),value,0).astype(np.float32)
        result[key] = value
        LOG.info('VARIABLE DONE tile=%d key=%s elapsed=%.1fs', tile_no, key, time.monotonic() - t0)
    LOG.info('TILE DONE tile=%d elapsed=%.1fs', tile_no, time.monotonic() - started)
    return j0, result, time.monotonic() - started, os.getpid()


def main():
    t0 = time.monotonic()
    if N_WORKERS * config.INITIAL_NUMBA_THREADS_PER_WORKER > config.NPROCS:
        raise ValueError('INITIAL_WORKERS * INITIAL_NUMBA_THREADS_PER_WORKER exceeds NPROCS')
    if TILE_ROWS < 1 or N_WORKERS < 1 or config.INITIAL_NUMBA_THREADS_PER_WORKER < 1:
        raise ValueError('TILE_ROWS and N_WORKERS must be >= 1')
    LOG.info('START workers=%d numba_threads_per_worker=%d tile_rows=%d output=%s', N_WORKERS, config.INITIAL_NUMBA_THREADS_PER_WORKER, TILE_ROWS, OUTPUT_FILE)
    LOG.info('SOURCE CONFIG initial_type=%s directory=%s filename_template=%s', SOURCE_TYPE, DATA_DIR, _template)
    LOG.info('SOURCE GEOMETRY %s', 'regular geographic coordinates (shared T-point locations)' if SOURCE_TYPE == 'CMEMS' else 'native curvilinear staggered ORCA coordinates')
    LOG.info('SOURCE VELOCITY FRAME %s', 'geographic east/north (CMEMS)' if SOURCE_TYPE == 'CMEMS' else str(config.GLORYS_VELOCITY_FRAME))
    LOG.info('DESTINATION NEMO C-grid T/U/V; horizontal=two-stage nearest; vertical=linear np.interp; workers=%d', N_WORKERS)
    LOG.info('NEMO FILES coordinates=%s mesh_mask=%s domain_cfg=%s', COORDINATES, MESH_MASK, DOMAIN_CFG)
    for grid, filename in SOURCE_FILES.items():
        LOG.info('SOURCE INPUT grid=%s path=%s', grid, DATA_DIR / filename)
    if OUTPUT_FILE.exists():
        LOG.warning('OVERWRITE ENABLED: existing initial condition will be replaced after successful generation: %s', OUTPUT_FILE)
    else:
        LOG.info('Creating new initial condition: %s', OUTPUT_FILE)
    with Dataset(COORDINATES) as coords, Dataset(MESH_MASK) as mesh:
        nlevels = mesh["tmask"].shape[-3]
        ny, nx = coords['glamt'].shape[-2:]
        if mesh['tmask'].shape[-3:] != (nlevels, ny, nx):
            raise ValueError('NEMO mask dimensions mismatch')
    for key, filename in SOURCE_FILES.items():
        if not (DATA_DIR / filename).is_file():
            raise FileNotFoundError(DATA_DIR / filename)
    total = (ny + TILE_ROWS - 1) // TILE_ROWS
    LOG.info('PREFLIGHT PASSED grid=(%d,%d,%d) tiles=%d', nlevels, ny, nx, total)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    pending = OUTPUT_FILE.with_name(OUTPUT_FILE.stem + '.pending.nc')
    if pending.exists():
        pending.unlink()
    try:
        with Dataset(pending, 'w', format='NETCDF4') as out:
            for dim, size in [('time_counter', None), ('z', nlevels), ('y', ny), ('x', nx)]:
                out.createDimension(dim, size)
            tv = out.createVariable('time_counter', 'f8', ('time_counter',))
            tv.units = 'hours since 1950-01-01 00:00:00'
            tv.calendar = 'gregorian'
            tv[0] = date2num(datetime.fromisoformat(START_DATE), tv.units, tv.calendar)
            # NEMO-compatible geographic coordinates at T points.
            lon = out.createVariable('nav_lon', 'f8', ('y', 'x'), zlib=True, complevel=1)
            lat = out.createVariable('nav_lat', 'f8', ('y', 'x'), zlib=True, complevel=1)
            with Dataset(COORDINATES) as grid_coords:
                lon[:, :] = read_2d(grid_coords['glamt'])
                lat[:, :] = read_2d(grid_coords['gphit'])
            lon.standard_name = 'longitude'
            lon.units = 'degrees_east'
            lat.standard_name = 'latitude'
            lat.units = 'degrees_north'
            tv.standard_name = 'time'
            out.Author = AUTHOR
            out.horizontal_interpolation = 'nearest source gap fill then nearest target mapping'
            out.vertical_interpolation = 'linear interpolation at 3-D ZPS cell centres, constant endpoint extrapolation'
            out.velocity_rotation = ('CMEMS geographic east/north to NEMO i/j' if SOURCE_TYPE == 'CMEMS' else 'none; verify native GLORYS source grid orientation')
            out.source_type = SOURCE_TYPE
            out.zero_is_missing = str(REFERENCE_ZERO_IS_MISSING)
            fields = {}
            for key, name in OUTPUT_NAMES.items():
                dims = ('time_counter', 'y', 'x') if key == 'grid2D' else ('time_counter', 'z', 'y', 'x')
                variable = out.createVariable(name, 'f4', dims, zlib=True, complevel=1, fill_value=FILL_VALUE)
                variable.coordinates = ('time_counter nav_lat nav_lon')
                if key in ('gridT', 'gridS'):
                    variable.units = 'degree_Celsius' if key == 'gridT' else '1e-3'
                elif key in ('gridU', 'gridV'):
                    variable.units = 'm s-1'
                else:
                    variable.units = 'm'
                fields[key] = variable
            # executor.map yields results in tile order, keeping output writes
            # deterministic and preventing concurrent access to output NetCDF.
            with ProcessPoolExecutor(max_workers=N_WORKERS,
                                     mp_context=get_context('spawn'),
                                     initializer=init_worker) as pool:
                for completed, (j0, result, elapsed, pid) in enumerate(
                        pool.map(process_tile, range(0, ny, TILE_ROWS), chunksize=1), 1):
                    rows = slice(j0, min(ny, j0 + TILE_ROWS))
                    LOG.info('WRITE START tile=%d/%d rows=%d:%d worker_pid=%d',
                             completed, total, rows.start, rows.stop, pid)
                    for key, value in result.items():
                        if key == 'grid2D':
                            fields[key][0, rows, :] = value
                        else:
                            fields[key][0, :, rows, :] = value
                        LOG.info('WRITE VARIABLE tile=%d key=%s shape=%s', completed, key, value.shape)
                    LOG.info('TILE WRITTEN %d/%d worker_elapsed=%.1fs total_elapsed=%.1fs',
                             completed, total, elapsed, time.monotonic() - t0)
        pending.replace(OUTPUT_FILE)  # Atomic replacement after successful processing
        LOG.info('OUTPUT REPLACED/CREATED: %s', OUTPUT_FILE)
    finally:
        if pending.exists():
            pending.unlink()
    LOG.info('WROTE %s elapsed=%.1fs', OUTPUT_FILE, time.monotonic() - t0)

RUN_DIR.mkdir(parents=True,exist_ok=True)
Path(config.LOG_DIR).mkdir(parents=True,exist_ok=True)
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)-7s %(message)s',handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(Path(config.LOG_DIR)/'5_make_initial.log',mode='w')],force=True)
if __name__ == "__main__":
    try:
        main()
    except Exception:
        LOG.exception('FAILED make_initial')
        raise
