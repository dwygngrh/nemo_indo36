# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
# Beginner guide: Run this processing step after its required input files are ready. Read the configuration in config.py first.

import logging
import os
import time
from pathlib import Path
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree
from netCDF4 import Dataset
import config

LOG=logging.getLogger('make_tides')

def xyz(lon,lat):
    lo=np.deg2rad(np.asarray(lon));la=np.deg2rad(np.asarray(lat))
    return np.column_stack((np.cos(la).ravel()*np.cos(lo).ravel(),
                            np.cos(la).ravel()*np.sin(lo).ravel(),np.sin(la).ravel()))

def interpolate_tide(lon, lat, tlon, tlat, values, limit=None):
    # Prepare the interpolation grid, then interpolate one field.
    source_lon=np.asarray(lon,float);source_lat=np.asarray(lat,float)
    target_x=np.asarray(tlon,float)+360*np.round((np.mean(source_lon)-np.asarray(tlon))/360)
    target_y=np.asarray(tlat,float)
    if (target_x.min()<source_lon[0] or target_x.max()>source_lon[-1] or
            target_y.min()<source_lat[0] or target_y.max()>source_lat[-1]):
        raise ValueError('Tide target outside source rectangle')
    ix=np.clip(np.searchsorted(source_lon,target_x)-1,0,len(source_lon)-2)
    iy=np.clip(np.searchsorted(source_lat,target_y)-1,0,len(source_lat)-2)
    wx=(target_x-source_lon[ix])/(source_lon[ix+1]-source_lon[ix])
    wy=(target_y-source_lat[iy])/(source_lat[iy+1]-source_lat[iy])
    a=np.asarray(values,float);ix=ix;iy=iy
    corners=np.array((a[iy,ix],a[iy,ix+1],a[iy+1,ix],a[iy+1,ix+1]))
    w=np.array(((1-wx)*(1-wy),wx*(1-wy),
                (1-wx)*wy,wx*wy))
    result=np.sum(np.where(w==0,0,corners)*w,axis=0)
    # PyNEMO-style coastal treatment: use available wet interpolation
    # neighbours first, rather than discarding a partly wet stencil.
    missing=~np.isfinite(result)
    if missing.any():
        valid_corners=np.isfinite(corners[:,missing]) & (np.abs(corners[:,missing])<1e10)
        wet_weights=np.where(valid_corners,w[:,missing],0.0)
        total=wet_weights.sum(axis=0)
        repair=total>0
        indices=np.flatnonzero(missing)
        if np.any(repair):
            result[indices[repair]]=(np.where(valid_corners[:,repair],corners[:,indices[repair]],0.0)*wet_weights[:,repair]).sum(axis=0)/total[repair]
        missing=~np.isfinite(result)
    if missing.any():
        valid=np.isfinite(a)&(np.abs(a)<1e10)
        if not valid.any():raise ValueError('Tidal source field has no valid points')
        xx,yy=np.meshgrid(source_lon,source_lat)
        tree=cKDTree(xyz(xx[valid],yy[valid]))
        _,indices=tree.query(xyz(target_x[missing],target_y[missing]))
        result[missing]=a[valid][indices]
    return result

TPXO15=['M2', 'S2', 'N2', 'K2', 'K1', 'O1', 'P1', 'Q1', 'MF', 'MM', 'M4', 'MS4', 'MN4', '2N2', 'S1']

def settings(t):
    model = t['model'].upper().replace('-', '').replace('_', '')
    if model == 'FES2014':
        return None
    if model not in ('TPXO9', 'TPXO9V5', 'TPXO9ATLASV5',
                     'TPXO10', 'TPXO10V2', 'TPXO10ATLASV2'):
        raise ValueError('Supported atlases: FES2014, TPXO9, TPXO10')
    return {'height': t['height_database'],
            'transport': t['transport_database'],
            'grid': t['grid_file']}


def paths(t, component, constituent):
    spec = settings(t)
    folder = Path(t['directory'])
    if spec is None:
        sub = {'t': 'ocean_tide',
               'u': 'eastward_velocity', 'v': 'northward_velocity'}[component]
        return folder / sub / (constituent.lower() + '.nc'), None
    # The combined TPXO transport database contains both URe/UIm and VRe/VIm.
    filename = spec['height'] if component == 't' else spec['transport']
    return folder / filename, folder / spec['grid']


def scale(units,kind):
    """Native atlas units when absent; explicit unexpected units must be adapted."""
    defaults={'height':.001,'transport':.0001}
    if not units:return defaults[kind]
    key=units.lower().replace(' ','').replace('**','^')
    known={'height':{'mm':.001,'millimeters':.001,'millimetres':.001,'cm':.01,'centimeter':.01,'centimeters':.01,'centimetre':.01,'centimetres':.01,'m':1.,'meter':1.,'meters':1.,'metre':1.,'metres':1.},
           'transport':{'cm^2/s':.0001,'cm2/s':.0001,'cm2s-1':.0001,'cm^2s^-1':.0001,
                        'm^2/s':1.,'m2/s':1.,'m2s-1':1.,'m^2s^-1':1.,'meter^2/s':1.,'meters^2/s':1.,'metre^2/s':1.,'metres^2/s':1.,'meter2/s':1.,'meters2/s':1.,'metre2/s':1.,'metres2/s':1.,'meter^2/second':1.,'meters^2/second':1.,'metre^2/second':1.,'metres^2/second':1.}}
    if key not in known[kind]:raise ValueError('Unexpected TPXO '+kind+' units: '+units)
    return known[kind][key]

def tide_axes(d, lon_name, lat_name, var, targets=None, limit=75.):
    """Read FES 1-D or separable TPXO (nx,ny) axes, crop before data load.

    Output field order is always (latitude, longitude).
    """
    lon, lat = d[lon_name], d[lat_name]
    if lon.ndim == lat.ndim == 1:
        lon_dim, lat_dim = lon.dims[0], lat.dims[0]
        lo = np.asarray(lon.values, dtype=float)
        la = np.asarray(lat.values, dtype=float)
    elif lon.ndim == lat.ndim == 2 and lon.dims == lat.dims:
        lon_dim, lat_dim = lon.dims
        lo = np.asarray(lon.isel({lat_dim: 0}).values, dtype=float)
        la = np.asarray(lat.isel({lon_dim: 0}).values, dtype=float)
        # Validate in strips to avoid constructing two full broadcast arrays.
        if not (np.allclose(lon.values, lo[:, None], equal_nan=True)
                and np.allclose(lat.values, la[None, :], equal_nan=True)):
            raise ValueError('TPXO 2D coordinates are not separable')
    else:
        raise ValueError('Tide atlas requires 1D or separable 2D lon/lat axes')
    if lon_dim == lat_dim:
        raise ValueError('Tide longitude and latitude dimensions must differ')
    if not np.isfinite(lo).all() or not np.isfinite(la).all():
        raise ValueError('Invalid tide coordinates')
    if targets is not None:
        tlon, tlat = map(np.asarray, targets)
        center = np.rad2deg(np.angle(np.mean(np.exp(1j*np.deg2rad(tlon)))))
        lo = (lo-center+180)%360-180+center
        tlon = (tlon-center+180)%360-180+center
    ii, jj = np.argsort(lo), np.argsort(la)
    lo, la = lo[ii], la[jj]
    keep = np.r_[True, np.diff(lo)>1e-9]
    ii, lo = ii[keep], lo[keep]
    if len(lo)<2 or len(la)<2 or np.any(np.diff(la)<=0):
        raise ValueError('Invalid tide grid axes')
    if targets is not None:
        margin_lat = 2*np.max(np.diff(la))
        margin_lon = 2*np.max(np.diff(lo))
        ix = np.flatnonzero((lo>=tlon.min()-margin_lon)&(lo<=tlon.max()+margin_lon))
        iy = np.flatnonzero((la>=tlat.min()-margin_lat)&(la<=tlat.max()+margin_lat))
        if len(ix)<2 or len(iy)<2:
            raise ValueError('Tidal atlas does not cover boundary')
        ii, jj, lo, la = ii[ix], jj[iy], lo[ix], la[iy]
    field = d[var].isel({lon_dim: ii, lat_dim: jj})
    extra = [dim for dim in field.dims if dim not in (lat_dim, lon_dim)]
    if extra:
        raise ValueError(f'{var} has unresolved dimensions {extra}; select a constituent first')
    a = field.transpose(lat_dim, lon_dim).values
    return lo, la, a

def select_tpxo_constituent(d, constituent):
    """Select harmonic from a combined TPXO file with (nc,nx,ny) fields."""
    if 'nc' not in d.dims:
        return d
    if 'con' not in d:
        if d.sizes['nc'] == 1:
            return d.isel(nc=0, drop=True)
        raise ValueError('TPXO combined atlas has nc dimension but no con names')
    raw = np.asarray(d['con'].values)
    if raw.ndim == 1:
        names = [str(v.decode() if isinstance(v, bytes) else v).strip().upper() for v in raw]
    elif raw.ndim == 2:
        # TPXO stores con(nc,nct), with one row of characters per constituent.
        if raw.shape[0] != d.sizes['nc']:
            raise ValueError('TPXO con character array has incorrect nc axis')
        names = [''.join(v.decode('ascii') if isinstance(v, bytes) else str(v) for v in row).strip().upper() for row in raw]
    else:
        raise ValueError('Unsupported TPXO con array shape')
    name = constituent.upper()
    if name not in names:
        raise ValueError(f'TPXO constituent {name} missing; available: {names}')
    return d.isel(nc=names.index(name), drop=True)

def _tide_remap(x, y, field, target_lon, target_lat, limit):
    """Interpolate one real-valued atlas field, preserving periodic longitude."""
    if x[-1] - x[0] > 350:
        x = np.r_[x[-1] - 360., x, x[0] + 360.]
        field = np.concatenate((field[:, -1:], field, field[:, :1]), axis=1)
    return interpolate_tide(x, y, target_lon, target_lat, field, limit)

def tide_component(c, component, constituent, lo, la):
    """TPXO/FES harmonic at target points, with independent TPXO depth grid.

    TPXO: support the PyNEMO ln_trans distinction. By default, convert
    transport to velocity on the source grid before horizontal interpolation.
    Optionally interpolate transport and depth independently, then divide.
    """
    t = c['tides']
    folder = Path(t['directory'])
    model = t['model'].upper()
    limit = None  # no arbitrary nearest-distance threshold; crop with grid-cell padding
    if model == 'FES2014':
        sub, an, pn = {
            't': ('ocean_tide', 'amplitude', 'phase'),
            'u': ('eastward_velocity', 'Ua', 'Ug'),
            'v': ('northward_velocity', 'Va', 'Vg'),
        }[component]
        with xr.open_dataset(folder / sub / (constituent.lower() + '.nc')) as d:
            x, y, amp = tide_axes(d, 'lon', 'lat', an, (lo, la), limit)
            _, _, phase = tide_axes(d, 'lon', 'lat', pn, (lo, la), limit)
            # Original PyNEMO FES2014: elevation in cm; velocity amplitude
            # in its native units. Respect explicitly supplied SI/cm units.
            units = str(d[an].attrs.get('units', '')).strip().lower()
            if component == 't':
                factor = {'m': 1., 'meter': 1., 'metre': 1.,
                          'cm': .01, 'centimeter': .01, 'centimetre': .01}.get(units, .01 if not units else None)
            else:
                factor = {'m/s': 1., 'm s-1': 1., 'meter/s': 1.,
                          'cm/s': .01, 'cm s-1': .01, 'cm s^-1': .01}.get(units)
                if not units:
                    raise ValueError(
                        f'FES2014 {component} amplitude units are missing in '
                        f'{folder / sub / (constituent.lower() + ".nc")}; '
                        'cannot determine whether data represent velocity or transport')
            if factor is None:
                raise ValueError(
                    f'Unsupported FES2014 {component} amplitude units: {units}. '
                    'If these are depth-integrated transports, bathymetry is needed '
                    'to convert them to m/s.')
            # PyNEMO fes2014_extract_HC constructs Re=A*cos(phase),
            # Im=A*sin(phase); nemo_bdy_tide3 writes these cosine/sine terms.
            # CF decoding masks FES2014's 1.844674e19 fill values; also
            # reject large sentinel values if encountered without decoding.
            valid = (np.isfinite(amp) & np.isfinite(phase)
                     & (np.abs(amp)<9999) & (np.abs(phase)<9999))
            h = np.where(valid,
                         amp * factor * np.exp(1j * np.deg2rad(phase)),
                         np.nan + 1j * np.nan)
    elif model.startswith('TPXO'):
        atlas_paths, atlas_scale = paths, scale
        path, grid_path = atlas_paths(t, component, constituent)
        tag = 'z' if component == 't' else component
        with xr.open_dataset(path) as source:
            d = select_tpxo_constituent(source, constituent)
            real, imag = ('hRe', 'hIm') if component == 't' else (component.upper() + 'Re', component.upper() + 'Im')
            x, y, re = tide_axes(d, 'lon_' + tag, 'lat_' + tag, real, (lo, la), limit)
            _, _, im = tide_axes(d, 'lon_' + tag, 'lat_' + tag, imag, (lo, la), limit)
            kind = 'height' if component == 't' else 'transport'
            factor = atlas_scale(d[real].attrs.get('units', ''), kind)
            if atlas_scale(d[imag].attrs.get('units', ''), kind) != factor:
                raise ValueError('TPXO real/imaginary units differ')
            # TPXO harmonic convention and NEMO z1/z2 convention must be
            # independently verified against a known tide time series.
            h = (re - 1j * im) * factor
        # TPXO masks may incorrectly declare ocean value 1 as _FillValue.
        # Disable CF mask decoding for the atlas grid so 1 remains water.
        # Depths are unscaled metres in the supplied TPXO10 grid.
        with xr.open_dataset(grid_path, mask_and_scale=False) as grid:
            gx, gy, depth = tide_axes(grid, 'lon_' + tag, 'lat_' + tag,
                                     'hz' if component == 't' else 'h' + component,
                                     (lo, la), limit)
            mask_name = 'm' + tag
            if mask_name in grid:
                _, _, mask = tide_axes(grid, 'lon_' + tag, 'lat_' + tag,
                                       mask_name, (lo, la), limit)
                depth = np.where(mask > 0, depth, np.nan)
        # pyBDY/TMD convention: interpolate Re and Im transport first, then
        # divide by interpolated TPXO bathymetry at each target boundary point.
        # The stored complex number uses Re - i*Im because pyBDY defines
        # gph=atan2(-Im,Re) and writes A*cos(gph), A*sin(gph).
        h = np.where(np.isfinite(h) & (np.abs(h) < 1e10), h,
                     np.nan + 1j * np.nan)
        if component != 't':
            depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
        real_target = _tide_remap(x, y, h.real, lo, la, limit)
        imag_target = _tide_remap(x, y, h.imag, lo, la, limit)
        result = real_target + 1j * imag_target
        if component != 't':
            # TPXO transport/depth grids can be staggered. Unlike source-grid
            # conversion, interpolate depth independently at the target points.
            depth_target = _tide_remap(gx, gy, depth, lo, la, limit)
            if not np.all(np.isfinite(depth_target) & (depth_target > 0)):
                raise ValueError('Invalid interpolated TPXO depth at boundary')
            result = result / depth_target
        return result
    else:
        raise ValueError('Supported tidal atlases: FES2014, TPXO9, TPXO10')
    return (_tide_remap(x, y, h.real, lo, la, limit)
            + 1j * _tide_remap(x, y, h.imag, lo, la, limit))

def grid_angle(coords,typ,i,j):
    # Same spherical local-i bearing as original workflow.Grid.angle.
    lon=np.asarray(coords['glam'+typ][0,0] if coords['glam'+typ].ndim==4 else
                   coords['glam'+typ][0] if coords['glam'+typ].ndim==3 else coords['glam'+typ][:])
    lat=np.asarray(coords['gphi'+typ][0,0] if coords['gphi'+typ].ndim==4 else
                   coords['gphi'+typ][0] if coords['gphi'+typ].ndim==3 else coords['gphi'+typ][:])
    im=np.maximum(i-1,0);ip=np.minimum(i+1,lon.shape[1]-1)
    l0=np.deg2rad(lon[j,im]);l1=np.deg2rad(lon[j,ip])
    p0=np.deg2rad(lat[j,im]);p1=np.deg2rad(lat[j,ip])
    dl=(l1-l0+np.pi)%(2*np.pi)-np.pi
    east=np.sin(dl)*np.cos(p1)
    north=np.cos(p0)*np.sin(p1)-np.sin(p0)*np.cos(p1)*np.cos(dl)
    norm=np.hypot(east,north)
    if np.any(norm<1e-12):raise ValueError('Degenerate NEMO grid orientation')
    return east/norm,north/norm


def _surface(v, rows=None):
    """Read a 2-D horizontal slab from NEMO coordinates (2D/3D/4D)."""
    sl = (0,) * (v.ndim - 2) + (rows if rows is not None else slice(None), slice(None))
    return np.asarray(np.ma.filled(v[sl], np.nan), dtype=np.float64)


def generate_sal():
    """Interpolate TPXO10 SAL complex harmonics onto the full NEMO T grid.

    Unavailable constituents are explicitly zeroed, not estimated.
    TPXO complex representation follows the existing tide_component() path:
    hRe - 1j*hIm -> NEMO z1/z2. Verify against tidal reference data.
    """
    if not config.TIDE_GENERATE_SAL:
        LOG.info('SAL disabled in config.py')
        return
    source = Path(config.TIDE_SAL_FILE)
    if not source.is_file():
        raise FileNotFoundError(f'TPXO10 SAL atlas missing: {source}')
    destination = Path(config.TIDE_SAL_OUTPUT_FILE)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tile_rows = int(config.TIDE_SAL_TILE_ROWS)
    if tile_rows < 1:
        raise ValueError('TIDE_SAL_TILE_ROWS must be >= 1')
    selected = tuple(str(c).upper() for c in config.TIDE_CONSTITUENTS)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError('TIDE_CONSTITUENTS must be nonempty and unique')
    with Dataset(config.COORDINATES) as coords:
        lonv, latv = coords.variables['glamt'], coords.variables['gphit']
        ny, nx = lonv.shape[-2:]
        # Read only the 2-D target lon/lat; avoid repeated I/O for all constituents.
        target_lon, target_lat = _surface(lonv), _surface(latv)
    if not (np.isfinite(target_lon).all() and np.isfinite(target_lat).all()):
        raise ValueError('Invalid NEMO T-grid longitude/latitude')
    LOG.info('SAL source=%s target=%s shape=(%d,%d)', source, destination, ny, nx)
    pending = destination.with_name(destination.name + '.pending')
    try:
        with xr.open_dataset(source) as atlas:
            if 'hRe' not in atlas or 'hIm' not in atlas:
                raise KeyError('TPXO SAL requires hRe and hIm')
            if 'nc' not in atlas.dims or 'con' not in atlas:
                raise ValueError('TPXO SAL requires nc and con constituent labels')
            raw = np.asarray(atlas['con'].values)
            if raw.ndim == 2:
                names = [''.join(c.decode('ascii') if isinstance(c, bytes) else str(c)
                                 for c in row).strip().upper() for row in raw]
            elif raw.ndim == 1:
                names = [c.decode('ascii').strip().upper() if isinstance(c, bytes)
                         else str(c).strip().upper() for c in raw]
            else:
                raise ValueError('Unexpected SAL con dimensions')
            if len(names) != atlas.sizes['nc'] or len(set(names)) != len(names):
                raise ValueError('Invalid or duplicated SAL constituent names')
            LOG.info('SAL available constituents: %s', ', '.join(names))
            missing = [name for name in selected if name not in names]
            LOG.info('SAL missing constituents (zero fields): %s', ', '.join(missing) or 'none')
            with Dataset(pending, 'w', format='NETCDF4') as out:
                out.createDimension('y', ny)
                out.createDimension('x', nx)
                out.setncattr('title', 'TPXO10 SAL harmonics interpolated to NEMO T-grid')
                out.setncattr('source', str(source))
                out.setncattr('project', str(config.PROJECT_NAME))
                out.setncattr('tide_boundary_atlas', str(config.TIDE_MODEL))
                out.setncattr('zero_sal_constituents', ', '.join(missing))
                out.setncattr('harmonic_convention', 'z1=hRe, z2=-hIm (TPXO10 input); verify with NEMO tide_mod.F90')
                out.setncattr('units', 'm, SAL equivalent height')
                out.setncattr('Author', config.AUTHOR)
                for k, name in enumerate(selected, 1):
                    v1 = out.createVariable(name + '_z1', 'f4', ('y', 'x'),
                                            zlib=True, complevel=2, fill_value=np.float32(9.96921e36))
                    v2 = out.createVariable(name + '_z2', 'f4', ('y', 'x'),
                                            zlib=True, complevel=2, fill_value=np.float32(9.96921e36))
                    for v in (v1, v2):
                        v.units = 'm'
                        v.source_constituent = name
                    if name not in names:
                        for row in range(0, ny, tile_rows):
                            stop = min(row + tile_rows, ny)
                            zeros = np.zeros((stop-row, nx), dtype='f4')
                            v1[row:stop, :] = zeros
                            v2[row:stop, :] = zeros
                        v1.setncattr('sal_status', 'missing_in_source_zero_assumed')
                        v2.setncattr('sal_status', 'missing_in_source_zero_assumed')
                        LOG.info('SAL %d/%d %s: ZERO (not available)', k, len(selected), name)
                        continue
                    ds = atlas.isel(nc=names.index(name), drop=True)
                    units = str(ds['hRe'].attrs.get('units', '')).strip()
                    factor = scale(units, 'height')
                    if scale(str(ds['hIm'].attrs.get('units', '')).strip(), 'height') != factor:
                        raise ValueError('SAL hRe/hIm units mismatch')
                    # Crop TPXO data before loading, using the same coordinate handling
                    # and interpolation algorithm as the existing boundary generator.
                    x, y, re = tide_axes(ds, 'lon_z', 'lat_z', 'hRe',
                                          (target_lon, target_lat))
                    _, _, im = tide_axes(ds, 'lon_z', 'lat_z', 'hIm',
                                         (target_lon, target_lat))
                    re = np.where(np.isfinite(re) & (np.abs(re) < 1e10), re, np.nan)
                    im = np.where(np.isfinite(im) & (np.abs(im) < 1e10), im, np.nan)
                    for row in range(0, ny, tile_rows):
                        stop = min(row + tile_rows, ny)
                        tlon = target_lon[row:stop, :]
                        tlat = target_lat[row:stop, :]
                        r = _tide_remap(x, y, re, tlon.ravel(), tlat.ravel(), None).reshape(tlon.shape) * factor
                        i = _tide_remap(x, y, im, tlon.ravel(), tlat.ravel(), None).reshape(tlon.shape) * factor
                        if not (np.isfinite(r).all() and np.isfinite(i).all()):
                            raise ValueError(f'Nonfinite SAL after interpolation: {name}, rows {row}:{stop}')
                        v1[row:stop, :] = r.astype('f4')
                        v2[row:stop, :] = (-i).astype('f4')
                    v1.setncattr('sal_status', 'interpolated_from_tpxo10')
                    v2.setncattr('sal_status', 'interpolated_from_tpxo10')
                    LOG.info('SAL %d/%d %s: interpolated', k, len(selected), name)
        pending.replace(destination)
    finally:
        if pending.exists():
            pending.unlink()
    LOG.info('SAL COMPLETE %s (%d constituents, %d zeroed)', destination, len(selected), len(missing))


def generate():
    t={'model':config.TIDE_MODEL,'directory':str(config.TIDE_ATLAS_DIR),
       'constituents':list(config.TIDE_CONSTITUENTS),
       'height_database':config.TIDE_HEIGHT_DATABASE,
       'transport_database':config.TIDE_TRANSPORT_DATABASE,
       'grid_file':config.TIDE_GRID_FILE}
    config={'tides':t}
    if t['model'].upper().startswith('TPXO'):
        for component in ('t', 'u', 'v'):
            atlas_file, grid_file = paths(t, component, t['constituents'][0])
            if not atlas_file.is_file():
                raise FileNotFoundError(f'Missing TPXO {component} atlas: {atlas_file}')
            if not grid_file.is_file():
                raise FileNotFoundError(f'Missing TPXO grid: {grid_file}')
    elif t['model'].upper() == 'FES2014':
        for constituent in t['constituents']:
            for component in ('t', 'u', 'v'):
                atlas_file, _ = paths(t, component, constituent)
                if not atlas_file.is_file():
                    raise FileNotFoundError(f'Missing FES2014 {component} constituent: {atlas_file}')
    else:
        raise ValueError(f'Unsupported TIDE_MODEL: {t["model"]}')
    if not Path(config.COORDINATES_BDY).is_file():
        raise FileNotFoundError('Generate coordinates.bdy.nc with make_boundary.py first')
    target_dir=Path(config.TIDE_OUTPUT_DIR);target_dir.mkdir(parents=True,exist_ok=True)
    LOG.info('Selected %d %s constituents', len(t['constituents']), t['model'])
    start=time.monotonic();total=len(t['constituents'])*3;done=0
    with Dataset(config.COORDINATES_BDY) as bdy,Dataset(config.COORDINATES) as coords:
        for constituent in t['constituents']:
            for typ in 'tuv':
                i=np.asarray(bdy['nbi'+typ][0],int)-1
                j=np.asarray(bdy['nbj'+typ][0],int)-1
                rim=np.asarray(bdy['nbr'+typ][0],int)
                lon=np.asarray(bdy['glam'+typ][0],float)
                lat=np.asarray(bdy['gphi'+typ][0],float)
                if typ=='t':
                    harmonic=tide_component(config,'t',constituent,lon,lat)
                else:
                    u=tide_component(config,'u',constituent,lon,lat)
                    v=tide_component(config,'v',constituent,lon,lat)
                    co,si=grid_angle(coords,typ,i,j)
                    harmonic=u*co+v*si if typ=='u' else -u*si+v*co
                if not np.isfinite(harmonic).all():
                    raise ValueError('Nonfinite harmonic: '+constituent+' '+typ)
                var='z' if typ=='t' else typ
                output=target_dir/f'{config.PROJECT_NAME}_bdytide_{t["model"]}_{constituent}_grid_{typ.upper()}.nc'
                pending=output.with_name(output.stem+'.pending.nc')
                try:
                    with Dataset(pending, 'w', format='NETCDF4') as out:
                        out.createDimension('xb', len(i))
                        out.createDimension('yb', 1)
                        out.createDimension('time_counter', None)
                        out.createVariable('xb', 'i4', ('xb',))[:] = np.arange(1, len(i)+1, dtype='i4')
                        out.createVariable('yb', 'i4', ('yb',))[:] = [1]
                        for name, values in (('nbidta', i+1), ('nbjdta', j+1), ('nbrdta', rim)):
                            out.createVariable(name, 'i4', ('yb', 'xb'), zlib=True, complevel=2)[0, :] = values
                        for name, values, units in (('nav_lon', lon, 'degrees_east'),
                                                     ('nav_lat', lat, 'degrees_north')):
                            field = out.createVariable(name, 'f4', ('yb', 'xb'), zlib=True, complevel=2)
                            field[0, :] = values
                            field.units = units
                        for name, values in ((var+'1', harmonic.real), (var+'2', harmonic.imag)):
                            field = out.createVariable(name, 'f4', ('yb', 'xb'), zlib=True, complevel=2)
                            field[0, :] = values
                            field.units = 'm' if typ == 't' else 'm s-1'
                        out.setncatts(dict(Author=config.AUTHOR, tidal_atlas=t['model'], constituent=constituent,
                            convention='pyBDY: g=atan2(-Im,Re); z1=A*cos(g), z2=A*sin(g); nodal corrections by NEMO'))
                    pending.replace(output)
                finally:
                    if pending.exists():pending.unlink()
                done+=1;elapsed=time.monotonic()-start
                LOG.info('DONE %d/%d %.1f%% file=%s elapsed=%.1fs eta=%.1fs',
                         done,total,100*done/total,output.name,elapsed,
                         elapsed/done*(total-done))
    LOG.info('COMPLETE %d tidal files in %.1fs',done,time.monotonic()-start)

Path(config.LOG_DIR).mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO,
    format='%(asctime)s %(levelname)-7s %(message)s',
    handlers=[logging.StreamHandler(),
              logging.FileHandler(Path(config.LOG_DIR)/'6_make_tides.log', mode='a')])
LOG.info('Starting tidal boundary generation: %s', config.TIDE_MODEL)
LOG.info('Constituents: %s', ', '.join(config.TIDE_CONSTITUENTS))
try:
    if config.TIDE_GENERATE_BOUNDARY:
        generate()
    generate_sal()
except Exception:
    LOG.exception('Tidal boundary generation failed')
    raise
