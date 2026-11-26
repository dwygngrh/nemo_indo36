# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
# Beginner guide: Run this processing step after its required input files are ready. Read the configuration in config.py first.

from pathlib import Path
from datetime import datetime, timezone, date, timedelta
from collections import OrderedDict
from contextlib import ExitStack
import logging
import time

import numpy as np
import xarray as xr
from netCDF4 import Dataset, date2num
from scipy.ndimage import distance_transform_edt
from scipy.interpolate import RegularGridInterpolator
import config
from zps_depth import velocity_depth_from_w_metric

LOG = logging.getLogger("make_ocean_boundary")
EPOCH = "seconds since 1970-01-01 00:00:00"

def xyz(lon, lat):
    lo = np.deg2rad(np.asarray(lon, dtype=float))
    la = np.deg2rad(np.asarray(lat, dtype=float))
    return np.column_stack((np.cos(la).ravel()*np.cos(lo).ravel(),
                            np.cos(la).ravel()*np.sin(lo).ravel(),
                            np.sin(la).ravel()))

def read_native(ds, names, j, i, nz=None):
    """Memory-bounded paired boundary indexing on native NEMO grids.

    Group by grid row to avoid netCDF4's orthogonal indexing semantics
    and avoid loading an entire 75-level domain into RAM.
    """
    j = np.asarray(j, dtype=np.intp)
    i = np.asarray(i, dtype=np.intp)
    for name in names:
        if name not in ds.variables:
            continue
        var = ds[name]
        if nz is not None and var.ndim not in (3, 4):
            continue
        if nz is None and var.ndim not in (2, 3, 4):
            continue
        levels = var.shape[-3] if nz is not None else None
        if nz is not None and levels != nz:
            continue
        result = np.empty((nz, len(i)) if nz is not None else (len(i),), dtype=float)
        for row in np.unique(j):
            positions = np.flatnonzero(j == row)
            columns = i[positions]
            unique_columns, inverse = np.unique(columns, return_inverse=True)
            if nz is not None:
                slab = (var[0, :, row, unique_columns] if var.ndim == 4
                        else var[:, row, unique_columns])
                # netCDF4 returns (level, column) for a single row.
                data = np.ma.asarray(slab).reshape(nz, len(unique_columns))
                result[:, positions] = np.ma.filled(data[:, inverse], np.nan)
            else:
                if var.ndim == 4:
                    slab = var[0, 0, row, unique_columns]
                elif var.ndim == 3:
                    slab = var[0, row, unique_columns]
                else:
                    slab = var[row, unique_columns]
                data = np.ma.asarray(slab).reshape(len(unique_columns))
                result[positions] = np.ma.filled(data[inverse], np.nan)
        return result
    raise KeyError("Missing compatible native variable: " + str(names))

def boundary_geometry(bdy, mesh, domain, typ, nlevels):
    suffix=typ.lower()
    i=np.asarray(bdy["nbi"+suffix][0],dtype=int)-1
    j=np.asarray(bdy["nbj"+suffix][0],dtype=int)-1
    r=np.asarray(bdy["nbr"+suffix][0],dtype=int)
    lon=np.asarray(bdy["glam"+suffix][0],dtype=float)
    lat=np.asarray(bdy["gphi"+suffix][0],dtype=float)
    if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
        raise ValueError("Boundary contains invalid longitude/latitude")
    masks={"t":"tmask","u":"umask","v":"vmask"}
    evars={"t":("e3t_0",),"u":("e3u_0",),"v":("e3v_0",)}
    if suffix == 't':
        # Stored T-centre depths preserve the observed ZPS bottom correction.
        z=None
        for ds in (mesh, domain):
            try:
                z=read_native(ds,("gdept_0","gdept"),j,i,nz=nlevels)
                break
            except KeyError:
                continue
        if z is None:
            raise KeyError('Missing native 3-D gdept_0 for T-point ZPS depths')
    else:
        metric={"u":"e3uw_0","v":"e3vw_0"}[suffix]
        z=velocity_depth_from_w_metric(read_native(domain,(metric,),j,i,nz=nlevels))
    e=read_native(domain,evars[suffix],j,i,nz=nlevels)
    wet=read_native(mesh,(masks[suffix],),j,i,nz=nlevels)>0
    if z.shape != e.shape or z.shape != wet.shape:
        raise ValueError("Native depth/thickness/mask mismatch")
    return i,j,r,lon,lat,z,e,wet

def reference_horizontal(source, name, ti, lon, lat):
    """Jouanno/Morvan two-stage nearest interpolation (myinterp method='nearest').

    Stage 1: fill invalid values on a cropped CMEMS source grid using the
    nearest valid source cell. Stage 2: interpolate the filled grid to NEMO
    boundary points with nearest-neighbour interpolation. Repeat by level.
    The source file's original lon/lat axes and wet masks are retained.
    """
    field = source[name]
    dims = field.dims
    zdim = next((d for d in dims if d.lower() in
                 ('depth','deptht','depthu','depthv','lev')), None)
    ydim = next((d for d in dims if d.lower() in ('latitude','lat','y')), None)
    xdim = next((d for d in dims if d.lower() in ('longitude','lon','x')), None)
    if ydim is None or xdim is None:
        raise ValueError(f'Unsupported source dimensions for {name}: {dims}')
    xx = np.asarray(field[xdim].values, dtype=float)
    yy = np.asarray(field[ydim].values, dtype=float)
    if xx.ndim != 1 or yy.ndim != 1:
        raise ValueError('CMEMS nearest interpolation requires regular 1D source axes')
    if not (np.isfinite(xx).all() and np.isfinite(yy).all()):
        raise ValueError(f'{name}: CMEMS longitude/latitude axes contain invalid values')
    if not (np.all(np.diff(xx)>0) or np.all(np.diff(xx)<0)) or not (np.all(np.diff(yy)>0) or np.all(np.diff(yy)<0)):
        raise ValueError(f'{name}: CMEMS coordinate axes must be strictly monotonic')
    target_lon = np.asarray(lon, dtype=float).copy()
    target_lat = np.asarray(lat, dtype=float)
    if np.nanmin(xx) >= 0:
        target_lon %= 360
    else:
        target_lon = (target_lon + 180) % 360 - 180
    # Longitude is periodic. Shift targets relative to the source axis.
    center = (xx[0] + xx[-1]) / 2
    target_lon += 360 * np.round((center - target_lon) / 360)
    if np.any(target_lat < yy.min()) or np.any(target_lat > yy.max()):
        raise ValueError(f'{name}: target boundary latitude outside CMEMS source')
    if np.any(target_lon < xx.min()) or np.any(target_lon > xx.max()):
        raise ValueError(f'{name}: target boundary longitude outside CMEMS source')
    dx = np.median(np.abs(np.diff(xx)))
    dy = np.median(np.abs(np.diff(yy)))
    ix = np.where((xx >= target_lon.min()-2*dx) & (xx <= target_lon.max()+2*dx))[0]
    iy = np.where((yy >= target_lat.min()-2*dy) & (yy <= target_lat.max()+2*dy))[0]
    if len(ix) < 2 or len(iy) < 2:
        raise ValueError(f'{name}: insufficient source cells around boundary')
    sub = field.isel({xdim:slice(ix[0],ix[-1]+1),
                      ydim:slice(iy[0],iy[-1]+1)})
    if 'time' in sub.dims:
        sub = sub.isel(time=ti)
    axes = (np.asarray(sub[ydim].values), np.asarray(sub[xdim].values))
    values = np.asarray(sub.transpose(*(([zdim] if zdim else [])+[ydim,xdim])).values,
                        dtype=float)
    if not zdim:
        values = values[None,:,:]
    points = np.column_stack((target_lat, target_lon))
    result = np.empty((values.shape[0], len(lon)), dtype=float)
    for k, slab in enumerate(values):
        # The reference treats zero as missing; this implementation retains
        # physically valid zeros and masks NaN/fill values instead.
        valid = np.isfinite(slab) & (np.abs(slab) < 1e15)
        if not valid.any():
            # Jouanno/Morvan reference: a fully masked level inherits the
            # previous valid level (rather than producing an all-NaN profile).
            if k == 0:
                raise ValueError(f"{name}: top source level is entirely missing")
            result[k] = result[k-1]
            continue
        if not valid.all():
            # First nearest operation: fill source land/NaN cells.
            nearest = distance_transform_edt(~valid, return_distances=False,
                                             return_indices=True)
            slab = slab[tuple(nearest)]
        # Second nearest operation: source grid to NEMO boundary.
        interp = RegularGridInterpolator(axes, slab, method='nearest',
                                         bounds_error=True)
        result[k] = interp(points)
    return result if zdim else result[0]

def vertical_interpolate(depth, values, target_depth, wet):
    """JIT-parallel vertical interpolation preserving linear ZPS mapping."""
    from jit_kernels import vertical_interpolate as kernel
    return kernel(depth, values, target_depth, wet, config.BOUNDARY_NUMBA_THREADS)


def read_source_field(source, name, ti, jj, ii):
    field=source[name]
    dims=field.dims
    zdim=next((d for d in dims if d.lower() in ("depth","deptht","depthu","depthv","lev")),None)
    ydim=next((d for d in dims if d.lower() in ("latitude","lat","y")),None)
    xdim=next((d for d in dims if d.lower() in ("longitude","lon","x")),None)
    if ydim is None or xdim is None:
        raise ValueError("Unsupported GLORYS spatial dimensions: "+str(dims))
    field=field.isel(time=ti) if "time" in dims else field
    field=field.isel({ydim:xr.DataArray(jj,dims="point"),
                      xdim:xr.DataArray(ii,dims="point")})
    if zdim:
        return np.asarray(field.transpose(zdim,"point").values,dtype=float)
    return np.asarray(field.transpose("point").values,dtype=float)

def grid_angles(coordinates, typ, i, j):
    lonname="glam"+typ
    latname="gphi"+typ
    lon=np.asarray(coordinates[lonname][0,0,:,:],dtype=float)
    lat=np.asarray(coordinates[latname][0,0,:,:],dtype=float)
    left=np.maximum(i-1,0)
    right=np.minimum(i+1,lon.shape[1]-1)
    dlon=(lon[j,right]-lon[j,left]+180)%360-180
    dlat=lat[j,right]-lat[j,left]
    east=dlon*np.cos(np.deg2rad(lat[j,i]))
    north=dlat
    norm=np.hypot(east,north)
    if np.any(norm<1e-12):
        raise ValueError("Cannot infer native grid rotation at degenerate coordinate points")
    return east/norm,north/norm

def open_daily_cmems(stack, directory, template, start_date, end_date):
    """Open the five daily files produced by download_cmems.py.

    Each grid has its own daily time series; retain original CMEMS spatial
    coordinates and map the reference variable aliases back to canonical names.
    """
    fields = {"gridT": ("votemper", "thetao"),
              "gridS": ("vosaline", "so"),
              "gridU": ("vozocrtx", "uo"),
              "gridV": ("vomecrty", "vo"),
              "grid2D": ("sossheig", "zos")}
    opened = []
    for grid, (reference, canonical) in fields.items():
        files = []
        current = date.fromisoformat(start_date)
        last = date.fromisoformat(end_date)
        while current <= last:
            stamp = current.strftime("%Y%m%d")
            next_stamp = (current + timedelta(days=1)).strftime("%Y%m%d")
            file = Path(directory) / template.format(date=stamp, next_date=next_stamp, grid=grid)
            if not file.is_file():
                raise FileNotFoundError(f"Missing {grid} boundary source: {file}")
            files.append(file)
            current += timedelta(days=1)
        parts = []
        for file in files:
            ds = stack.enter_context(xr.open_dataset(file))
            found = reference if reference in ds else canonical if canonical in ds else None
            if found is None:
                raise ValueError(f"Missing {reference}/{canonical} in {file}")
            # Native GLORYS uses time_counter; CMEMS uses time.
            if "time" not in ds.dims and "time_counter" in ds.dims:
                ds = ds.rename({"time_counter": "time"})
            if "time" not in ds.coords:
                raise ValueError(f"Missing time/time_counter coordinate in {file}")
            parts.append(ds[[found]].rename({found: canonical}) if found != canonical else ds[[found]])
        selected = xr.concat(parts, dim="time", join="exact",
                             coords="minimal", compat="equals")
        selected = selected.sortby("time")
        if selected.indexes["time"].has_duplicates:
            raise ValueError(f"Duplicate CMEMS time records in {grid}")
        opened.append(selected)
    reference_time = opened[0].indexes["time"]
    for grid, dataset in zip(list(fields)[1:], opened[1:]):
        if not dataset.indexes["time"].equals(reference_time):
            raise ValueError(f"Time axis mismatch between gridT and {grid}")
    # Preserve each native grid independently: GLORYS T/U/V may have distinct
    # horizontal coordinates; merging would silently regrid or align them.
    return {key: ds for key, ds in zip(fields, opened)}



def horizontal_native(source, name, ti, lon, lat):
    """Native GLORYS staggered curvilinear source: two-stage nearest mapping."""
    from scipy.spatial import cKDTree
    ds = source
    field = ds[name]
    if "time" in field.dims:
        field = field.isel(time=ti)
    zdim = next((d for d in field.dims if d.lower() in
                 ("depth","deptht","depthu","depthv","lev")), None)
    lonname = next((n for n in ("nav_lon","longitude","lon") if n in ds), None)
    latname = next((n for n in ("nav_lat","latitude","lat") if n in ds), None)
    if lonname is None or latname is None:
        raise ValueError("Native source grid coordinates absent")
    sx = np.asarray(ds[lonname].values)
    sy = np.asarray(ds[latname].values)
    if sx.ndim == sy.ndim == 1:
        sx, sy = np.meshgrid(sx,sy)
    while sx.ndim>2:
        sx=sx[0]
    while sy.ndim>2:
        sy=sy[0]
    vals = np.asarray(field.values,dtype=float)
    if zdim is None:
        vals=vals[None,:,:]
    if vals.shape[-2:] != sx.shape:
        raise ValueError(f"Native {name} field and coordinate grid shapes differ")
    def xyz(x,y):
        x=np.deg2rad(x)
        y=np.deg2rad(y)
        return np.column_stack((np.cos(y)*np.cos(x),np.cos(y)*np.sin(x),np.sin(y)))
    source_ok=np.isfinite(sx)&np.isfinite(sy)
    target_xyz=xyz(np.asarray(lon),np.asarray(lat))
    grid_tree=cKDTree(xyz(sx[source_ok],sy[source_ok]))
    _,target_idx=grid_tree.query(target_xyz)
    result=np.empty((len(vals),len(lon)))
    for k, slab in enumerate(vals):
        valid=source_ok&np.isfinite(slab)&(np.abs(slab)<1e15)
        if not valid.any():
            if k == 0:
                raise ValueError(f"{name}: top source level is entirely missing")
            result[k] = result[k-1]
            continue
        filled=slab.copy()
        missing=source_ok&~valid
        if missing.any():
            valid_tree=cKDTree(xyz(sx[valid],sy[valid]))
            _,idx=valid_tree.query(xyz(sx[missing],sy[missing]))
            filled[missing]=slab[valid][idx]
        result[k]=filled[source_ok][target_idx]
    return result if zdim else result[0]


def native_grid_angle(ds, lon, lat):
    """Source i-axis bearing on curvilinear GLORYS grid, sampled at targets."""
    from scipy.spatial import cKDTree
    x=np.asarray(ds["nav_lon"].values,dtype=float)
    y=np.asarray(ds["nav_lat"].values,dtype=float)
    while x.ndim>2:
        x=x[0]
    while y.ndim>2:
        y=y[0]
    dx=((np.roll(x,-1,axis=1)-np.roll(x,1,axis=1)+180)%360-180)*np.cos(np.deg2rad(y))
    dy=np.roll(y,-1,axis=1)-np.roll(y,1,axis=1)
    dx[:,0]=((x[:,1]-x[:,0]+180)%360-180)*np.cos(np.deg2rad(y[:,0]))
    dy[:,0]=y[:,1]-y[:,0]
    dx[:,-1]=((x[:,-1]-x[:,-2]+180)%360-180)*np.cos(np.deg2rad(y[:,-1]))
    dy[:,-1]=y[:,-1]-y[:,-2]
    norm=np.hypot(dx,dy)
    valid=np.isfinite(x)&np.isfinite(y)&(norm>1e-12)
    def xyz(a,b):
        a=np.deg2rad(a)
        b=np.deg2rad(b)
        return np.column_stack((np.cos(b)*np.cos(a),np.cos(b)*np.sin(a),np.sin(b)))
    tree=cKDTree(xyz(x[valid],y[valid]))
    _,idx=tree.query(xyz(np.asarray(lon),np.asarray(lat)))
    return (dx[valid]/norm[valid])[idx],(dy[valid]/norm[valid])[idx]


def source_horizontal(sources, grid, name, ti, lon, lat, mode, native_indices=None):
    ds=sources[grid]
    if mode == "CMEMS":
        # CMEMS products are regular latitude/longitude grids. Use their
        # own 1-D axes (not GLORYS curvilinear nav_lon/nav_lat).
        return reference_horizontal(ds,name,ti,lon,lat)
    if mode == "GLORYS":
        # Direct native indexing is valid only when source and target grid
        # dimensions and geographic positions match at the boundary points.
        if native_indices is not None:
            jj, ii = native_indices
            field = ds[name]
            ydim, xdim = field.dims[-2:]
            sx = ds.get("nav_lon")
            sy = ds.get("nav_lat")
            if sx is not None and sy is not None and sx.shape[-2:] == field.shape[-2:]:
                xx = np.asarray(sx.values)
                yy = np.asarray(sy.values)
                while xx.ndim > 2:
                    xx = xx[0]
                while yy.ndim > 2:
                    yy = yy[0]
                if (np.max(jj) < xx.shape[0] and np.max(ii) < xx.shape[1]
                    and np.all(np.abs((xx[jj,ii]-lon+180)%360-180) < 1e-5)
                    and np.all(np.abs(yy[jj,ii]-lat) < 1e-5)):
                    LOG.debug("GLORYS direct native indexing %s/%s", grid, name)
                    return read_source_field(ds,name,ti,jj,ii)
        # Different native grids: map from the correct source staggering.
        return horizontal_native(ds,name,ti,lon,lat)
    raise ValueError(f"Unsupported boundary source type: {mode}")


def source_depth(ds, name):
    field=ds[name]
    for d in field.dims:
        if d.lower() in ("depth","deptht","depthu","depthv","lev"):
            return np.asarray(ds[d].values,dtype=float)
    raise ValueError(f"Missing depth axis for {name}")

def output_groups(times, frequency):
    """Group daily source records by calendar month or year."""
    if frequency not in ("monthly", "yearly"):
        raise ValueError("BOUNDARY_OUTPUT_FREQUENCY must be monthly or yearly")
    groups = OrderedDict()
    for k, t in enumerate(times):
        day = np.datetime64(t, "D")
        label = str(day)[:7] if frequency == "monthly" else str(day)[:4]
        groups.setdefault(label, []).append(k)
    return groups


def boundary_output_name(typ, label):
    stem = Path(config.BOUNDARY_OUTPUT_FILENAMES[typ]).stem
    return f"{stem}_y{label[:4]}" + (f"m{label[5:7]}" if len(label) == 7 else "") + ".nc"


def generate():
    if not Path(config.COORDINATES_BDY).exists():
        raise FileNotFoundError("Run python 1_make_boundary_coordinates.py first: "+str(config.COORDINATES_BDY))
    mode = config.BOUNDARY_SOURCE_TYPE.upper()
    if mode not in ("CMEMS","GLORYS"):
        raise ValueError("BOUNDARY_SOURCE_TYPE must be CMEMS or GLORYS")
    source_directories = {
        "CMEMS": Path(config.CMEMS_BOUNDARY_DIR),
        "GLORYS": Path(config.GLORYS_BOUNDARY_DIR),
    }
    directory = source_directories[mode]
    template = config.CMEMS_BOUNDARY_FILENAME if mode == "CMEMS" else config.GLORYS_BOUNDARY_FILENAME
    LOG.info('SOURCE CONFIG boundary_type=%s directory=%s filename_template=%s', mode, directory, template)
    LOG.info('SOURCE GEOMETRY %s', 'regular geographic coordinates (independent files, common geographic grid)' if mode == 'CMEMS' else 'native curvilinear staggered ORCA coordinates')
    if mode == 'GLORYS' and config.GLORYS_VELOCITY_FRAME != 'grid':
        raise ValueError('GLORYS branch follows Jouanno/Morvan grid-aligned velocity convention; set GLORYS_VELOCITY_FRAME="grid"')
    LOG.info('SOURCE VELOCITY FRAME %s', 'geographic east/north, rotate to NEMO (CMEMS)' if mode == 'CMEMS' else 'native grid-aligned U/V, no cross-grid interpolation or rotation (GLORYS)')
    LOG.info('DESTINATION NEMO C-grid T/U/V; horizontal=per-source-grid two-stage nearest; vertical=linear interpolation; workers_configured=%d', int(config.NPROCS))
    LOG.info('NEMO FILES coordinates=%s coordinates_bdy=%s mesh_mask=%s domain_cfg=%s', config.COORDINATES, config.COORDINATES_BDY, config.MESH_MASK, config.DOMAIN_CFG)
    LOG.info('PERFORMANCE configured NPROCS=%d (check implementation for effective worker usage)', int(config.NPROCS))
    LOG.info('OUTPUT DIRECTORY %s', config.OCEAN_BDY_DIR)
    if not directory.is_dir():
        raise FileNotFoundError("Boundary source directory missing: " + str(directory))
    Path(config.OCEAN_BDY_DIR).mkdir(parents=True,exist_ok=True)
    with Dataset(config.COORDINATES_BDY) as bdy, Dataset(config.MESH_MASK) as mesh, Dataset(config.DOMAIN_CFG) as domain, Dataset(config.COORDINATES) as coords:
        nlevels = domain["e3t_0"].shape[-3]
        if nlevels < 1:
            raise ValueError("Invalid NEMO vertical level count")
        LOG.info("Detected NEMO vertical levels from domain_cfg.nc: %d", nlevels)
        with ExitStack() as stack:
            # Include calendar-day guard records on both sides of the model run.
            # datetime.timedelta correctly handles leap days and year boundaries.
            start_day = date.fromisoformat(config.START_DATE)
            end_day = date.fromisoformat(config.END_DATE)
            before = config.BOUNDARY_DAYS_BEFORE
            after = config.BOUNDARY_DAYS_AFTER
            if end_day < start_day:
                raise ValueError("END_DATE must not precede START_DATE")
            if any(type(n) is not int or n < 0 for n in (before, after)):
                raise ValueError("BOUNDARY_DAYS_BEFORE/AFTER must be nonnegative integers")
            source_start = start_day - timedelta(days=before)
            source_end = end_day + timedelta(days=after)
            LOG.info('SIMULATION DATE RANGE start=%s end=%s', start_day, end_day)
            LOG.info('BOUNDARY GUARD DAYS before=%d after=%d', before, after)
            LOG.info('SOURCE DATE RANGE start=%s end=%s', source_start, source_end)
            LOG.info('SOURCE FILE COUNT expected=%d per variable/grid', (source_end-source_start).days+1)
            source=open_daily_cmems(stack,directory,template,
                                    source_start.isoformat(),source_end.isoformat())
            times=np.asarray(source["gridT"].time.values)
            for grid, ds in source.items():
                LOG.info('SOURCE DATA grid=%s variables=%s dimensions=%s', grid, ','.join(ds.data_vars), dict(ds.sizes))
            if not times.size:
                raise ValueError("Empty GLORYS time axis")
            if not all(k in source[g] for g,k in (("gridT","thetao"),("gridS","so"),("gridU","uo"),("gridV","vo"),("grid2D","zos"))):
                raise ValueError("Missing one of thetao,so,uo,vo,zos in GLORYS files")
            
            frequency = config.BOUNDARY_OUTPUT_FREQUENCY.lower()
            groups = output_groups(times, frequency)
            LOG.info("BOUNDARY OUTPUT frequency=%s periods=%s", frequency, list(groups))
            LOG.info("Guard records are assigned to their own calendar periods; ensure "
                     "NEMO can access adjacent period files when interpolating across boundaries")
            for typ in ("t","u","v"):
                i,j,r,lon,lat,z,e,wet=boundary_geometry(bdy,mesh,domain,typ,nlevels)
                LOG.info('GRID %s boundary points=%d; reference-style two-stage nearest',
                         typ.upper(),len(i))
                dim="xb"+typ
                for label, indices in groups.items():
                    target=Path(config.OCEAN_BDY_DIR)/boundary_output_name(typ, label)
                    pending=target.with_suffix(".pending.nc")
                    try:
                        with Dataset(pending,"w") as out:
                            out.setncattr("Author",config.AUTHOR)
                            out.setncattr("validation_status","NOT YET VALIDATED against a NEMO 4.2.2 run")
                            out.setncattr("reference_method","J. Jouanno / G. Morvan: two-stage nearest, linear vertical, mask, thickness-weighted barotropic split")
                            out.setncattr("nemo_vertical_levels",nlevels)
                            out.setncattr("source_type",mode)
                            out.setncattr("output_frequency",frequency)
                            out.setncattr("output_period",label)
                            out.createDimension("time_counter",None)
                            out.createDimension("z",nlevels)
                            out.createDimension("yb",1)
                            out.createDimension(dim,len(i))
                            tv=out.createVariable("time_counter","f8",("time_counter",))
                            tv.units=EPOCH
                            tv.calendar="gregorian"
                            # Boundary index variables belong in coordinates.bdy.nc,
                            # not in the forcing fields; use the grid-specific file
                            # as the authoritative boundary ordering.
                            for n,a in (("gdep"+typ,z),("e3"+typ,np.where(wet,e,0))):
                                out.createVariable(n,"f4",("z","yb",dim),zlib=True)[:,0,:]=a
                            names={"t":("votemper","vosaline","sossheig"),
                                   "u":("vozocrtx","vobtcrtx"),
                                   "v":("vomecrty","vobtcrty")}[typ]
                            variables={}
                            for name in names:
                                is3d=name in ("votemper","vosaline","vozocrtx","vomecrty")
                                shape=("time_counter","z","yb",dim) if is3d else ("time_counter","yb",dim)
                                variables[name]=out.createVariable(name,"f4",shape,zlib=True,complevel=1)
                            for k,source_k in enumerate(indices):
                                t = times[source_k]
                                started=time.monotonic()
                                dt=datetime.fromtimestamp(int(t.astype("datetime64[s]").astype("int64")), tz=timezone.utc).replace(tzinfo=None)
                                tv[k]=date2num(dt,EPOCH)
                                if typ=="t":
                                    for var,src in (("votemper","thetao"),("vosaline","so")):
                                        grid = "gridT" if src == "thetao" else "gridS"
                                        raw=source_horizontal(source,grid,src,source_k,lon,lat,mode, native_indices=(j,i))
                                        depth=source_depth(source[grid],src)
                                        variables[var][k,:,0,:]=vertical_interpolate(depth,raw,z,wet)
                                    ssh=source_horizontal(source,"grid2D","zos",source_k,lon,lat,mode, native_indices=(j,i))
                                    variables["sossheig"][k,0,:]=np.where(wet[0],ssh,0.0)
                                else:
                                    if mode == "GLORYS":
                                        # Jouanno/Morvan native-grid approach: U and V are
                                        # independent staggered components. Never interpolate
                                        # V onto U (or U onto V), and do not rotate already
                                        # grid-aligned GLORYS velocities a second time.
                                        src_grid, src_var = (("gridU", "uo") if typ == "u"
                                                             else ("gridV", "vo"))
                                        velocity = vertical_interpolate(
                                            source_depth(source[src_grid], src_var),
                                            source_horizontal(source, src_grid, src_var,
                                                              source_k, lon, lat, mode, native_indices=(j,i)), z, wet)
                                    else:
                                        # CMEMS velocities are geographic east/north and
                                        # share T-point positions. Both components must be
                                        # sampled at the target U or V points and rotated.
                                        east = vertical_interpolate(
                                            source_depth(source["gridU"], "uo"),
                                            source_horizontal(source, "gridU", "uo",
                                                              source_k, lon, lat, mode, native_indices=(j,i)), z, wet)
                                        north = vertical_interpolate(
                                            source_depth(source["gridV"], "vo"),
                                            source_horizontal(source, "gridV", "vo",
                                                              source_k, lon, lat, mode, native_indices=(j,i)), z, wet)
                                        co, siang = grid_angles(coords, typ, i, j)
                                        velocity = (east * co[None, :] + north * siang[None, :]
                                                    if typ == "u" else
                                                    -east * siang[None, :] + north * co[None, :])
                                    thickness=np.where(wet,e,0)
                                    depth_total=thickness.sum(axis=0)
                                    barotropic=np.divide((velocity*thickness).sum(axis=0),depth_total,
                                        out=np.zeros_like(depth_total),where=depth_total>0)
                                    v3="vozocrtx" if typ=="u" else "vomecrty"
                                    v2="vobtcrtx" if typ=="u" else "vobtcrty"
                                    # Reference decomposition: 3-D boundary velocity
                                    # is the baroclinic residual, while 2-D is the
                                    # thickness-weighted depth-mean transport velocity.
                                    variables[v3][k,:,0,:]=np.where(wet,velocity-barotropic[None,:],0.0)
                                    variables[v2][k,0,:]=barotropic
                                LOG.info("%s record %d/%d %.1f%% elapsed %.1fs",
                                         typ.upper(),k+1,len(indices),100*(k+1)/len(indices),
                                         time.monotonic()-started)
                        pending.replace(target)
                    finally:
                        if pending.exists():
                            pending.unlink()

Path(config.LOG_DIR).mkdir(parents=True,exist_ok=True)
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(message)s",
    handlers=[logging.StreamHandler(),
              logging.FileHandler(Path(config.LOG_DIR)/'7_make_ocean_boundary.log')])
generate()
