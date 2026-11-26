#!/usr/bin/env python3
# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
"""INDO36 SEA polygon -> interactive GUI -> edited mask -> GEBCO -> NEMO bathymetry.

Requires numpy, scipy, xarray, netCDF4, shapely>=2, fiona, pyproj, tkinter, matplotlib.
Natural interpolation also needs MetPy.
"""
import argparse
import configparser
from pathlib import Path
import numpy as np
import xarray as xr
from scipy.ndimage import label, gaussian_filter, distance_transform_edt
from scipy.interpolate import griddata
from scipy.interpolate import RegularGridInterpolator



def polygon_land_mask(lons, lats, shp_path, chunk_size=100_000):
    """Classify NEMO T-grid centers inside shapefile polygons (EPSG:4326)."""
    import fiona
    from shapely import __version__ as shapely_version
    if int(shapely_version.split('.')[0]) < 2:
        raise RuntimeError('Shapely >= 2.0 required for vectorized polygon classification')
    from shapely.geometry import shape
    from shapely import points, STRtree
    from pyproj import CRS, Transformer
    from shapely.ops import transform
    from shapely.validation import make_valid

    polygons = []
    with fiona.open(shp_path) as source:
        crs = CRS.from_user_input(source.crs_wkt or source.crs or 'EPSG:4326')
        transformer = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
        for feature in source:
            if feature['geometry'] is None:
                continue
            geom = shape(feature['geometry'])
            if geom.is_empty:
                continue
            if not geom.is_valid:
                geom = make_valid(geom)
            if not crs.equals(CRS.from_epsg(4326)):
                geom = transform(transformer.transform, geom)
            if not geom.is_empty:
                polygons.append(geom)
    if not polygons:
        raise ValueError('No usable polygons in shapefile')
    tree = STRtree(polygons)
    result = np.zeros(lons.size, dtype=bool)
    flatlon, flatlat = lons.ravel(), lats.ravel()
    for start in range(0, result.size, chunk_size):
        stop = min(start + chunk_size, result.size)
        q = points(flatlon[start:stop], flatlat[start:stop])
        hits = tree.query(q, predicate='intersects')
        if hits.size:
            result[start + np.unique(hits[0])] = True
        print(f'Polygon classification: {stop:,}/{result.size:,}', flush=True)
    return result.reshape(lons.shape)


def fill_ocean_zeros_linear(depth, ocean_mask, tile=256, halo=64):
    """Fill ocean zeros using 2-D linear interpolation on local grid-index tiles.

    Values beyond the local convex hull use nearest-neighbor fallback.
    This preserves the original GEBCO bathymetry at valid ocean cells.
    """
    missing = ocean_mask & (~np.isfinite(depth) | (depth <= 0))
    valid = ocean_mask & np.isfinite(depth) & (depth > 0)
    if not missing.any():
        return depth
    if not valid.any():
        raise ValueError('No positive-depth ocean cells available for filling')
    ny, nx = depth.shape
    print(f'Filling {missing.sum():,} ocean zero/missing cells by linear interpolation')
    # Global nearest is used only where no local linear interpolation is possible.
    nearest_index = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    for j0 in range(0, ny, tile):
        j1 = min(ny, j0 + tile)
        for i0 in range(0, nx, tile):
            i1 = min(nx, i0 + tile)
            target = missing[j0:j1, i0:i1]
            if not target.any():
                continue
            ys, xs = np.where(target)
            ys += j0
            xs += i0
            # Grow source window if the surrounding region contains too few wet cells.
            radius = halo
            while True:
                ja, jb = max(0, j0-radius), min(ny, j1+radius)
                ia, ib = max(0, i0-radius), min(nx, i1+radius)
                sy, sx = np.where(valid[ja:jb, ia:ib])
                sy += ja
                sx += ia
                if len(sy) >= 3 or (ja == 0 and jb == ny and ia == 0 and ib == nx):
                    break
                radius *= 2
            values = np.full(len(ys), np.nan)
            # Bound triangulation memory for large 2-D INDO36 tiles.
            if len(sy) > 12000:
                stride = int(np.ceil(len(sy) / 12000))
                sy, sx = sy[::stride], sx[::stride]
            if len(sy) >= 3:
                try:
                    values = griddata(np.column_stack((sx,sy)), depth[sy,sx],
                                      np.column_stack((xs,ys)), method='linear')
                except Exception:
                    pass
            fallback = ~np.isfinite(values)
            if fallback.any():
                yy = nearest_index[0,ys[fallback],xs[fallback]]
                xx = nearest_index[1,ys[fallback],xs[fallback]]
                values[fallback] = depth[yy,xx]
            depth[ys,xs] = values
    return depth

def run(args):
    # Stage 1: polygon-derived mask, then interactive edits.
    # GUI writes changes to temporary_mask.nc; final mask controls NEMO land.
    from netCDF4 import Dataset
    import tkinter as tk
    from mask_gui_nemo import NemoMaskEditor

    with xr.open_dataset(args.grid, decode_times=False) as grid:
        # Native NEMO coordinates may have (time,z,y,x) or (z,y,x).
        # Use T-grid positions; retain the native coordinate file unchanged.
        if 'glamt' not in grid or 'gphit' not in grid:
            raise ValueError('Expected glamt and gphit in NEMO coordinates.nc')
        lon, lat = grid['glamt'], grid['gphit']
        if lon.dims != lat.dims:
            raise ValueError(f'Coordinate dimension mismatch: {lon.dims}, {lat.dims}')
        for dim in ('time', 'z'):
            if dim in lon.dims:
                if lon.sizes[dim] != 1 or lat.sizes[dim] != 1:
                    raise ValueError(f'Expected singleton {dim} dimension')
                lon = lon.isel({dim: 0}, drop=True)
                lat = lat.isel({dim: 0}, drop=True)
        if lon.dims != ('y', 'x') or lat.dims != ('y', 'x'):
            raise ValueError(f'Expected final (y,x), got {lon.dims} and {lat.dims}')
        outvar = 'Bathymetry'
        lons, lats = lon.values, lat.values
        dims = lon.dims
        coords = {d: grid.coords[d] if d in grid.coords else np.arange(lon.sizes[d]) for d in dims}
        lon_attrs, lat_attrs = dict(lon.attrs), dict(lat.attrs)
    if lons.shape != lats.shape or lons.ndim != 2:
        raise ValueError('Target longitude and latitude must be matching 2-D arrays')
    if not np.all(np.isfinite(lons) & np.isfinite(lats)):
        raise ValueError('glamt/gphit contain missing or nonfinite values')
    if np.any((np.abs(lons) > 360) | (np.abs(lats) > 90)):
        raise ValueError('glamt/gphit contain coordinates outside valid lon/lat range')
    print(f'INDO36 glamt/gphit: shape={lons.shape}; lon={lons.min():.5f}..{lons.max():.5f}; lat={lats.min():.5f}..{lats.max():.5f}', flush=True)
    temporary = Path(args.temp_mask)
    temporary.parent.mkdir(parents=True, exist_ok=True)
    if temporary.exists():
        if not args.reuse_existing_mask:
            raise FileExistsError(
                f"Temporary mask already exists: {temporary}. "
                "It will NOT be overwritten. Set reuse_existing_mask = true "
                "in namelist_bathy to reuse it, or choose a different temp_mask filename."
            )
        print(f'Reusing existing temporary mask (no polygon regeneration): {temporary}', flush=True)
        # Validate before opening the GUI; never modify an incompatible file.
        with Dataset(temporary, 'r') as ds:
            if 'mask_rho' not in ds.variables:
                raise ValueError(f'{temporary} has no mask_rho variable')
            old_mask = np.ma.asarray(ds.variables['mask_rho'][:])
            if np.ma.is_masked(old_mask) and np.any(np.ma.getmaskarray(old_mask)):
                raise ValueError('Existing mask_rho contains missing values')
            if old_mask.shape != lons.shape or not np.all(np.isin(old_mask, (0, 1))):
                raise ValueError(f'Existing mask_rho must have shape {lons.shape} and only 0/1 values')
            if 'nav_lon' in ds.variables and 'nav_lat' in ds.variables:
                old_lon = np.asarray(ds.variables['nav_lon'][:])
                old_lat = np.asarray(ds.variables['nav_lat'][:])
                if old_lon.shape != lons.shape or old_lat.shape != lats.shape or not (
                    np.allclose(old_lon, lons, rtol=0, atol=1e-5) and
                    np.allclose(old_lat, lats, rtol=0, atol=1e-5)
                ):
                    raise ValueError('Existing temporary mask coordinates do not match coordinates.nc')
    else:
        print('Creating initial mask from SEA polygons ...', flush=True)
        initial_land = polygon_land_mask(lons, lats, args.land_shp, args.polygon_chunk)
        # Exclusive creation prevents accidental replacement, including concurrent runs.
        with Dataset(temporary, 'x', format='NETCDF4') as ds:
            ds.createDimension('y', lons.shape[0])
            ds.createDimension('x', lons.shape[1])
            for name, data, units in [('nav_lon',lons,'degrees_east'), ('nav_lat',lats,'degrees_north')]:
                v = ds.createVariable(name, 'f8', ('y','x'), zlib=True, complevel=2)
                v.units = units
                v[:] = data
            v = ds.createVariable('mask_rho','i1',('y','x'), zlib=True, complevel=2)
            v.long_name = 'Editable NEMO T-point mask: 0 land, 1 ocean'
            v[:] = (~initial_land).astype('i1')
            ds.setncattr('mask_source',args.land_shp)
            ds.setncattr('grid_source',args.grid)
        print(f'New temporary mask saved: {temporary}',flush=True)
    if not args.skip_gui:
        print('Opening GUI. Edit mask, click Save Mask, then Exit.',flush=True)
        root = tk.Tk()
        app = NemoMaskEditor(root, nc_path=str(temporary),
                             coastline_path=args.land_shp,
                             auto_load_coastline=args.show_coastline_gui)
        root.mainloop()
    with Dataset(temporary) as ds:
        mask = np.asarray(ds.variables['mask_rho'][:],dtype=np.int8)
    if mask.shape != lons.shape or not np.all(np.isin(mask,[0,1])):
        raise ValueError('Edited mask must have the grid shape and contain only 0/1')
    ocean = mask == 1
    land = ~ocean
    print(f'Edited mask: {land.sum():,} land, {ocean.sum():,} ocean cells',flush=True)
    if not ocean.any():
        raise ValueError('No ocean cells remain after mask editing')
    # Stage 2: interpolate GEBCO only after GUI closes.
    with xr.open_dataset(args.gebco, decode_times=False) as src:
        lonname = next((v for v in ('lon', 'longitude') if v in src.coords), None)
        latname = next((v for v in ('lat', 'latitude') if v in src.coords), None)
        if lonname is None or latname is None:
            raise ValueError('GEBCO must have lon/lat (or longitude/latitude) coordinates')
        elevname = args.elevation_var
        if elevname not in src:
            raise ValueError(f'GEBCO variable {elevname!r} not found')
        if src[lonname].ndim != 1 or src[latname].ndim != 1:
            raise ValueError('GEBCO must use 1-D rectilinear lon/lat axes')
        # Match source longitude convention and subset before loading large global arrays.
        source_lon = src[lonname]
        if float(source_lon.max()) > 180 and float(source_lon.min()) >= 0:
            query_lon = np.mod(lons, 360.)
        else:
            query_lon = ((lons + 180.) % 360.) - 180.
        if np.ptp(query_lon) > 180:
            raise ValueError('Target crosses GEBCO longitude seam; split the domain or rewrap source longitude')
        # GEBCO axes are normally monotonic; avoid costly whole-domain sortby.
        if float(source_lon[0]) > float(source_lon[-1]):
            src = src.isel({lonname: slice(None, None, -1)})
        if float(src[latname][0]) > float(src[latname][-1]):
            src = src.isel({latname: slice(None, None, -1)})
        margin = args.margin
        sub = src[elevname].sel({lonname: slice(query_lon.min()-margin, query_lon.max()+margin),
                                 latname: slice(lats.min()-margin, lats.max()+margin)})
        if min(sub.sizes[lonname], sub.sizes[latname]) < 2:
            raise ValueError('GEBCO subset too small; check grid coverage and longitude convention')
        z = np.asarray(sub.transpose(latname, lonname).values, dtype=float)
        elevation = np.empty(lons.shape, dtype=np.float64)
        if args.interpolation in ('bilinear', 'nearest'):
            interp = RegularGridInterpolator(
                (sub[latname].values, sub[lonname].values), z,
                method='linear' if args.interpolation == 'bilinear' else 'nearest',
                bounds_error=False, fill_value=np.nan)
            flat = elevation.ravel()
            flat_lat, flat_lon = lats.ravel(), query_lon.ravel()
            for start in range(0, flat.size, 250_000):
                end = min(start + 250_000, flat.size)
                flat[start:end] = interp(np.column_stack((flat_lat[start:end], flat_lon[start:end])))
        else:
            # Sibson natural-neighbor interpolation (not scipy's linear triangulation).
            # Tile both the target grid and GEBCO source to avoid a global Delaunay
            # triangulation of potentially hundreds of millions of source points.
            try:
                from metpy.interpolate import natural_neighbor_to_points
            except ImportError as exc:
                raise ImportError('Natural-neighbor interpolation requires MetPy: pip install metpy') from exc
            source_lat = np.asarray(sub[latname].values)
            source_lon = np.asarray(sub[lonname].values)
            step = args.nn_tile
            halo = args.nn_halo
            for j0 in range(0, lats.shape[0], step):
                j1 = min(j0 + step, lats.shape[0])
                for i0 in range(0, lats.shape[1], step):
                    i1 = min(i0 + step, lats.shape[1])
                    qlat = lats[j0:j1, i0:i1]
                    qlon = query_lon[j0:j1, i0:i1]
                    # Halo is in GEBCO source grid cells; at least two cells
                    # beyond the target range are needed for the Voronoi stencil.
                    ja = max(0, np.searchsorted(source_lat, qlat.min()) - halo)
                    jb = min(len(source_lat), np.searchsorted(source_lat, qlat.max(), side='right') + halo)
                    ia = max(0, np.searchsorted(source_lon, qlon.min()) - halo)
                    ib = min(len(source_lon), np.searchsorted(source_lon, qlon.max(), side='right') + halo)
                    local_z = z[ja:jb, ia:ib]
                    xx, yy = np.meshgrid(source_lon[ia:ib], source_lat[ja:jb])
                    valid = np.isfinite(local_z)
                    if valid.sum() < 4:
                        raise ValueError(f'Insufficient GEBCO points for tile {j0}:{j1},{i0}:{i1}')
                    # MetPy uses planar geometry; locally scale longitude by cos(lat)
                    # to approximate physical distances at the tile latitude.
                    coslat = max(np.cos(np.deg2rad(float(np.mean(qlat)))), 1e-6)
                    points = np.column_stack((xx[valid] * coslat, yy[valid]))
                    targets = np.column_stack((qlon.ravel() * coslat, qlat.ravel()))
                    values = natural_neighbor_to_points(points, local_z[valid], targets)
                    elevation[j0:j1, i0:i1] = np.asarray(values).reshape(qlat.shape)
                print(f'Natural-neighbor rows completed: {j1}/{lats.shape[0]}', flush=True)
    # Missing GEBCO values outside polygons are filled from neighboring ocean depths.
    # Final EDITED mask is the sole authority for land, not GEBCO elevations.
    depth = np.where(np.isfinite(elevation) & (elevation < 0), -elevation, 0.0)
    # GEBCO zero/positive/NaN outside SEA polygons is an ocean hole.
    depth = fill_ocean_zeros_linear(depth, ocean, args.fill_tile, args.fill_halo)
    depth[ocean] = np.clip(depth[ocean], args.min_depth, args.max_depth)
    depth[land] = 0.0
    if args.sigma > 0:
        weights = gaussian_filter(ocean.astype(float), args.sigma)
        smooth = gaussian_filter(depth, args.sigma) / np.maximum(weights, 1e-12)
        depth[ocean] = np.clip(smooth[ocean], args.min_depth, args.max_depth)
    # Strict final edited-mask invariant: only land cells have zero depth.
    depth[land] = 0.0
    if not np.all(np.isfinite(depth[ocean])) or np.any(depth[ocean] <= 0):
        raise RuntimeError("Ocean cells contain zero, negative or invalid depth")
    if np.any(depth[land] != 0):
        raise RuntimeError("Edited land cells have nonzero depth")
    print(f'Edited mask classifies {land.sum():,} land cells; {ocean.sum():,} ocean cells')
    print(f'Validation: land zero = {np.count_nonzero(depth[land] == 0):,}; ocean zero = {np.count_nonzero(depth[ocean] == 0):,}')
    output = xr.Dataset({outvar: (dims, depth.astype('float32'))}, coords=coords)
    output[outvar].attrs.update(long_name='GEBCO ocean depth with SEA polygon coastline (positive down)', units='m')
    output['nav_lon'] = (dims, lons, {**lon_attrs, 'units': 'degrees_east'})
    output['nav_lat'] = (dims, lats, {**lat_attrs, 'units': 'degrees_north'})
    output.attrs.update(coordinate_source='glamt/gphit at time=0,z=0 where present', land_polygon_source=args.land_shp, final_mask_source=args.temp_mask, source=f'GEBCO: {args.gebco}', method='SEA polygon initial mask, GUI editing, GEBCO interpolation, linear fill of ocean zeros',
                        interpolation=args.interpolation, smoothing_sigma_grid_cells=args.sigma)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import netCDF4  # noqa: F401
        engine = 'netcdf4'
    except ImportError:
        try:
            import h5netcdf  # noqa: F401
            engine = 'h5netcdf'
        except ImportError:
            engine = 'scipy'
    encoding = {outvar: {'zlib': True, 'complevel': 3, 'dtype': 'float32'}} if engine != 'scipy' else {}
    output.to_netcdf(path, engine=engine, encoding=encoding)
    print(f'Wrote {path}: shape={depth.shape}, wet cells={np.count_nonzero(depth)}, '
          f'depth range={depth[depth>0].min() if np.any(depth>0) else 0:.2f}–{depth.max():.2f} m')


def main():
    """Read all run settings from namelist_bathy (INI-style configuration)."""
    config_path = Path(__file__).resolve().parent / 'namelist_bathy'
    if not config_path.is_file():
        raise FileNotFoundError(f'Missing configuration file: {config_path}')
    cfg = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=('#',))
    cfg.read(config_path)
    if 'bathy' not in cfg:
        raise ValueError('namelist_bathy must contain a [bathy] section')
    c = cfg['bathy']
    def required(key):
        val = c.get(key, '').strip()
        if not val:
            raise ValueError(f'Missing required [bathy] setting: {key}')
        return val
    a = argparse.Namespace(
        gebco=required('gebco'), grid=required('grid'),
        land_shp=required('land_shp'),
        temp_mask=c.get('temp_mask','temporary_mask.nc'),
        skip_gui=c.getboolean('skip_gui',False),
        show_coastline_gui=c.getboolean('show_coastline_gui',True),
        reuse_existing_mask=c.getboolean('reuse_existing_mask', True),
        polygon_chunk=c.getint('polygon_chunk', 100000),
        fill_tile=c.getint('fill_tile', 256), fill_halo=c.getint('fill_halo', 64),
        output=c.get('output', 'bathy_meter.nc'),
        elevation_var=c.get('elevation_var', 'elevation'),
        interpolation=c.get('interpolation', 'bilinear').lower(),
        nn_tile=c.getint('nn_tile', 64), nn_halo=c.getint('nn_halo', 3),
        min_depth=c.getfloat('min_depth', 10.),
        max_depth=c.getfloat('max_depth', 6000.),
        sigma=c.getfloat('sigma', 0.), margin=c.getfloat('margin', 1.),
    )
    if a.interpolation not in ('bilinear', 'natural', 'nearest'):
        raise ValueError('interpolation must be bilinear, natural, or nearest')
    if a.min_depth <= 0 or a.max_depth < a.min_depth or a.sigma < 0 or a.margin < 0 or a.nn_tile < 1 or a.nn_halo < 2:
        raise ValueError('Require 0 < min_depth <= max_depth, sigma >= 0, margin >= 0, nn_tile >= 1, nn_halo >= 2')
    # Paths are relative to the namelist location, not the caller's working directory.
    for name in ('gebco', 'grid', 'output', 'land_shp', 'temp_mask'):
        value = Path(getattr(a, name)).expanduser()
        if not value.is_absolute():
            value = config_path.parent / value
        setattr(a, name, str(value))
    if a.fill_tile < 8 or a.fill_halo < 1 or a.polygon_chunk < 1:
        raise ValueError('Invalid polygon_chunk, fill_tile or fill_halo')
    print(f'Configuration: {config_path}')
    print(f'Interpolation: {a.interpolation}')
    run(a)


if __name__ == '__main__':
    main()
