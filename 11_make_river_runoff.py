#!/usr/bin/env python3
# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
# Beginner guide: Run this processing step after its required input files are ready. Read the configuration in config.py first.

from pathlib import Path
from datetime import date, timedelta, datetime, timezone
import logging
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter
from netCDF4 import Dataset, date2num, num2date
import config

# --------------------- Settings ---------------------
SOURCE_DIR = Path(config.GLOFAS_DOWNLOAD_DIR)
OUTPUT_DIR = Path(config.RIVER_OUTPUT_DIR)
OUTPUT_STEM = str(getattr(config, 'RIVER_OUTPUT_STEM', 'river_runoff'))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GRID_FILE = Path(getattr(config, 'DOMAIN_CFG', config.DATA_DIR / 'domain_cfg.nc'))
MASK_FILE = Path(getattr(config, 'MESH_MASK', config.DATA_DIR / 'mesh_mask.nc'))
LOG_FILE = Path(config.LOG_DIR) / '9_make_river_runoff.log'
START = date.fromisoformat(config.RIVER_START_DATE)
END = date.fromisoformat(config.RIVER_END_DATE)
RIVER_TEMPERATURE = float(config.RIVER_TEMPERATURE)  # degree Celsius
RIVER_SALINITY = float(config.RIVER_SALINITY)     # g kg-1
FRESHWATER_DENSITY = 1000.0  # kg m-3
MIN_DISCHARGE = float(getattr(config, 'GLOFAS_MIN_DISCHARGE', 1.0))  # m3/s
MAX_COAST_DISTANCE_KM = float(getattr(config, 'GLOFAS_COAST_DISTANCE_KM', 25.0))
OUTLET_SEPARATION_KM = float(getattr(config, 'GLOFAS_OUTLET_SEPARATION_KM', 10.0))
SPREAD_THRESHOLD = float(getattr(config, 'RIVER_SPREAD_THRESHOLD', 1500.0))  # m3/s
SPREAD_MAX_RADIUS = int(getattr(config, 'RIVER_SPREAD_MAX_RADIUS', 50))  # NEMO grid cells
OVERWRITE = bool(getattr(config, 'RIVER_OVERWRITE', False))
# GloFAS is a gridded river-network discharge field, not a river-mouth inventory.
# Identify near-coast local peaks, then suppress nearby lower peaks to reduce
# upstream/downstream duplication. Verify outlet locations independently.


Path(config.LOG_DIR).mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO,
    format='%(asctime)s %(levelname)-7s %(message)s',
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_FILE, mode='a')], force=True)
LOG = logging.getLogger('indo36_river')

def field(ds, names):
    for name in names:
        if name in ds.variables:
            return ds.variables[name]
    raise KeyError(f'None of {names} found in {ds.filepath()}')

def xy2(var):
    a = np.asarray(var[:])
    while a.ndim > 2:
        a = a[0]
    return np.asarray(a, dtype='float64')

def unit_xyz(lon, lat):
    lon = np.deg2rad(np.asarray(lon, dtype='float64'))
    lat = np.deg2rad(np.asarray(lat, dtype='float64'))
    return np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)))

def open_grid():
    with Dataset(GRID_FILE) as g:
        lon = xy2(field(g, ('glamt', 'nav_lon', 'longitude', 'lon')))
        lat = xy2(field(g, ('gphit', 'nav_lat', 'latitude', 'lat')))
        if 'e1t' in g.variables and 'e2t' in g.variables:
            area = xy2(g.variables['e1t']) * xy2(g.variables['e2t'])
        else:
            raise KeyError('domain_cfg.nc must contain e1t and e2t for discharge conservation')
        if 'top_level' in g.variables:
            wet = xy2(g.variables['top_level']) > 0
        elif 'bathy_metry' in g.variables:
            wet = xy2(g.variables['bathy_metry']) > 0
        else:
            wet = None
    if MASK_FILE.is_file():
        with Dataset(MASK_FILE) as m:
            if 'tmask' in m.variables:
                wet = xy2(m.variables['tmask']) > 0
    if wet is None:
        raise ValueError('Cannot determine wet T cells: provide mesh_mask.nc or top_level in domain_cfg.nc')
    if not (lon.shape == lat.shape == area.shape == wet.shape):
        raise ValueError('Grid coordinates, cell area and mask shapes do not agree')
    wet &= np.isfinite(lon) & np.isfinite(lat) & np.isfinite(area) & (area > 0)
    # NOC: 4-neighbour coast identification, excluding the two outer grid rims.
    pad = np.pad(wet, 1, mode='constant', constant_values=False)
    interior = np.ones(wet.shape, dtype=bool)
    ny, nx = wet.shape
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        interior &= pad[1+dy:1+dy+ny, 1+dx:1+dx+nx]
    coast = wet & ~interior
    coast[:2, :] = False
    coast[-2:, :] = False
    coast[:, :2] = False
    coast[:, -2:] = False
    iy, ix = np.where(coast)
    LOG.info('GRID %s shape=%s wet=%d coast=%d', GRID_FILE, lon.shape, wet.sum(), len(iy))
    if not len(iy):
        raise ValueError('No coastal ocean cells detected')
    return lon, lat, area, wet, iy, ix

LOG.info('START GloFAS -> INDO36 %s..%s source=%s output_dir=%s', START, END, SOURCE_DIR, OUTPUT_DIR)
started = time.monotonic()
if END < START:
    raise ValueError('END_DATE before START_DATE')
# Monthly files use NEMO fldread monthly convention: <stem>_yYYYYmMM.nc.
# One file contains daily noon records for that calendar month.
if True:
    lon_t, lat_t, area_t, wet_t, coast_y, coast_x = open_grid()
    ny, nx = lon_t.shape
    tree = cKDTree(unit_xyz(lon_t[coast_y, coast_x], lat_t[coast_y, coast_x]))
    max_chord = 2.0 * np.sin(MAX_COAST_DISTANCE_KM / 6371.0 / 2.0)
    # NOC spreads large river flux over neighbouring wet ocean cells.
    # We preserve integrated discharge exactly by distributing Q in m3/s first.
    def spread_large_rivers(coast_q):
        q = np.zeros((ny, nx), dtype='float64')
        np.add.at(q, (coast_y, coast_x), coast_q)
        initial = q.sum()
        high = np.argwhere(q > SPREAD_THRESHOLD)
        for iy, ix in high:
            amount = float(q[iy, ix])
            if amount <= SPREAD_THRESHOLD:
                continue
            q[iy, ix] = 0.0
            selected = None
            for radius in range(2, SPREAD_MAX_RADIUS + 1):
                y0r, y1r = max(2, iy-radius), min(ny-2, iy+radius+1)
                x0r, x1r = max(2, ix-radius), min(nx-2, ix+radius+1)
                ys, xs = np.where(wet_t[y0r:y1r, x0r:x1r])
                if len(ys) >= int(np.ceil(amount / SPREAD_THRESHOLD)):
                    selected = (ys+y0r, xs+x0r)
                    break
            if selected is None:
                raise ValueError(f'Cannot spread {amount:.2f} m3/s at {(iy, ix)} '
                                 f'below threshold within radius={SPREAD_MAX_RADIUS}')
            # Add, do not overwrite, other rivers already mapped in the region.
            np.add.at(q, selected, amount / len(selected[0]))
        # Recheck overlaps and redistribute if needed, with an explicit failure
        # instead of silently violating the chosen cap.
        for _ in range(5):
            excess = np.argwhere(q > SPREAD_THRESHOLD * (1+1e-10))
            if not len(excess):
                break
            for iy, ix in excess:
                amount = q[iy, ix] - SPREAD_THRESHOLD
                q[iy, ix] = SPREAD_THRESHOLD
                for radius in range(2, SPREAD_MAX_RADIUS + 1):
                    y0r, y1r = max(2, iy-radius), min(ny-2, iy+radius+1)
                    x0r, x1r = max(2, ix-radius), min(nx-2, ix+radius+1)
                    sub = q[y0r:y1r, x0r:x1r]
                    capacity = np.where(wet_t[y0r:y1r, x0r:x1r],
                                        np.maximum(0, SPREAD_THRESHOLD-sub), 0)
                    if capacity.sum() >= amount * (1-1e-12):
                        sub += amount * capacity / capacity.sum()
                        break
                else:
                    raise ValueError('No capacity for river redistribution')
        if np.any(q > SPREAD_THRESHOLD * (1+1e-8)):
            raise ValueError('Runoff spread exceeded discharge threshold')
        if not np.isclose(q.sum(), initial, rtol=1e-11, atol=1e-6):
            raise ValueError('River discharge not conserved during spreading')
        return q

    # Read source coordinates once, construct a geographic bounding-box index.
    first_file = SOURCE_DIR / config.GLOFAS_FILENAME.format(month=f'{START.month:02d}', year=START.year)
    if not first_file.is_file():
        raise FileNotFoundError(first_file)
    with Dataset(first_file) as src:
        glat = np.asarray(field(src, ('latitude', 'lat'))[:], dtype='float64')
        glon = np.asarray(field(src, ('longitude', 'lon'))[:], dtype='float64')
    # GloFAS longitudes can start near 180 and wrap; use modular longitude comparison.
    minlat, maxlat = float(np.nanmin(lat_t[wet_t])), float(np.nanmax(lat_t[wet_t]))
    valid_y = np.flatnonzero((glat >= minlat - 0.2) & (glat <= maxlat + 0.2))
    if not len(valid_y):
        raise ValueError('GloFAS latitude does not cover INDO36')
    glon_mod = np.mod(glon, 360.0)
    lon_wet = np.mod(lon_t[wet_t], 360.0)
    lonmin, lonmax = float(lon_wet.min()), float(lon_wet.max())
    if lonmax - lonmin > 180:
        raise ValueError('Domain crosses 0 longitude: adjust longitude selection')
    valid_x = np.flatnonzero((glon_mod >= lonmin - 0.2) & (glon_mod <= lonmax + 0.2))
    if not len(valid_x):
        raise ValueError('GloFAS longitude does not cover INDO36')
    # GloFAS latitude/longitude are regular; use a bounded rectangular slice,
    # then retain only longitudes inside the domain (handles wrapped source axes).
    y0, y1 = int(valid_y.min()), int(valid_y.max()) + 1
    x0, x1 = int(valid_x.min()), int(valid_x.max()) + 1
    LOG.info('SOURCE SUBSET latitude[%d:%d] longitude[%d:%d] shape=%dx%d',
             y0, y1, x0, x1, y1-y0, x1-x0)
    slat = glat[y0:y1]
    slon = glon_mod[x0:x1]
    s_lon, s_lat = np.meshgrid(slon, slat)
    # Precompute the closest coastal NEMO cell for every source location.
    distances, nearest = tree.query(unit_xyz(s_lon.ravel(), s_lat.ravel()), workers=int(config.RIVER_QUERY_WORKERS))
    within = distances <= max_chord
    nearest = nearest.reshape(s_lon.shape)
    within = within.reshape(s_lon.shape)
    LOG.info('MAPPING source pixels near INDO36 coast=%d max_distance_km=%.1f',
             within.sum(), MAX_COAST_DISTANCE_KM)
    if not within.any():
        raise ValueError('No GloFAS pixels within coastal distance threshold')
    month_cursor = date(START.year, START.month, 1)
    while month_cursor <= END:
        next_month = (month_cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
        month_start = max(START, month_cursor)
        month_end = min(END, next_month - timedelta(days=1))
        OUTPUT = OUTPUT_DIR / f'{OUTPUT_STEM}_y{month_cursor.year:04d}m{month_cursor.month:02d}.nc'
        if OUTPUT.is_file() and OUTPUT.stat().st_size > 0 and not OVERWRITE:
            LOG.info('SKIP MONTH %s existing=%s', month_cursor.strftime('%Y-%m'), OUTPUT)
            month_cursor = next_month
            continue
        LOG.info('MONTH START %s days=%s..%s target=%s', month_cursor.strftime('%Y-%m'), month_start, month_end, OUTPUT)
        tmp = OUTPUT.with_name(OUTPUT.name + '.pending.nc')
        if tmp.exists():
            tmp.unlink()
        try:
            with Dataset(tmp, 'w', format='NETCDF4') as out:
                out.createDimension('time_counter', None)
                out.createDimension('y', ny)
                out.createDimension('x', nx)
                tvar = out.createVariable('time_counter', 'f8', ('time_counter',))
                tvar.standard_name = 'time'
                tvar.long_name = 'time'
                tvar.units = 'days since 1950-01-01 00:00:00'
                tvar.calendar = 'gregorian'
                tvar.axis = 'T'
                for name, values, units in [('nav_lon', lon_t, 'degrees_east'), ('nav_lat', lat_t, 'degrees_north')]:
                    v = out.createVariable(name, 'f4', ('y','x'), zlib=True, complevel=1)
                    v[:] = values.astype('float32')
                    v.units = units
                runoff = out.createVariable('rorunoff', 'f4', ('time_counter','y','x'),
                                           zlib=True, complevel=2, fill_value=np.float32(1.e20), chunksizes=(1,min(ny,256),min(nx,256)))
                temp = out.createVariable('rotemper', 'f4', ('time_counter','y','x'),
                                         zlib=True, complevel=2, fill_value=np.float32(1.e20), chunksizes=(1,min(ny,256),min(nx,256)))
                salt = out.createVariable('rosaline', 'f4', ('time_counter','y','x'),
                                         zlib=True, complevel=2, fill_value=np.float32(1.e20), chunksizes=(1,min(ny,256),min(nx,256)))
                runoff.units = 'kg m-2 s-1'
                runoff.long_name = 'river runoff freshwater mass flux onto INDO36 wet coastal T cells'
                temp.units = 'degree_Celsius'
                temp.long_name = 'river water temperature'
                salt.units = 'g kg-1'
                salt.long_name = 'river water salinity'
                out.title = 'INDO36 monthly file of daily GloFAS coastal river runoff forcing'
                out.Conventions = 'CF-1.8'
                out.Author = getattr(config, 'AUTHOR', 'INDO36')
                out.source = 'GloFAS v5 daily average river discharge (avg_dis)'
                out.history = f'{datetime.now(timezone.utc).isoformat()} generated by 9_make_river_runoff.py'
                out.month = month_cursor.strftime('%Y-%m')
                out.mapping_note = ('NOC-SEAsia inspired: four-neighbour coast mask, nearest coast mapping, '
                    'summation of selected outlet contributions, conservative spreading of high flows. '
                    'GloFAS outlet selection uses near-coast local maxima and spatial nonmaximum '
                    'suppression; without river routing directions outlet uniqueness is not guaranteed.')
                out.outlet_separation_km = OUTLET_SEPARATION_KM
                out.coastal_search_km = MAX_COAST_DISTANCE_KM
                out.spread_threshold_m3_s = SPREAD_THRESHOLD
                out.river_temperature_C = RIVER_TEMPERATURE
                out.river_salinity_g_kg = RIVER_SALINITY
                day = month_start
                n = 0
                current_path = None
                source = None
                try:
                    while day <= month_end:
                        path = SOURCE_DIR / config.GLOFAS_FILENAME.format(month=f'{day.month:02d}', year=day.year)
                        if path != current_path:
                            if source is not None:
                                source.close()
                            if not path.is_file():
                                raise FileNotFoundError(path)
                            LOG.info('OPEN MONTH %s', path)
                            source = Dataset(path)
                            current_path = path
                            time_in = field(source, ('valid_time', 'time'))
                            times = num2date(time_in[:], units=time_in.units,
                                             calendar=getattr(time_in, 'calendar', 'standard'))
                            days = [date(int(t.year), int(t.month), int(t.day)) for t in times]
                            LOG.info('SOURCE TIME %s units=%s calendar=%s records=%d first=%s last=%s',
                                     path.name, time_in.units, getattr(time_in, 'calendar', 'standard'),
                                     len(days), str(times[0]) if len(times) else 'EMPTY',
                                     str(times[-1]) if len(times) else 'EMPTY')
                            from calendar import monthrange
                            expected_days = [date(day.year, day.month, d)
                                             for d in range(1, monthrange(day.year, day.month)[1] + 1)]
                            if days == [d + timedelta(days=1) for d in expected_days]:
                                LOG.warning('END-OF-DAY TIMESTAMPS: mapping records %s..%s to days %s..%s',
                                            days[0], days[-1], expected_days[0], expected_days[-1])
                                days = expected_days
                            elif days != expected_days:
                                LOG.warning('UNEXPECTED DATES: expected %s..%s, got %s..%s; no date shift',
                                            expected_days[0], expected_days[-1],
                                            days[0] if days else 'EMPTY', days[-1] if days else 'EMPTY')
                            if len(set(days)) != len(days):
                                raise ValueError(f'{path}: duplicate daily timestamps')
                            srcvar = field(source, ('avg_dis',))
                            if 'm' not in getattr(srcvar, 'units', '').lower():
                                raise ValueError(f'{path}: unexpected discharge units {getattr(srcvar,"units",None)}')
                        if day not in days:
                            raise ValueError(f'{path}: missing {day}; available dates: {days[0] if days else None}..{days[-1] if days else None}')
                        it = days.index(day)
                        LOG.info('DAY START %s input_record=%d', day, it)
                        raw = srcvar[it, y0:y1, x0:x1]
                        q = np.asarray(np.ma.filled(raw, np.nan), dtype='float64')
                        if q.shape != within.shape:
                            raise ValueError('GloFAS grid dimensions changed between monthly files')
                        # A single GloFAS river occupies many upstream raster cells.
                        # Only local peaks near the ocean are candidates for outlets.
                        q = np.where(np.isfinite(q) & (q >= MIN_DISCHARGE), q, 0.0)
                        peaks = within & (q >= MIN_DISCHARGE) & (q == maximum_filter(q, size=3, mode='constant'))
                        py, px = np.where(peaks)
                        if len(py):
                            order = np.argsort(-q[py, px], kind='stable')
                            # Spatial nonmaximum suppression of candidate outlets.
                            xyz = unit_xyz(s_lon[py, px], s_lat[py, px])
                            peak_tree = cKDTree(xyz)
                            suppressed = np.zeros(len(py), dtype=bool)
                            chosen = []
                            separation = 2*np.sin(OUTLET_SEPARATION_KM/6371.0/2)
                            for k in order:
                                if suppressed[k]:
                                    continue
                                chosen.append(k)
                                suppressed[peak_tree.query_ball_point(xyz[k], separation)] = True
                            py, px = py[chosen], px[chosen]
                        coast_q = np.zeros(len(coast_y), dtype='float64')
                        if len(py):
                            np.add.at(coast_q, nearest[py, px], q[py, px])
                        total_before = float(coast_q.sum())
                        q_ocean = spread_large_rivers(coast_q)
                        total_after = float(q_ocean.sum())
                        if not np.isclose(total_before, total_after, atol=1e-6, rtol=1e-11):
                            raise ValueError('River discharge conservation failed')
                        f = (q_ocean * FRESHWATER_DENSITY / area_t).astype('float32')
                        f[~wet_t] = 0.0
                        LOG.info('OUTLETS day=%s candidates=%d retained=%d receiving_cells=%d Q_before=%.3f Q_after=%.3f m3/s',
                                 day, int(peaks.sum()), len(py), np.count_nonzero(coast_q), total_before, total_after)
                        tvar[n] = date2num(datetime(day.year, day.month, day.day, 12), tvar.units, tvar.calendar)
                        runoff[n,:,:] = f
                        temp[n,:,:] = np.where(wet_t, RIVER_TEMPERATURE, 0).astype('float32')
                        salt[n,:,:] = np.where(wet_t, RIVER_SALINITY, 0).astype('float32')
                        out.sync()
                        LOG.info('DAY DONE %s mapped_cells=%d estimated_total_Q=%.2f m3/s max_flux=%.6g kg/m2/s elapsed=%.1fs',
                                 day, np.count_nonzero(coast_q), total_after, f.max(), time.monotonic()-started)
                        n += 1
                        day += timedelta(days=1)
                finally:
                    if source is not None:
                        source.close()
            tmp.replace(OUTPUT)
            LOG.info('FINISHED %s days=%d size_MB=%.1f elapsed=%.1fs',
                     OUTPUT, n, OUTPUT.stat().st_size/1e6, time.monotonic()-started)
        except Exception:
            LOG.exception('FAILED creating runoff file')
            if tmp.exists():
                tmp.unlink()
            raise

        month_cursor = next_month
    LOG.info("SUCCESS monthly river forcing %s..%s elapsed=%.1fs", START, END, time.monotonic()-started)
