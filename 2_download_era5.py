#!/usr/bin/env python3
# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
# Beginner guide: Run this processing step after its required input files are ready. Read the configuration in config.py first.

from pathlib import Path
from datetime import date, timedelta, datetime, timezone
import calendar
import logging
import time
import sys
import numpy as np
import pandas as pd
import xarray as xr
import config

OUT = Path(config.ERA5_FORCING_DIR)
LOG_DIR = Path(config.LOG_DIR)
OUT.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FORMAT = '%(asctime)s %(levelname)-7s [%(name)s] %(message)s'
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT,
                    handlers=[logging.StreamHandler(sys.stdout),
                              logging.FileHandler(LOG_DIR / '2_download_era5.log', mode='a', encoding='utf-8')],
                    force=True)
# Include CDS API transfer and request messages in both console and log.
logging.getLogger('cdsapi').setLevel(logging.INFO)
logging.getLogger('urllib3').setLevel(logging.WARNING)
LOG = logging.getLogger('download_era5')
START = date.fromisoformat(config.ERA5_START_DOWNLOAD)
END = date.fromisoformat(config.ERA5_END_DOWNLOAD)
VARS = tuple(config.ERA5_DOWNLOAD_VARIABLES)
BOUNDS = config.ERA5_BOUNDS
ACCUM = {'ssrd': ('W m-2', 1.0 / 3600.0, 'J m-2'),
         'strd': ('W m-2', 1.0 / 3600.0, 'J m-2'),
         'tp': ('kg m-2 s-1', 1000.0 / 3600.0, 'm')}
UNITS = {'u10': 'm s-1', 'v10': 'm s-1', 't2m': 'K', 'd2m': 'K', 'msl': 'Pa'}


def raw_name(var, day):
    return 'raw_' + config.ERA5_FILENAME.format(variable=var, date=day.strftime('%Y%m%d'),
                                           year=day.year, month=f'{day.month:02d}',
                                           yyyymm=day.strftime('%Y%m'))


def processed_name(var, day):
    return f'{config.ERA5_FORCING_STEM.format(variable=var)}_{day.strftime("y%Ym%md%d")}.nc'


def good(path):
    return path.is_file() and path.stat().st_size > 0


def days_in_month(year, month):
    return [date(year, month, d) for d in range(1, calendar.monthrange(year, month)[1] + 1)
            if START <= date(year, month, d) <= END]


def download_month(var, year, month, target):
    import cdsapi
    request = {
        'product_type': ['reanalysis'],
        'variable': [config.ERA5_VARIABLES[var]],
        'year': [str(year)], 'month': [f'{month:02d}'],
        'day': [f'{d:02d}' for d in range(1, calendar.monthrange(year, month)[1] + 1)],
        'time': [f'{h:02d}:00' for h in range(24)],
        'data_format': 'netcdf', 'download_format': 'unarchived',
        'area': [BOUNDS[3], BOUNDS[0], BOUNDS[2], BOUNDS[1]],
    }
    pending = target.with_name(target.name + '.pending.nc')
    try:
        if pending.exists():
            pending.unlink()
        LOG.info('DOWNLOAD START variable=%s month=%04d-%02d dataset=%s target=%s',
                 var, year, month, 'reanalysis-era5-single-levels', target)
        LOG.info('DOWNLOAD REQUEST variable=%s area=N:%s W:%s S:%s E:%s days=%d hours=24',
                 var, BOUNDS[3], BOUNDS[0], BOUNDS[2], BOUNDS[1], len(request['day']))
        download_started = time.monotonic()
        cdsapi.Client(progress=True, quiet=False).retrieve('reanalysis-era5-single-levels', request, str(pending))
        LOG.info('DOWNLOAD RECEIVED variable=%s month=%04d-%02d bytes=%d elapsed=%.1fs',
                 var, year, month, pending.stat().st_size if pending.exists() else 0,
                 time.monotonic()-download_started)
        if not good(pending):
            raise IOError(f'CDS returned an empty file: {pending}')
        pending.replace(target)
        LOG.info('DOWNLOAD SAVED %s bytes=%d', target, target.stat().st_size)
    finally:
        if pending.exists():
            pending.unlink()


def split_raw_month(monthfile, var, days):
    LOG.info('SPLIT START source=%s variable=%s requested_days=%d', monthfile.name, var, len(days))
    with xr.open_dataset(monthfile) as ds:
        td = 'valid_time' if 'valid_time' in ds.coords else 'time'
        if td not in ds.coords or var not in ds.data_vars:
            raise ValueError(f'{monthfile}: missing {td} or {var}')
        timestamps = pd.DatetimeIndex(ds[td].values)
        if timestamps.has_duplicates:
            raise ValueError(f'{monthfile}: duplicate timestamps')
        LOG.info('SPLIT INPUT variable=%s records=%d first=%s last=%s shape=%s',
                 var, len(timestamps), timestamps[0], timestamps[-1], ds[var].shape)
        for day_index, day in enumerate(days, 1):
            target = OUT / raw_name(var, day)
            if good(target):
                LOG.info('SPLIT SKIP [%d/%d] raw already exists %s', day_index, len(days), target.name)
                continue
            expected = pd.date_range(day.isoformat(), periods=24, freq='h')
            idx = timestamps.get_indexer(expected)
            if (idx < 0).any():
                raise ValueError(f'{monthfile}: missing hourly timestamps for {day}')
            LOG.info('SPLIT WRITE [%d/%d] date=%s raw=%s', day_index, len(days), day, target.name)
            write_started = time.monotonic()
            subset = ds[[var]].isel({td: idx})
            subset.attrs = dict(ds.attrs)
            subset.attrs.update(Author=config.AUTHOR, source_file=monthfile.name,
                                note='Native ERA5 hourly values; not yet converted for NEMO')
            pending = target.with_name(target.name + '.pending.nc')
            try:
                if pending.exists():
                    pending.unlink()
                subset.to_netcdf(pending, format='NETCDF4',
                                 encoding={var: {'zlib': True, 'complevel': 2}})
                pending.replace(target)
                LOG.info('SPLIT DONE [%d/%d] %s records=24 bytes=%d elapsed=%.1fs',
                         day_index, len(days), target.name, target.stat().st_size, time.monotonic()-write_started)
            finally:
                if pending.exists():
                    pending.unlink()

    LOG.info('SPLIT FINISHED source=%s variable=%s', monthfile.name, var)

def convert_day(var, day):
    source = OUT / raw_name(var, day)
    target = OUT / processed_name(var, day)
    if good(target):
        LOG.info('CONVERT SKIP processed exists %s', target.name)
        return False
    if not good(source):
        raise FileNotFoundError(source)
    LOG.info('CONVERT START variable=%s date=%s raw=%s output=%s', var, day, source.name, target.name)
    convert_started = time.monotonic()
    with xr.open_dataset(source, decode_times=True) as ds:
        if var not in ds.data_vars:
            raise KeyError(f'{source}: missing {var}')
        td = next((dim for dim in ('valid_time', 'time') if dim in ds[var].dims), None)
        if td is None:
            raise ValueError(f'{source}: no time dimension for {var}')
        timestamps = pd.DatetimeIndex(ds[td].values)
        expected = pd.date_range(day.isoformat(), periods=24, freq='h')
        if not timestamps.equals(expected):
            raise ValueError(f'{source}: expected 24 hourly records for {day}; got {timestamps}')
        attrs = dict(ds[var].attrs)
        LOG.info('CONVERT INPUT variable=%s shape=%s units=%s records=%d',
                 var, ds[var].shape, attrs.get('units', 'unknown'), len(timestamps))
        da = ds[var].transpose(td, ...).astype('float32')
        if var in ACCUM:
            units, factor, native_units = ACCUM[var]
            old_units = attrs.get('units', native_units)
            da = da * np.float32(factor)
            LOG.info('CONVERT UNITS variable=%s %s -> %s factor=%g', var, old_units, units, factor)
            attrs.update(units=units, original_units=old_units,
                         conversion='ERA5 hourly accumulation converted to mean flux over 3600 s')
        else:
            attrs.setdefault('units', UNITS.get(var, ''))
            LOG.info('CONVERT UNITS variable=%s retained=%s', var, attrs.get('units'))
        da.attrs = attrs
        da = da.rename({td: 'time_counter'})
        da = da.assign_coords(time_counter=('time_counter', np.arange(24, dtype='float64') * 3600.0))
        da['time_counter'].attrs = {
            'standard_name': 'time', 'long_name': 'time', 'axis': 'T',
            'units': f'seconds since {day.isoformat()} 00:00:00', 'calendar': 'gregorian'}
        result = da.to_dataset(name=var)
        result.attrs = dict(ds.attrs)
        result.attrs.update(title='INDO36 NEMO ERA5 hourly forcing',
                            source_file=source.name, source_dataset='ERA5 hourly reanalysis',
                            Author=config.AUTHOR, history=f'Converted by 4_download_era5_merged.py on {datetime.now(timezone.utc).isoformat()}',
                            time_coverage_start=f'{day.isoformat()} 00:00:00 UTC',
                            time_coverage_end=f'{day.isoformat()} 23:00:00 UTC')
        if var == 'tp':
            snow = xr.zeros_like(result[var]).rename('snow')
            snow.attrs = {'units': 'kg m-2 s-1', 'long_name': 'snowfall rate',
                          'comment': 'Assumed zero snowfall for tropical INDO36'}
            result['snow'] = snow
            LOG.info('CONVERT SNOW variable=tp zero snowfall field added')
        pending = target.with_name(target.name + '.pending.nc')
        try:
            if pending.exists():
                pending.unlink()
            result.to_netcdf(pending, format='NETCDF4',
                             encoding={name: {'zlib': True, 'complevel': 2, 'dtype': 'float32'}
                                       for name in result.data_vars})
            pending.replace(target)
        finally:
            if pending.exists():
                pending.unlink()
        LOG.info('CONVERT DONE %s variable=%s records=24 units=%s bytes=%d elapsed=%.1fs',
                 target.name, var, result[var].attrs.get('units'), target.stat().st_size,
                 time.monotonic()-convert_started)
    return True


# Execute directly, without a main guard.
started = time.monotonic()
converted = 0
skipped = 0
try:
    if END < START:
        raise ValueError('download end date precedes download start date')
    if len(BOUNDS) != 4 or not (BOUNDS[0] < BOUNDS[1] and BOUNDS[2] < BOUNDS[3]):
        raise ValueError('ERA5_BOUNDS must be (west,east,south,north)')
    if not VARS or len(VARS) != len(set(VARS)):
        raise ValueError('ERA5_DOWNLOAD_VARIABLES must be nonempty and unique')
    for var in VARS:
        if var not in config.ERA5_VARIABLES:
            raise KeyError(f'ERA5_VARIABLES missing {var}')
    LOG.info('START ERA5 DOWNLOAD + NEMO CONVERSION dates=%s..%s output=%s author=%s', START, END, OUT, config.AUTHOR)
    LOG.info('CONFIG variables=%s bounds=%s retain_monthly=%s log=%s',
             ','.join(VARS), BOUNDS, getattr(config, 'ERA5_KEEP_MONTHLY_STAGING', False),
             LOG_DIR / '2_download_era5.log')
    year, month = START.year, START.month
    while (year, month) <= (END.year, END.month):
        days = days_in_month(year, month)
        LOG.info('MONTH START %04d-%02d days=%d variables=%d', year, month, len(days), len(VARS))
        for var_index, var in enumerate(VARS, 1):
            LOG.info('VARIABLE START [%d/%d] %s %04d-%02d', var_index, len(VARS), var, year, month)
            needed = [day for day in days if not good(OUT / processed_name(var, day))]
            if not needed:
                skipped += len(days)
                LOG.info('SKIP month %s %04d-%02d all processed exist', var, year, month)
                continue
            missing_raw = [day for day in needed if not good(OUT / raw_name(var, day))]
            LOG.info('VARIABLE STATUS %s processed_present=%d processed_missing=%d raw_missing=%d',
                     var, len(days)-len(needed), len(needed), len(missing_raw))
            if missing_raw:
                monthfile = OUT / f'raw_ERA5_1H_{var}_{year:04d}{month:02d}.nc'
                if not good(monthfile):
                    download_month(var, year, month, monthfile)
                else:
                    LOG.info('DOWNLOAD SKIP existing monthly staging %s', monthfile.name)
                split_raw_month(monthfile, var, missing_raw)
                # Remove monthly staging after successful split; daily raw files remain.
                if not getattr(config, 'ERA5_KEEP_MONTHLY_STAGING', False):
                    monthfile.unlink()
                    LOG.info('CLEANUP removed monthly staging %s', monthfile.name)
            for day_index, day in enumerate(days, 1):
                LOG.info('DAY CHECK [%d/%d] variable=%s date=%s', day_index, len(days), var, day)
                if good(OUT / processed_name(var, day)):
                    skipped += 1
                    LOG.info('DAY SKIP processed already exists %s', processed_name(var, day))
                elif convert_day(var, day):
                    converted += 1
            LOG.info('VARIABLE FINISHED %s %04d-%02d total_converted=%d total_skipped=%d',
                     var, year, month, converted, skipped)
        LOG.info('MONTH FINISHED %04d-%02d converted=%d skipped=%d elapsed=%.1fs',
                 year, month, converted, skipped, time.monotonic()-started)
        month += 1
        if month > 12:
            year += 1
            month = 1
    LOG.info('FINISHED converted=%d skipped=%d elapsed=%.1fs directory=%s',
             converted, skipped, time.monotonic() - started, OUT)
except Exception:
    LOG.exception('ERA5 download/conversion failed')
    raise
