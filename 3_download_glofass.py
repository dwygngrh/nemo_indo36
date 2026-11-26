#!/usr/bin/env python3
# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
# Beginner guide: Run this processing step after its required input files are ready. Read the configuration in config.py first.

import calendar
import logging
import sys
import time
from datetime import date
from pathlib import Path

import config

OUT = Path(config.GLOFAS_DOWNLOAD_DIR)
OUT.mkdir(parents=True, exist_ok=True)
Path(config.LOG_DIR).mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO,
    format='%(asctime)s %(levelname)-7s %(message)s',
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler(Path(config.LOG_DIR) / '3_download_glofass.log', mode='a', encoding='utf-8')],
    force=True)
LOG = logging.getLogger('download_glofass')

START = date.fromisoformat(config.GLOFAS_START_DOWNLOAD)
END = date.fromisoformat(config.GLOFAS_END_DOWNLOAD)
if END < START:
    raise ValueError('download end date precedes download start date')

# EWDS uses a separate API endpoint from the CDS ERA5 service.
import cdsapi
client = None
started = time.monotonic()
count_downloaded = count_skipped = 0
LOG.info('START GloFAS dataset=%s period=%s..%s directory=%s', config.GLOFAS_DATASET, START, END, OUT)
try:
    year, month = START.year, START.month
    while (year, month) <= (END.year, END.month):
        filename = config.GLOFAS_FILENAME.format(year=year, month=f'{month:02d}')
        target = OUT / filename
        ndays = calendar.monthrange(year, month)[1]
        # Request full calendar months: the runoff processor uses exact daily indices.
        if target.is_file() and target.stat().st_size > 0 and not config.GLOFAS_OVERWRITE:
            LOG.info('SKIP MONTH %04d-%02d existing=%s bytes=%d', year, month, target, target.stat().st_size)
            count_skipped += 1
        else:
            if client is None:
                LOG.info('CONNECT EWDS endpoint=%s', config.GLOFAS_API_URL)
                client = cdsapi.Client(url=config.GLOFAS_API_URL)
            request = {
                'system_version': ['version_5_0'],
                'hydrological_model': ['lisflood'],
                'product_type': ['consolidated'],
                'timespan': ['time_mean'],
                'variable': ['average_river_discharge_in_the_last_24_hours'],
                'year': [str(year)], 'month': [f'{month:02d}'],
                'day': [f'{day:02d}' for day in range(1, ndays + 1)],
                'data_format': 'netcdf', 'download_format': 'unarchived',
            }
            pending = target.with_name(target.name + '.pending.nc')
            t0 = time.monotonic()
            try:
                if pending.exists():
                    pending.unlink()
                LOG.info('DOWNLOAD START month=%04d-%02d days=%d target=%s', year, month, ndays, target)
                LOG.info('DOWNLOAD REQUEST %s', request)
                client.retrieve(config.GLOFAS_DATASET, request).download(str(pending))
                if not pending.is_file() or pending.stat().st_size == 0:
                    raise IOError(f'Empty GloFAS download: {pending}')
                from netCDF4 import Dataset, num2date
                with Dataset(pending) as ds:
                    if 'avg_dis' not in ds.variables or 'valid_time' not in ds.variables:
                        raise ValueError(f'{pending}: missing avg_dis or valid_time')
                    t = ds.variables['valid_time']
                    values = num2date(t[:], t.units, calendar=getattr(t, 'calendar', 'standard'))
                    if len(values) != ndays:
                        raise ValueError(f'{pending}: expected {ndays} daily records, got {len(values)}')
                    LOG.info('DOWNLOAD VALIDATE month=%04d-%02d records=%d first=%s last=%s units=%s',
                             year, month, len(values), values[0], values[-1], ds.variables['avg_dis'].units)
                pending.replace(target)
                count_downloaded += 1
                LOG.info('DOWNLOAD DONE file=%s bytes=%d elapsed=%.1fs', target, target.stat().st_size, time.monotonic()-t0)
            except Exception:
                LOG.exception('DOWNLOAD FAILED month=%04d-%02d', year, month)
                raise
            finally:
                if pending.exists() and not config.GLOFAS_KEEP_INCOMPLETE:
                    pending.unlink()
        month += 1
        if month == 13:
            month, year = 1, year + 1
    LOG.info('FINISHED downloaded=%d skipped=%d elapsed=%.1fs', count_downloaded, count_skipped, time.monotonic()-started)
except Exception:
    LOG.exception('GloFAS processing stopped')
    raise
