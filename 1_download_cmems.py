#!/usr/bin/env python3
# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
# Beginner guide: Run this processing step after its required input files are ready. Read the configuration in config.py first.

import logging
import time
from pathlib import Path
import pandas as pd
import xarray as xr
import config

LOG = logging.getLogger("download_cmems")
FIELDS = (
    ("gridT", "thetao", "votemper"),
    ("gridS", "so", "vosaline"),
    ("gridU", "uo", "vozocrtx"),
    ("gridV", "vo", "vomecrty"),
    ("grid2D", "zos", "sossheig"),
)

def output_name(day, grid):
    day = pd.Timestamp(day).normalize()
    next_day = day + pd.Timedelta(days=1)
    a, b = day.strftime("%Y%m%d"), next_day.strftime("%Y%m%d")
    return config.CMEMS_FILENAME.format(date=a, next_date=b, grid=grid)

def main():
    from copernicusmarine import subset
    start = pd.Timestamp(config.CMEMS_START_DOWNLOAD).normalize()
    end = pd.Timestamp(config.CMEMS_END_DOWNLOAD).normalize()
    if end < start:
        raise ValueError("download end date precedes download start date")
    w,e,s,n = config.CMEMS_BOUNDS
    if not (w < e and s < n):
        raise ValueError("Invalid CMEMS_BOUNDS")
    folder = Path(config.CMEMS_DOWNLOAD_DIR)
    folder.mkdir(parents=True,exist_ok=True)
    days = pd.date_range(start,end,freq="D")
    total = len(days)*len(FIELDS)
    count = 0
    started = time.monotonic()
    for day in days:
        t0 = day.strftime("%Y-%m-%dT00:00:00")
        t1 = (day + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%S")
        for grid, source, target_var in FIELDS:
            count += 1
            destination = folder / output_name(day,grid)
            if destination.is_file():
                LOG.info("SKIP existing output (no download): %s", destination)
                continue
            dataset = config.CMEMS_DATASETS.get(source,config.CMEMS_DATASET)
            request = dict(
                dataset_id=dataset,variables=[source],
                minimum_longitude=w,maximum_longitude=e,
                minimum_latitude=s,maximum_latitude=n,
                start_datetime=t0,end_datetime=t1,
            )
            raw = folder / (destination.stem+".source.pending.nc")
            pending = folder / (destination.stem+".pending.nc")
            t_task=time.monotonic()
            try:
                for path in (raw,pending):
                    if path.exists():
                        path.unlink()
                LOG.info("REQUEST %s %s dataset=%s",day.date(),source,dataset)
                subset(**request,output_directory=str(folder),output_filename=raw.name)
                with xr.open_dataset(raw) as ds:
                    if source not in ds:
                        raise ValueError(f"Missing {source} in {raw}")
                    if "time" in ds.sizes and ds.sizes["time"]!=1:
                        raise ValueError(f"Expected one daily mean in {raw}")
                    out=ds[[source]].rename({source:target_var})
                    out.attrs.update(
                        source_dataset=dataset,
                        source_variable=source,
                        source_product="Copernicus Marine daily mean",
                        convention="CMEMS12 field aliases; native CMEMS coordinates",
                        averaging_interval_start=t0,
                        averaging_interval_end=t1,
                        Author=config.AUTHOR,
                    )
                    out.to_netcdf(pending,encoding={target_var:{"zlib":True,"complevel":2}})
                pending.replace(destination)
                elapsed=time.monotonic()-started
                remaining=total-count
                eta=elapsed/count*remaining if count else 0
                LOG.info("DONE %d/%d %.1f%% file=%s task_seconds=%.1f elapsed_seconds=%.1f eta_seconds=%.1f",
                         count,total,100*count/total,destination.name,
                         time.monotonic()-t_task,elapsed,eta)
            except Exception:
                LOG.exception("FAILED file=%s",destination)
                raise
            finally:
                for path in (raw,pending):
                    if path.exists():
                        path.unlink()
    LOG.info("FINISHED %d tasks elapsed_seconds=%.1f",total,time.monotonic()-started)

Path(config.LOG_DIR).mkdir(parents=True,exist_ok=True)
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)-7s %(message)s",
                    handlers=[logging.StreamHandler(),
                              logging.FileHandler(Path(config.LOG_DIR)/'1_download_cmems.log')])
try:
    main()
    LOG.info("SUCCESS %s", __file__)
except Exception:
    LOG.exception("FAILED %s", __file__)
    raise
