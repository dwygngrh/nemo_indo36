#!/usr/bin/env python3
# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
# Beginner guide: Run this processing step after its required input files are ready. Read the configuration in config.py first.

from pathlib import Path
import logging
import subprocess
import time
import sys
import numpy as np
from netCDF4 import Dataset
import config

LOG = logging.getLogger('make_chlorophyll_weights')
# NEMO WEIGHTS namelist generator (reference: namelist_bilin / namelist_bicub).
def make_weight_namelist(kind, method, source_file, output_file):
    suffix = 'bilin' if method == 'bilinear' else 'bicub'
    return f"""&grid_inputs
 input_file='{source_file}'
 nemo_file='coordinates.nc'
 datagrid_file='remap_{kind}_grid.nc'
 nemogrid_file='remap_nemo_grid.nc'
 method='regular'
 input_lon='nav_lon'
 input_lat='nav_lat'
 nemo_lon='glamt'
 nemo_lat='gphit'
 nemo_mask='none'
 nemo_mask_value=10
 input_mask='none'
 input_mask_value=10
/
&remap_inputs
 num_maps=1
 grid1_file='remap_{kind}_grid.nc'
 grid2_file='remap_nemo_grid.nc'
 interp_file1='{kind}_to_nemo_{suffix}.nc'
 interp_file2='nemo_to_{kind}_{suffix}.nc'
 map1_name='{kind} to INDO36 {method}'
 map2_name='INDO36 to {kind} {method}'
 map_method='{method}'
 normalize_opt='frac'
 output_opt='scrip'
 restrict_type='latitude'
 num_srch_bins=90
 luse_grid1_area=.false.
 luse_grid2_area=.false.
/
&shape_inputs
 interp_file='{kind}_to_nemo_{suffix}.nc'
 output_file='{output_file}'
 ew_wrap=-1
/
"""




def surface(variable):
    return np.asarray(np.ma.filled(variable[(0,) * (variable.ndim - 2) +
                                           (slice(None), slice(None))], np.nan), dtype=np.float64)


def prepare(folder):
    source = Path(config.CHL_FILE)
    if not source.is_file():
        raise FileNotFoundError(source)
    with Dataset(source) as ds:
        lon = np.asarray(np.ma.filled(ds.variables['nav_lon'][:], np.nan), dtype=np.float64)
        lat = np.asarray(np.ma.filled(ds.variables['nav_lat'][:], np.nan), dtype=np.float64)
        if lon.ndim != 2 or lat.shape != lon.shape or not np.isfinite(lon).all() or not np.isfinite(lat).all():
            raise ValueError('CHL nav_lon/nav_lat must be finite 2D arrays with identical shape')
        lon1, lat1 = lon[0, :], lat[:, 0]
        if not (np.allclose(lon, lon1[None, :], rtol=0, atol=1e-5) and
                np.allclose(lat, lat1[:, None], rtol=0, atol=1e-5)):
            raise ValueError('CHL grid is curvilinear: regular SCRIP method is invalid; use a curvilinear grid workflow')
        for name, axis in (('longitude', lon1), ('latitude', lat1)):
            if len(axis) < 2 or not (np.all(np.diff(axis) > 0) or np.all(np.diff(axis) < 0)):
                raise ValueError(f'{name} axis is not strictly monotonic')
        if config.CHL_VARIABLE not in ds.variables:
            raise KeyError(f'Chlorophyll variable {config.CHL_VARIABLE} missing')
    # Use the original chlorophyll NetCDF directly; never create a reduced grid.
    def link_original(destination, original):
        original = Path(original).resolve(strict=True)
        if destination.is_symlink() or destination.exists():
            if destination.is_dir() and not destination.is_symlink():
                raise IsADirectoryError(destination)
            destination.unlink()
        destination.symlink_to(original)
        LOG.info('LINK %s -> %s', destination, original)

    link_original(folder / 'chl_grid.nc', source)
    coordinates = Path(config.COORDINATES)
    if not coordinates.is_file():
        raise FileNotFoundError(f'Missing NEMO coordinates: {coordinates}')
    link_original(folder / 'coordinates.nc', coordinates)
    with Dataset(coordinates) as ds:
        glamt = surface(ds.variables['glamt'])
        gphit = surface(ds.variables['gphit'])
        if glamt.shape != gphit.shape or not np.isfinite(glamt).all() or not np.isfinite(gphit).all():
            raise ValueError('Invalid NEMO T-grid coordinates')
    LOG.info('SOURCE grid=%s NEMO grid=%s', lon.shape, glamt.shape)


def run_tool(executable, folder, namelist):
    if not executable.is_file():
        raise FileNotFoundError(f'Missing NEMO WEIGHTS executable: {executable}')
    LOG.info('RUN %s %s', executable, namelist)
    with subprocess.Popen([str(executable.resolve()), namelist], cwd=folder,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as process:
        for line in process.stdout:
            LOG.info('[%s] %s', executable.name, line.rstrip())
        code = process.wait()
    if code:
        raise RuntimeError(f'{executable.name} failed (exit {code})')


def main():
    started = time.monotonic()
    folder = Path(config.CHL_WEIGHTS_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    prepare(folder)
    tools = Path(config.NEMO_WEIGHTS_DIR)
    for suffix, method in (('bilin', 'bilinear'), ('bicub', 'bicubic')):
        name = f'namelist_chl_{suffix}'
        output = Path(getattr(config, f'CHL_WEIGHTS_{suffix.upper()}_FILE'))
        if output.parent.resolve() != folder.resolve():
            raise ValueError(f'Weight output must be in {folder}: {output}')
        (folder / name).write_text(make_weight_namelist('chl', method, 'chl_grid.nc', output.name), encoding='utf-8')
        LOG.info('WROTE %s', folder / name)
        for executable in ('scripgrid.exe', 'scrip.exe', 'scripshape.exe'):
            run_tool(tools / executable, folder, name)
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError(f'Missing/empty output: {output}')
        with Dataset(output) as ds:
            if not ds.variables:
                raise ValueError('Empty weight dataset')
        LOG.info('DONE %s', output)
    LOG.info('Elapsed %.1fs', time.monotonic()-started)


Path(config.LOG_DIR).mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)-7s %(message)s',
                    handlers=[logging.StreamHandler(sys.stdout),
                              logging.FileHandler(Path(config.LOG_DIR) / '10_make_chlorophyll_weights.log')])
main()
