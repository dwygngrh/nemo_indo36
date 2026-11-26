# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
# Beginner guide: Run this processing step after its required input files are ready. Read the configuration in config.py first.

from pathlib import Path
import logging
import subprocess
import time
import numpy as np
from netCDF4 import Dataset
import config

LOG = logging.getLogger('9_make_era5_weights')
# NEMO WEIGHTS namelist generator (reference: namelist_bilin / namelist_bicub).
def make_weight_namelist(kind, method, source_file, output_file):
    suffix = 'bilin' if method == 'bilinear' else 'bicub'
    return f"""&grid_inputs
 input_file='{source_file}'
 nemo_file='coordinates.nc'
 datagrid_file='remap_{kind}_grid.nc'
 nemogrid_file='remap_nemo_grid.nc'
 method='regular'
 input_lon='lon'
 input_lat='lat'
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
    index = (0,) * (variable.ndim - 2) + (slice(None), slice(None))
    return np.asarray(np.ma.filled(variable[index], np.nan), dtype=np.float64)


def find_era5_sample():
    root = Path(config.ERA5_PREPARED_DIR)
    if not root.is_dir():
        raise FileNotFoundError(f'ERA5_PREPARED_DIR does not exist: {root}')
    template = config.ERA5_FILENAME
    if '{variable}' not in template or '{date}' not in template:
        raise ValueError('ERA5_FILENAME must contain {variable} and {date}')
    # Use processed forcing only: raw_ files may have different coordinate names.
    for variable in ('t2m', 'u10', 'v10'):
        stem = config.ERA5_FORCING_STEM.format(variable=variable)
        matches = sorted(root.glob(f'{stem}_y????m??d??.nc'))
        if matches:
            return matches[0]
    raise FileNotFoundError(f'No ERA5 daily files found in {root} using {template}')


def get_axis(ds, candidates):
    for name in candidates:
        if name in ds.variables:
            axis = np.asarray(ds.variables[name][:], dtype=np.float64)
            if axis.ndim != 1 or axis.size < 2 or not np.isfinite(axis).all():
                raise ValueError(f'{name} must be a finite 1D axis with at least 2 points')
            return axis
    raise KeyError(f'Missing coordinate variable; tried {candidates}')


def prepare(folder):
    sample = Path(config.ERA5_WEIGHTS_INPUT_FILE)
    if not sample.is_file():
        raise FileNotFoundError(f"ERA5_WEIGHTS_INPUT_FILE missing: {sample}")
    LOG.info('ERA5 grid source: %s', sample)
    with Dataset(sample) as src:
        lon_name = next((n for n in ('longitude', 'lon') if n in src.variables), None)
        lat_name = next((n for n in ('latitude', 'lat') if n in src.variables), None)
        if lon_name is None or lat_name is None:
            raise KeyError('ERA5 file must contain longitude/latitude or lon/lat')
        lon = get_axis(src, (lon_name,))
        lat = get_axis(src, (lat_name,))
        if not (np.all(np.diff(lat) > 0) or np.all(np.diff(lat) < 0)):
            raise ValueError('ERA5 latitude axis must be monotonic')
        if not (np.all(np.diff(lon) > 0) or np.all(np.diff(lon) < 0)):
            raise ValueError('ERA5 longitude axis must be monotonic')
    # Link the ORIGINAL ERA5 NetCDF. Do not generate or copy a grid file.
    era5_link = folder / 'era5_grid.nc'
    if era5_link.is_symlink() or era5_link.exists():
        if era5_link.is_dir() and not era5_link.is_symlink():
            raise IsADirectoryError(era5_link)
        era5_link.unlink()
    era5_link.symlink_to(sample.resolve())
    LOG.info('Linked original ERA5 file: %s -> %s (lon=%s, lat=%s)',
             era5_link, sample.resolve(), lon_name, lat_name)
    coordinates = Path(config.COORDINATES)
    if not coordinates.is_file():
        raise FileNotFoundError(f'Missing NEMO coordinates: {coordinates}')
    # Preserve the complete native NEMO coordinates file: scripgrid.exe may
    # require more than glamt/gphit. A symlink avoids copying this large file.
    target = folder / 'coordinates.nc'
    if target.is_symlink() or target.exists():
        if target.is_dir() and not target.is_symlink():
            raise IsADirectoryError(target)
        target.unlink()
    target.symlink_to(coordinates.resolve())
    with Dataset(coordinates) as src:
        lon = surface(src.variables['glamt'])
        lat = surface(src.variables['gphit'])
        if lon.shape != lat.shape or lon.ndim != 2:
            raise ValueError('NEMO glamt/gphit must have identical 2D horizontal shape')
    LOG.info('Linked NEMO coordinates: %s -> %s; grid=%s', target, coordinates, lon.shape)
    return lon_name, lat_name


def run_tool(executable, folder, namelist):
    if not executable.is_file():
        raise FileNotFoundError(f'NEMO WEIGHTS executable missing: {executable}')
    LOG.info('START %s', executable)
    with subprocess.Popen([str(executable.resolve()), namelist], cwd=folder,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as process:
        for line in process.stdout:
            LOG.info('[%s] %s', executable.name, line.rstrip())
        code = process.wait()
    if code:
        raise RuntimeError(f'{executable.name} exited with code {code}')


def main():
    folder = Path(config.ERA5_WEIGHTS_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    lon_name, lat_name = prepare(folder)
    tools = Path(config.NEMO_WEIGHTS_DIR)
    for suffix, method in (('bilin', 'bilinear'), ('bicub', 'bicubic')):
        namelist = f'namelist_era5_{suffix}'
        output = Path(getattr(config, f'ERA5_WEIGHTS_{suffix.upper()}_FILE'))
        if output.parent.resolve() != folder.resolve():
            raise ValueError(f'Weight output must be in {folder}: {output}')
        (folder / namelist).write_text(make_weight_namelist('era5', method, 'era5_grid.nc', output.name).replace("input_lon='lon'", f"input_lon='{lon_name}'").replace("input_lat='lat'", f"input_lat='{lat_name}'"), encoding='utf-8')
        for name in ('scripgrid.exe', 'scrip.exe', 'scripshape.exe'):
            run_tool(tools / name, folder, namelist)
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError(f'WEIGHTS output missing or empty: {output}')
        with Dataset(output) as ds:
            if not ds.variables:
                raise ValueError(f'WEIGHTS output has no variables: {output}')
        LOG.info('DONE %s (%s)', output, method)
    LOG.info('Elapsed %.1fs', time.monotonic()-started)


Path(config.LOG_DIR).mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO,
    format='%(asctime)s %(levelname)-7s %(message)s',
    handlers=[logging.StreamHandler(),
              logging.FileHandler(Path(config.LOG_DIR) / '9_make_era5_weights.log')])
try:
    main()
    LOG.info("SUCCESS %s", __file__)
except Exception:
    LOG.exception("FAILED %s", __file__)
    raise
