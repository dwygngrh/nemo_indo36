#!/usr/bin/env python3
# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
# Beginner guide: Run this processing step after its required input files are ready. Read the configuration in config.py first.

import importlib.util
import re
import logging
import sys
import time
from datetime import date, timedelta
from pathlib import Path


def load_config(path):
    spec = importlib.util.spec_from_file_location('indo36_local_config', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def section(text, name):
    match = re.search(r'(?m)^&' + re.escape(name) + r'\b[^\n]*\n.*?^/\s*$', text, re.S | re.M)
    if not match:
        raise ValueError('Missing template namelist section: ' + name)
    return match


def setkey(text, sec, key, value):
    match = section(text, sec)
    block = match.group()
    pattern = re.compile(r'(?m)^(\s*' + re.escape(key) + r'\s*=\s*)([^!\n]*)(.*)$')
    key_match = pattern.search(block)
    if key_match:
        replacement = key_match.group(1) + value
        comment = key_match.group(3).strip()
        if comment:
            replacement += ' ' + key_match.group(3).lstrip()
        block = block[:key_match.start()] + replacement + block[key_match.end():]
    else:
        block = block[:block.rfind('\n/')] + '\n   ' + key + ' = ' + value + block[block.rfind('\n/'):]
    return text[:match.start()] + block + text[match.end():]


def replace_section(text, sec, replacement):
    match = section(text, sec)
    return text[:match.start()] + replacement.strip() + text[match.end():]


def fld(stem, frequency, variable, interp=True, climatology=False, period='yearly', weights='', rotation=''):
    return (f"'{stem}', {frequency:.1f}, '{variable}', "
            f"{'.true.' if interp else '.false.'}, "
            f"{'.true.' if climatology else '.false.'}, "
            f"'{period}', '{weights}', '{rotation}', ''")


def stem(filename):
    name = Path(filename).name
    return name[:-3] if name.endswith('.nc') else name


# Edit these settings directly; run with: python 12_make_namelist_cfg.py
CONFIG_FILE = Path('config.py')
TEMPLATE_FILE = Path('namelist_cfg_AMM12_template')
OUTPUT_FILE = None  # None -> RUN_DIR / 'namelist_cfg'
ENABLE_RIVERS = True
CHECK_TIDE_FILES = False

C = load_config(CONFIG_FILE)
DT = float(C.rn_DT)  # seconds; single source of truth in config.py
Path(C.LOG_DIR).mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO,
    format='%(asctime)s %(levelname)-7s %(message)s',
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler(Path(C.LOG_DIR) / '12_make_namelist_cfg.log', mode='a', encoding='utf-8')],
    force=True)
LOG = logging.getLogger('make_namelist_cfg')
def _log_unhandled(exc_type, exc_value, exc_traceback):
    LOG.error('FAILED namelist generation', exc_info=(exc_type, exc_value, exc_traceback))
sys.excepthook = _log_unhandled
LOG.info('START namelist generation config=%s template=%s', CONFIG_FILE, TEMPLATE_FILE)
LOG.info('PERIOD %s to %s dt=%s enable_rivers=%s', C.START_DATE, C.END_DATE, DT, ENABLE_RIVERS)
src = TEMPLATE_FILE.read_text()
LOG.info('TEMPLATE READ bytes=%d', len(src))
out = OUTPUT_FILE or Path(C.RUN_DIR) / 'namelist_cfg'
start, end = date.fromisoformat(C.START_DATE), date.fromisoformat(C.END_DATE)
if end < start or not __import__('math').isfinite(DT) or DT <= 0:
    raise ValueError('Invalid dates or rn_DT: require a positive finite time step')
steps_per_day = 86400.0 / DT
if not __import__('math').isclose(steps_per_day, round(steps_per_day), rel_tol=0, abs_tol=1e-9):
    raise ValueError('rn_DT must divide 86400 seconds exactly for daily-aligned INDO36 runs')
steps_day = round(steps_per_day)
nsteps = (end - start + timedelta(days=1)).days * steps_day
# Warn early when independent downloader periods do not cover the simulation.
for label, first, last in (
    ('CMEMS', C.CMEMS_START_DOWNLOAD, C.CMEMS_END_DOWNLOAD),
    ('ERA5', C.ERA5_START_DOWNLOAD, C.ERA5_END_DOWNLOAD),
):
    if date.fromisoformat(first) > start or date.fromisoformat(last) < end:
        LOG.warning('%s download period %s..%s does not cover simulation %s..%s',
                    label, first, last, start, end)
# Check GloFAS download coverage against the independent runoff processing period.
river_start = date.fromisoformat(C.RIVER_START_DATE)
river_end = date.fromisoformat(C.RIVER_END_DATE)
if river_end < river_start:
    raise ValueError('RIVER_END_DATE precedes RIVER_START_DATE')
if ENABLE_RIVERS:
    if river_start > start or river_end < end:
        LOG.warning('River runoff processing %s..%s does not cover simulation %s..%s',
                    river_start, river_end, start, end)
    glofas_start = date.fromisoformat(C.GLOFAS_START_DOWNLOAD)
    glofas_end = date.fromisoformat(C.GLOFAS_END_DOWNLOAD)
    if glofas_start > river_start or glofas_end < river_end:
        LOG.warning('GloFAS download %s..%s does not cover runoff processing %s..%s',
                    glofas_start, glofas_end, river_start, river_end)
LOG.info('TIMESTEPS start=1 end=%d days=%d steps_per_day=%d rn_DT=%g seconds',
         nsteps, (end-start).days+1, steps_day, DT)
for sec, updates in {
    'namrun': {'cn_exp': f"'{C.SIMULATION_NAME}'", 'nn_it000': '1', 'nn_itend': str(nsteps),
               'nn_date0': start.strftime('%Y%m%d'), 'ln_rstart': '.false.',
               'nn_stock': str(nsteps), 'nn_write': str(steps_day),
               'cn_ocerst_in': f"'{C.SIMULATION_NAME}_restart_oce'",
               'cn_ocerst_out': f"'{C.SIMULATION_NAME}_restart_oce'"},
    'namdom': {'rn_Dt': f'{DT:g}.' if float(DT).is_integer() else str(DT)},
    'namcfg': {'ln_read_cfg': '.true.', 'cn_domcfg': "'" + stem(C.DOMAIN_CFG) + "'"},
    'namsbc': {'ln_flx': '.false.', 'ln_blk': '.true.', 'ln_rnf': '.true.' if ENABLE_RIVERS else '.false.',
               'ln_apr_dyn': '.true.', 'ln_ssr': '.false.'},
    'nam_tide': {'ln_tide': '.true.', 'ln_tide_pot': '.true.', 'ln_read_load': '.true.',
                 'ln_scal_load': '.false.', 'cn_tide_load': "'" + Path(C.TIDE_SAL_OUTPUT_FILE).name + "'"},
    'nambdy': {'ln_bdy': '.true.'},
    'nambdy_dta': {'ln_zinterp': '.false.', 'ln_full_vel': '.false.'},
}.items():
    LOG.info('SECTION %s parameters=%d', sec, len(updates))
    for k, v in updates.items():
        src = setkey(src, sec, k, v)
        LOG.info('SET %s.%s = %s', sec, k, v)

# RGB solar penetration with satellite chlorophyll-a (separate source grid).
# Chlorophyll weights must be generated for CHL nav_lon/nav_lat -> NEMO T grid;
# ERA5 weights are NOT interchangeable with this 721x361 source grid.
chl_enabled = bool(C.CHL_ENABLED)
src = setkey(src, 'namsbc', 'ln_traqsr', '.true.' if chl_enabled else '.false.')
src = setkey(src, 'namtra_qsr', 'ln_qsr_rgb', '.true.')
src = setkey(src, 'namtra_qsr', 'nn_chldta', '1' if chl_enabled else '0')
if chl_enabled:
    chl_file = Path(C.CHL_FILE)
    chl_weights = Path(C.CHL_WEIGHTS_FILE)
    if not chl_file.is_file():
        LOG.warning('CHL input file not found yet: %s', chl_file)
    if not chl_weights.is_file():
        LOG.warning('CHL interpolation weights not found: %s (must be generated separately)', chl_weights)
    # NEMO's sn_chl is an fldread descriptor; do not reuse ERA5 grid weights.
    src = setkey(src, 'namtra_qsr', 'cn_dir', "'" + str(chl_file.parent) + "/'")
    src = setkey(src, 'namtra_qsr', 'sn_chl',
                 fld(stem(chl_file.name), float(C.CHL_FREQUENCY_HOURS),
                     str(C.CHL_VARIABLE), interp=True,
                     climatology=bool(C.CHL_CLIMATOLOGY), period='yearly',
                     weights=str(chl_weights)))
    LOG.info('CHL enabled file=%s var=%s weights=%s climatology=%s',
             chl_file, C.CHL_VARIABLE, chl_weights, C.CHL_CLIMATOLOGY)

# Rebuild tide constituent list rather than keeping the AMM12 15 constituents.
m = section(src, 'nam_tide')
block = re.sub(r'(?m)^\s*sn_tide_cnames\(\d+\)\s*=.*\n', '', m.group())
tide_lines = ''.join(f"   sn_tide_cnames({i}) = '{c}'\n" for i, c in enumerate(C.TIDE_CONSTITUENTS, 1))
block = block.replace('\n/', '\n' + tide_lines + '/')
src = src[:m.start()] + block + src[m.end():]

# Boundary files are single multi-day files; do not pretend they are daily files.
src = setkey(src, 'nambdy_dta', 'cn_dir', "'" + str(Path(C.OCEAN_BDY_DIR)) + "/'")
mapping = {'bn_ssh': ('t', 'sossheig'), 'bn_u2d': ('u', 'vobtcrtx'),
           'bn_v2d': ('v', 'vobtcrty'), 'bn_u3d': ('u', 'vozocrtx'),
           'bn_v3d': ('v', 'vomecrty'), 'bn_tem': ('t', 'votemper'),
           'bn_sal': ('t', 'vosaline')}
for key, (typ, var) in mapping.items():
    src = setkey(src, 'nambdy_dta', key,
                 fld(stem(C.BOUNDARY_OUTPUT_FILENAMES[typ]), 24., var, period=C.BOUNDARY_OUTPUT_FREQUENCY.lower()))

# Step 7 outputs <project>_bdytide_<atlas>_<constituent>_grid_<T/U/V>.nc.
# NEMO's nambdy_tide:filtide takes the prefix ending before the constituent.
tide_root = f"{C.PROJECT_NAME}_bdytide_{C.TIDE_MODEL}_"
tide_dir = Path(C.TIDE_OUTPUT_DIR)
tide_prefix = tide_dir / tide_root
expected_tides = [tide_dir / f'{tide_root}{constituent}_grid_{grid}.nc'
                  for constituent in C.TIDE_CONSTITUENTS for grid in ('T', 'U', 'V')]
missing_tides = [path for path in expected_tides if not path.is_file()]
if CHECK_TIDE_FILES and missing_tides:
    raise FileNotFoundError(f'Missing {len(missing_tides)}/{len(expected_tides)} tide files; first: {missing_tides[0]}')
src = setkey(src, 'nambdy_tide', 'filtide', "'" + str(tide_prefix) + "'")

# T/S initialization uses Step 2 initial_state.nc; U/V/SSH startup still
# requires verification because namtsd only initializes temperature/salinity.
initial = stem(C.INITIAL_OUTPUT_FILE)
tsd = ("&namtsd\n"
       "   ln_tsd_init = .true.\n"
       "   ln_tsd_dmp = .false.\n"
       "   cn_dir = '" + str(Path(C.INITIAL_OUTPUT_FILE).parent) + "/'\n"
       "   sn_tem = " + fld(initial, 0., 'votemper', interp=False) + "\n"
       "   sn_sal = " + fld(initial, 0., 'vosaline', interp=False) + "\n/\n")
before = section(src, 'namcfg')
src = src[:before.start()] + tsd + '\n' + src[before.start():]

# Remove inactive AMM12 forcing blocks. SST restoring and atmospheric
# pressure forcing is configured separately below.
for unused in ('namsbc_flx', 'namsbc_ssr', 'namsbc_apr'):
    src = replace_section(src, unused, '')

# NEMO 4.2 reference namsbc_blk, not the AMM12 precomputed flux mode.
weights = str(Path(C.ERA5_WEIGHTS_FILE))
era_dir = str(Path(C.ERA5_FORCING_DIR)) + '/'
# NEMO fldread daily convention: <stem>_yYYYYmMMdDD.nc.
# The descriptor must contain the undated stem; NEMO selects each day.
block = ["&namsbc_blk", "   ln_NCAR = .true.", "   ln_humi_sph = .false.",
         "   ln_humi_dpt = .true.", "   ln_humi_rlh = .false.",
         "   ln_tair_pot = .false.", "   cn_dir = '" + era_dir + "'"]
for key, var in [('sn_wndi','u10'), ('sn_wndj','v10'),
                 ('sn_qsr','ssrd'), ('sn_qlw','strd'),
                 ('sn_tair','t2m'), ('sn_humi','d2m'),
                 ('sn_prec','tp')]:
    block.append(f"   {key} = " + fld(C.ERA5_FORCING_STEM.format(variable=var),
                                     1., var, period='daily', weights=weights))
block.append("   sn_snow = " + fld(C.ERA5_FORCING_STEM.format(variable='tp'),
                                   1., 'snow', period='daily', weights=weights))
block.append('/')
# Atmospheric pressure is specified in namsbc_apr, not twice in namsbc_blk.
anchor = section(src, 'namsbc')
src = src[:anchor.end()] + '\n\n' + '\n'.join(block) + '\n' + src[anchor.end():]

# Enable ERA5 mean sea-level pressure as atmospheric-pressure forcing.
# OBC inverse-barometer correction disabled: CMEMS SSH already includes it.
apr = ("&namsbc_apr\n"
       "   rn_pref = 101000.\n"
       "   ln_ref_apr = .false.\n"
       "   ln_apr_obc = .false.\n"
       "   cn_dir = '" + era_dir + "'\n"
       "   sn_apr = " + fld(C.ERA5_FORCING_STEM.format(variable='msl'), 1., 'msl',
                            period='daily', weights=weights) + "\n/\n")
anchor = section(src, 'namsbc_rnf')
src = src[:anchor.start()] + apr + '\n' + src[anchor.start():]

# River runoff: one NetCDF per calendar month, daily values on the NEMO T grid.
# NEMO fldread monthly convention: <stem>_yYYYYmMM.nc.
river_dir = Path(C.RIVER_OUTPUT_DIR)
river_stem = str(getattr(config, 'RIVER_OUTPUT_STEM', 'river_runoff'))
month_cursor = start.replace(day=1)
river_files = []
while month_cursor <= end:
    river_files.append(river_dir / f'{river_stem}_y{month_cursor.year:04d}m{month_cursor.month:02d}.nc')
    month_cursor = (month_cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
missing_rivers = [p for p in river_files if not p.is_file() or p.stat().st_size == 0]
LOG.info('RIVER forcing=%s directory=%s stem=%s expected_months=%d missing=%d',
         ENABLE_RIVERS, river_dir, river_stem, len(river_files), len(missing_rivers))
for path in missing_rivers:
    LOG.warning('RIVER missing monthly forcing: %s', path)
if ENABLE_RIVERS and missing_rivers:
    raise FileNotFoundError('Generate monthly river forcing first with 11_make_river_runoff.py; missing: ' + str(missing_rivers[0]))
src = setkey(src, 'namsbc_rnf', 'ln_rnf_mouth', '.false.')
src = setkey(src, 'namsbc_rnf', 'ln_rnf_depth', '.false.')
src = setkey(src, 'namsbc_rnf', 'ln_rnf_tem', '.true.' if ENABLE_RIVERS else '.false.')
src = setkey(src, 'namsbc_rnf', 'ln_rnf_sal', '.true.' if ENABLE_RIVERS else '.false.')
src = setkey(src, 'namsbc_rnf', 'cn_dir', "'" + str(river_dir) + "/'")
# These optional AMM12 fields are disabled; clear inherited file references.
for inactive_key in ('sn_cnf', 'sn_dep_rnf'):
    src = setkey(src, 'namsbc_rnf', inactive_key,
                 fld('', 0., '', interp=False, climatology=False, period='yearly'))
for key, var in [('sn_rnf', 'rorunoff'), ('sn_s_rnf', 'rosaline'), ('sn_t_rnf', 'rotemper')]:
    src = setkey(src, 'namsbc_rnf', key,
                 fld(river_stem, 24., var, interp=False, climatology=False, period='monthly'))
    LOG.info('RIVER namelist %s variable=%s stem=%s period=monthly frequency=24h', key, var, river_stem)
# Depth forcing is inactive, so do not refer to a nonexistent river-depth field.
LOG.info('RIVER ln_rnf=%s ln_rnf_tem=%s ln_rnf_sal=%s ln_rnf_depth=false',
         ENABLE_RIVERS, ENABLE_RIVERS, ENABLE_RIVERS)

# Restart name is the NEMO stem; NEMO adds file suffixes/extensions.
# ln_rstart remains false for the first run from initial conditions.
# The initial state is a separate product; its startup mechanism must be checked
# against the NEMO build, so do not silently claim the file is a restart.
src = src.replace('!                          AMM12 configuration', f'!                          {C.SIMULATION_NAME} configuration')
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(src)
LOG.info('OUTPUT SAVED %s bytes=%d', out, out.stat().st_size)
LOG.info('Created: %s', out)
LOG.info('Start/end: %s %s steps/day: %d total: %d', start, end, steps_day, nsteps)
LOG.info('Tidal prefix: %s', tide_prefix)
LOG.info('Tidal files: %d expected; %d currently missing', len(expected_tides), len(missing_tides))
LOG.warning('This is a draft namelist, NOT validated as runnable NEMO forcing.')
LOG.info('SUCCESS namelist generation')

