#!/usr/bin/env bash
# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
# Standalone generator for the complete Indo36 config.py (no template).
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
OUTPUT="$BASE_DIR/config.py"
if [[ "${1:-}" == "--dirs-only" ]]; then
  test -f "$OUTPUT"
else
if [[ -e "$OUTPUT" ]]; then
  cp -p "$OUTPUT" "$OUTPUT.bak.$(date +%Y%m%d_%H%M%S)"
fi
cat > "$OUTPUT" <<'PYCONFIG'
# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
# Beginner guide: Set paths, dates and model options here before running the numbered scripts.

import os
from pathlib import Path
from datetime import date

# Simulation name: prefix for model-specific forcing outputs.
SIMULATION_NAME = "INDO36"

# ============================================================================
# PARALLEL PROCESSING / HPC CONFIGURATION (all controls in one place)
# ============================================================================
# BRIN HPC job settings (verify limits with sinfo before submitting).
HPC_SHORT_PARTITION = "interactive"
HPC_BOUNDARY_PARTITION = "medium-small"
HPC_SHORT_CPUS = 8
HPC_BOUNDARY_CPUS = 32
HPC_SHORT_MEMORY = "64G"
HPC_BOUNDARY_MEMORY = "64G"
HPC_SHORT_TIME = "04:00:00"
HPC_BOUNDARY_TIME = "3-00:00:00"
HPC_ACCOUNT = ""  # Optional Slurm account
HPC_CONDA_ENV = "nemo_prepro"
HPC_CONDA_SH = ""  # Optional absolute path to etc/profile.d/conda.sh

# Total CPU allocation. On a 64-core node, start with 16/32 and benchmark 64.
NPROCS = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
MEMORY_BUDGET_GB = 55  # advisory only; not an enforced memory cap

# Initial conditions use separate processes; each opens source NetCDF files.
# Do NOT launch 64 independent heavy processes by default on a 64-GB node.
INITIAL_WORKERS = min(4, NPROCS)
INITIAL_NUMBA_THREADS_PER_WORKER = 1  # prevent nested oversubscription
INITIAL_TILE_ROWS = 32

# Boundary interpolation uses Numba shared-memory threads (no process pool).
BOUNDARY_NUMBA_THREADS = NPROCS

# SciPy cKDTree query threads used by river runoff processing.
RIVER_QUERY_WORKERS = NPROCS

# Memory-bounded SAL output tile size (not a thread count).
TIDE_SAL_TILE_ROWS = 128

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
RUN_DIR = BASE_DIR / "run"
LOG_DIR = RUN_DIR / "log"
COORDINATES = RUN_DIR / "coordinates.nc"
COORDINATES_BDY = RUN_DIR / "bdy" / "coordinates.bdy.nc"
# NEMO DOMAINcfg and WEIGHTS installations (HPC)
NEMO_TOOLS_DIR = BASE_DIR / "tools"
NEMO_DOMAINCFG_DIR = NEMO_TOOLS_DIR / "DOMAINcfg"
NEMO_WEIGHTS_DIR = NEMO_TOOLS_DIR / "WEIGHTS"
# Override if your compiled DOMAINcfg executable has another name.
DOMAINCFG_EXECUTABLE = NEMO_DOMAINCFG_DIR / "make_domain_cfg.exe"
DOMAIN_DIR = RUN_DIR / "domain"
DOMAIN_COORDINATES_FILE = COORDINATES
DOMAIN_BATHY_METER_FILE = RUN_DIR / "bathy_meter.nc"
DOMAIN_BATHY_LEVEL_FILE = DOMAIN_BATHY_METER_FILE  # compatibility alias; bathymetry is in metres
DOMAIN_CFG = DOMAIN_DIR / "domain_cfg.nc"
MESH_MASK = DOMAIN_DIR / "mesh_mask.nc"
DOMAIN_REFERENCE_NAMELIST = BASE_DIR / "namelist_ref_domain_template"
DOMAIN_CONFIGURATION_NAMELIST = BASE_DIR / "namelist_cfg_domain_template"
AUTHOR = "Dr. Dwiyoga Nugroho, Research Center For Oceanology, BRIN-Indonesia @2026"

# Simulation / preprocessing period (initial, boundary, namelist).
START_DATE = "2019-01-01"
END_DATE = "2019-03-31"
# NEMO baroclinic time step in seconds;
rn_DT = 150.0
# CMEMS Data Download 
CMEMS_DIR = DATA_DIR / "CMEMS"
CMEMS_INITIAL_DIR = CMEMS_DIR  # downloaded CMEMS files
CMEMS_BOUNDARY_DIR = CMEMS_DIR  # downloaded CMEMS files
CMEMS_DOWNLOAD_DIR = CMEMS_DIR  # output for download_cmems.py
CMEMS_FILENAME = "CMEMS12_1dAV_{date}_{next_date}_{grid}_R{next_date}.nc"
CMEMS_BOUNDARY_FILENAME = CMEMS_FILENAME  # separate boundary filename override if needed
CMEMS_START_DOWNLOAD = "2018-01-01"
CMEMS_END_DOWNLOAD = "2019-12-31"
CMEMS_DATASET = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
CMEMS_DATASETS = {}  # Optional variable -> product overrides, e.g. {"thetao": "..."}
CMEMS_BOUNDS = (87.0, 146.0, -23.0, 26.0)  # west, east, south, north
CMEMS_OVERWRITE = False

# ERA5 Data Download 
ERA5_START_DOWNLOAD = "2018-01-01"
ERA5_END_DOWNLOAD = "2019-12-31"
ERA5_FILENAME = "ERA5_1H_{variable}_{date}.nc"
ERA5_RAW_DIR = DATA_DIR / "ERA5"  # raw_ staging and processed forcing files
ERA5_FORCING_DIR = ERA5_RAW_DIR  # directory read by NEMO and the weights generator
ERA5_FORCING_STEM = "ERA5_1H_{variable}"  # NEMO adds _yYYYYmMMdDD.nc automatically
ERA5_WEIGHTS_INPUT_FILE = ERA5_FORCING_DIR / "ERA5_1H_t2m_y2019m01d01.nc"  # existing daily ERA5 file, editable
ERA5_WEIGHTS_BILIN_FILE = RUN_DIR / "weights" / f"{SIMULATION_NAME}_weights_era5_bilin.nc"
ERA5_WEIGHTS_BICUB_FILE = RUN_DIR / "weights" / f"{SIMULATION_NAME}_weights_era5_bicub.nc"
ERA5_WEIGHTS_FILE = ERA5_WEIGHTS_BILIN_FILE  # used by NEMO forcing namelist
ERA5_BOUNDS = CMEMS_BOUNDS  # (west, east, south, north)
ERA5_KEEP_MONTHLY_STAGING = False  # True retains downloaded monthly files
ERA5_OVERWRITE = False  # existing non-empty daily outputs are always skipped
ERA5_VARIABLES = {
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
    "t2m": "2m_temperature",
    "d2m": "2m_dewpoint_temperature",
    "msl": "mean_sea_level_pressure",
    "ssrd": "surface_solar_radiation_downwards",
    "strd": "surface_thermal_radiation_downwards",
    "tp": "total_precipitation",
    # Optional diagnostics / alternative forcing configurations:
    "sp": "surface_pressure",
    "tcc": "total_cloud_cover",
}
ERA5_DOWNLOAD_VARIABLES = (
    "u10", "v10", "t2m", "d2m", "msl",
    "ssrd", "strd", "tp",
)

# GloFAS Data Download 
GLOFAS_START_DOWNLOAD = START_DATE
GLOFAS_END_DOWNLOAD = END_DATE
GLOFAS_DOWNLOAD_DIR = DATA_DIR / "GloFAS"
GLOFAS_DIR = GLOFAS_DOWNLOAD_DIR  # compatibility with river processor
GLOFAS_FILENAME = "Glofass_global_{month}_{year}.nc"
GLOFAS_DATASET = "cems-glofas-historical"
GLOFAS_API_URL = "https://ewds.climate.copernicus.eu/api"
GLOFAS_OVERWRITE = False
GLOFAS_KEEP_INCOMPLETE = False

# Chlorophyll Data 
CHL_ENABLED = True
CHL_DIR = DATA_DIR / "Chlorophyll"
CHL_FILE = CHL_DIR / "merged_ESACCI_BIOMER4V1R1_CHL_REG05.nc"
CHL_VARIABLE = "CHLA"
CHL_WEIGHTS_INPUT_FILE = CHL_FILE  # existing chlorophyll NetCDF source
CHL_WEIGHTS_BILIN_FILE = RUN_DIR / "weights" / f"{SIMULATION_NAME}_weights_chl_bilin.nc"
CHL_WEIGHTS_BICUB_FILE = RUN_DIR / "weights" / f"{SIMULATION_NAME}_weights_chl_bicub.nc"
CHL_WEIGHTS_FILE = CHL_WEIGHTS_BILIN_FILE  # used by NEMO chlorophyll namelist
CHL_WEIGHTS_DIR = CHL_WEIGHTS_FILE.parent
CHL_CLIMATOLOGY = True  # 12 months repeat each simulation year
CHL_FREQUENCY_HOURS = -1.0  # monthly source fields (NEMO fldread convention)


# Make Initial Conditon
from datetime import date as _date, timedelta as _timedelta
CMEMS_INITIAL_FILES = {}  # populated after START_DATE definition
RIM_WIDTH = 10
OPEN_EDGES = ("south", "east", "north", "west")
REGENERATE_BOUNDARY_COORDINATES = False
INITIAL_OUTPUT_FILE = RUN_DIR / "init" / f"{SIMULATION_NAME}_init_y{date.fromisoformat(START_DATE):%Y}m{date.fromisoformat(START_DATE):%m}d{date.fromisoformat(START_DATE):%d}.nc"
# Initial source names use the same convention as the CMEMS downloader.
_initial_day = _date.fromisoformat(START_DATE)
_next_day = _initial_day + _timedelta(days=1)
CMEMS_INITIAL_FILES = {
    grid: CMEMS_FILENAME.format(date=_initial_day.strftime("%Y%m%d"),
                                next_date=_next_day.strftime("%Y%m%d"), grid=grid)
    for grid in ("gridT", "gridS", "gridU", "gridV", "grid2D")
}
INITIAL_MARGIN_DEGREES = 1.0
INITIAL_FILL_VALUE = 9.96921e36
INITIAL_DAILY_MEAN_AS_MIDNIGHT = True
INITIAL_SOURCE_TYPE = "GLORYS"   # "GLORYS" or "CMEMS"
BOUNDARY_SOURCE_TYPE = "CMEMS"  # "GLORYS" or "CMEMS"
GLORYS_DIR = DATA_DIR / "GLORYS"
GLORYS_INITIAL_DIR = GLORYS_DIR  # native ORCA GLORYS initial files
GLORYS_BOUNDARY_DIR = GLORYS_DIR  # native ORCA GLORYS boundary files
GLORYS_FILENAME = "GLORYS12V1_1dAV_{date}_{next_date}_{grid}_R{next_date}.nc"
GLORYS_BOUNDARY_FILENAME = GLORYS_FILENAME
GLORYS_VELOCITY_FRAME = "grid"  # "grid" or "geographic"
HORIZONTAL_METHOD = "nearest"

# Make Ocean Boundary Condition
BOUNDARY_OUTPUT_FREQUENCY = "monthly"  # "monthly" or "yearly"
# Extra source/output records around the simulation, in calendar days.
# Extra days are written to their actual calendar month/year files.
BOUNDARY_DAYS_BEFORE = 1
BOUNDARY_DAYS_AFTER = 1
BOUNDARY_OUTPUT_FILENAMES = {"t": f"{SIMULATION_NAME}_bdyT_ocean.nc", "u": f"{SIMULATION_NAME}_bdyU_ocean.nc", "v": f"{SIMULATION_NAME}_bdyV_ocean.nc"}
CMEMS_PATTERN = "*.nc"
CMEMS_RECURSIVE = True # Set to True only if CMEMS_DIR contains monthly/mixed-name files. 
CMEMS_SCAN_ALL_DATES = False
OCEAN_BDY_DIR = RUN_DIR / "bdy"
NLEVELS = None  # Automatically detected from domain_cfg.nc; no fixed level count

# Make Weights ERA5 and Chlorophyll 
ERA5_PREPARED_DIR = ERA5_FORCING_DIR
ERA5_WEIGHTS_DIR = RUN_DIR / 'weights'

# Make Tides
PROJECT_NAME = SIMULATION_NAME  # backward-compatible alias
TIDE_MODEL = 'TPXO10' # or 'FES2014'
TIDE_ATLAS_DIR = DATA_DIR / TIDE_MODEL
TIDE_OUTPUT_DIR = RUN_DIR / 'tides'
TIDE_TPXO_CONSTITUENTS = (
    'M2', 'S2', 'N2', 'K2', 'K1', 'O1', 'P1', 'Q1',
    'MM', 'MF', 'MSF', 'M4', 'MN4', 'MS4', '2N2', 'S1',
    '2Q1', 'J1', 'L2', 'M3', 'MU2', 'NU2', 'OO1', 'T2', 'M1',
)
TIDE_FES2014_CONSTITUENTS = (
    '2N2', 'EPS2', 'J1', 'K1', 'K2', 'L2', 'LA2', 'M2',
    'M3', 'M4', 'M6', 'M8', 'MF', 'MKS2', 'MM', 'MN4',
    'MS4', 'MSF', 'MSQM', 'MTM', 'MU2', 'N2', 'N4',
    'NU2', 'O1', 'P1', 'Q1', 'R2', 'S1', 'S2', 'S4',
    'SA', 'SSA', 'T2',
)
TIDE_CONSTITUENTS = (TIDE_FES2014_CONSTITUENTS if TIDE_MODEL.upper() == 'FES2014'
                     else TIDE_TPXO_CONSTITUENTS)
TIDE_HEIGHT_DATABASE = 'h_tpxo10.v2a.nc'
TIDE_TRANSPORT_DATABASE = 'u_tpxo10.v2a.nc'
TIDE_GRID_FILE = 'grid_tpxo10v2a.nc'
TIDE_GENERATE_BOUNDARY = True
TIDE_GENERATE_SAL = True
TIDE_SAL_FILE = DATA_DIR / 'TPXO10' / 'sal_tpxo10.v2a.nc'
TIDE_SAL_OUTPUT_FILE = TIDE_OUTPUT_DIR / f'{PROJECT_NAME}_TPXO10_load_tide_gridT.nc'

# Make Runoff Glofass 
# Independent runoff processing period (inclusive); source GloFAS files must cover it.
RIVER_START_DATE = START_DATE
RIVER_END_DATE = END_DATE
RIVER_OUTPUT_DIR = RUN_DIR / "runoff"
RIVER_OUTPUT_STEM = "river_runoff"
RIVER_TEMPERATURE = 25.0  # degrees Celsius
RIVER_SALINITY = 25.0     # g/kg
GLOFAS_MIN_DISCHARGE = 1.0
GLOFAS_COAST_DISTANCE_KM = 25.0
GLOFAS_OUTLET_SEPARATION_KM = 10.0
RIVER_SPREAD_THRESHOLD = 1500.0
RIVER_SPREAD_MAX_RADIUS = 50
RIVER_OVERWRITE = False
PYCONFIG
fi
# Create all project input/output directories from the generated configuration.
# Do not create NEMO_WEIGHTS_DIR: that is an external installation containing
# compiled executables, and a missing installation should not be concealed.
python3 - "$BASE_DIR" <<'PYDIRS'
import importlib.util
import sys
from pathlib import Path

base = Path(sys.argv[1]).resolve()
config_file = base / "config.py"
spec = importlib.util.spec_from_file_location("indo36_generated_config", config_file)
cfg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cfg)

# Explicit source-data folders plus directories used by each preprocessing step.
paths = {
    cfg.DATA_DIR,
    cfg.NEMO_TOOLS_DIR,
    cfg.NEMO_DOMAINCFG_DIR,
    cfg.NEMO_WEIGHTS_DIR,
    cfg.CMEMS_DIR,
    cfg.CHL_DIR,
    cfg.GLORYS_DIR,
    cfg.DATA_DIR / "TPXO10",
    cfg.DATA_DIR / "FES2014",
    cfg.RUN_DIR,
    cfg.DOMAIN_DIR,
    cfg.RUN_DIR / "init",
    cfg.RUN_DIR / "bdy",
    cfg.LOG_DIR,
    cfg.LOG_DIR / "slurm",
    cfg.ERA5_RAW_DIR,
    cfg.ERA5_FORCING_DIR,
    cfg.ERA5_PREPARED_DIR,
    cfg.ERA5_WEIGHTS_DIR,
    cfg.ERA5_WEIGHTS_FILE.parent,
    cfg.GLOFAS_DOWNLOAD_DIR,
    cfg.GLOFAS_DIR,
    cfg.OCEAN_BDY_DIR,
    cfg.TIDE_OUTPUT_DIR,
    cfg.RIVER_OUTPUT_DIR,
    cfg.CHL_WEIGHTS_DIR,
    cfg.CHL_WEIGHTS_FILE.parent,
    cfg.CMEMS_DOWNLOAD_DIR,
    cfg.CMEMS_INITIAL_DIR,
    cfg.CMEMS_BOUNDARY_DIR,
    cfg.GLORYS_INITIAL_DIR,
    cfg.GLORYS_BOUNDARY_DIR,
    cfg.INITIAL_OUTPUT_FILE.parent,
    cfg.COORDINATES_BDY.parent,
}
for path in sorted({Path(p).resolve() for p in paths}, key=str):
    path.mkdir(parents=True, exist_ok=True)
    print(f"Directory ready: {path}")

external = Path(cfg.NEMO_WEIGHTS_DIR)
if not external.is_dir():
    print(f"NOTE: NEMO WEIGHTS installation not found: {external}")
    print("      Configure NEMO_WEIGHTS_DIR before running weight generation.")
for name in ("NEMO_DOMAINCFG_DIR",):
    ext = Path(getattr(cfg, name))
    if not ext.is_dir():
        print(f"NOTE: external tool directory not found: {ext}")
PYDIRS
python3 -m py_compile "$OUTPUT"
echo "Generated $OUTPUT and created required directories."
