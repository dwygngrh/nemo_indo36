# NEMO regional preprocessing — INDO36

Python preprocessing tools for a regional NEMO 4.2.2 configuration using z-partial-step (ZPS) vertical coordinates. The example configuration is INDO36. This guide describes the beginner archive and its actual script names.

Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
Version: 26-Nov-2026
Made in CERFACS-Toulouse, France

## 1. Requirements and installation

Use Linux, WSL2 on Windows, or a Linux HPC cluster. Install Miniconda or Miniforge from its official distribution, or use the Conda installation provided by your HPC administrator. The Python environment does not install or compile NEMO itself.

Extract the archive into a dedicated directory:

```bash
mkdir -p nemo_prepro
tar -xf nemo_prepro_BRIN_HPC_bathymetry.tar -C nemo_prepro
cd nemo_prepro
```

If you already have the source directory (for example from GitHub), simply enter it instead. No public repository URL is assumed.

Create and activate the environment:

```bash
conda env create -f environment.yml
conda activate nemo_prepro
python --version
python -c "import numpy, scipy, pandas, xarray, netCDF4, numba, cdsapi, copernicusmarine; print('Imports OK')"
```

Python 3.11 is a proposed environment baseline, not a tested lockfile. The YAML lists the external libraries imported by the scripts; Python standard-library modules need no separate installation. NumPy handles arrays, SciPy interpolation and spatial searches, pandas dates and tables, xarray/netCDF4 NetCDF data, Numba compiled numerical loops, and cdsapi/copernicusmarine data access.

To update an existing environment:

```bash
conda env update -f environment.yml --prune
```

For optional NetCDF command-line inspection, install `libnetcdf` (or load the HPC NetCDF module) and check `command -v ncdump`.

### Data access accounts

- CMEMS: register at https://marine.copernicus.eu/ and authenticate with `copernicusmarine login`.
- ERA5: register at https://cds.climate.copernicus.eu/, accept the dataset terms, and configure `~/.cdsapirc` using the account's API instructions.
- GloFAS: register at https://ewds.climate.copernicus.eu/ and accept the dataset terms. Step 3 explicitly sets the EWDS API URL but uses cdsapi's configured credentials. Ensure the active credentials are valid for EWDS; if separate credentials are required, use the appropriate private configuration before running step 3.

Never commit API keys or credential files to GitHub. If data already exist locally, the corresponding download steps can be skipped.

## 2. Prepare directories and external tools

Run the following **before editing config.py**:

```bash
bash build_config.sh
```

This generates config.py, backs up an existing copy and creates configured directories. Running it again resets the configuration to the embedded defaults. It does not download or compile NEMO tools.

Default layout (some optional input directories may need manual creation):

```text
nemo_prepro/
├── config.py
├── environment.yml
├── build_config.sh
├── download_laptop.sh
├── submit_hpc.py
├── run_preprocessing.slurm
├── 1_download_cmems.py ... 12_make_namelist_cfg.py
├── make_bathymetry_mask_gui_fixed.py
├── mask_gui_nemo.py
├── namelist_bathy
├── jit_kernels.py
├── zps_depth.py
├── namelist_cfg_AMM12_template
├── namelist_cfg_domain_template
├── namelist_ref_domain_template
├── Data/
│   ├── GEBCO/
│   ├── Coastline/
│   ├── CMEMS/
│   ├── GLORYS/
│   ├── ERA5/
│   ├── GloFAS/
│   ├── TPXO10/
│   ├── FES2014/
│   └── Chlorophyll/
├── tools/
│   ├── DOMAINcfg/make_domain_cfg.exe
│   └── WEIGHTS/
│       ├── scripgrid.exe
│       ├── scrip.exe
│       └── scripshape.exe
└── run/
    ├── coordinates.nc
    ├── bathy_meter.nc
    ├── temporary_mask.nc
    ├── domain/
    ├── init/
    ├── bdy/
    ├── tides/
    ├── weights/
    ├── runoff/
    └── log/
```

Supply the regional NEMO coordinates and generate bathymetry (metres) using Step 0 below, or supply an existing compatible bathymetry. Compile DOMAINcfg and WEIGHTS from the compatible NEMO source distribution or point `NEMO_DOMAINCFG_DIR`, `DOMAINCFG_EXECUTABLE` and `NEMO_WEIGHTS_DIR` to existing HPC installations. These executables and source datasets are not included.

## 3. Configure the simulation

Edit `config.py` with a text editor. Example for an eight-core laptop:

```python
SIMULATION_NAME = "INDO36"
NPROCS = 8
INITIAL_WORKERS = 2
INITIAL_NUMBA_THREADS_PER_WORKER = 1
START_DATE = "2019-01-01"
END_DATE = "2019-03-31"
rn_DT = 150.0
INITIAL_SOURCE_TYPE = "GLORYS"
BOUNDARY_SOURCE_TYPE = "CMEMS"
BOUNDARY_OUTPUT_FREQUENCY = "monthly"
TIDE_MODEL = "TPXO10"
RIVER_START_DATE = "2019-01-01"
RIVER_END_DATE = "2019-03-31"
```

These are example settings, not a replacement for the complete config file. Adjust bounds, open edges, rim width, paths, source filenames, and dates for your domain. `MEMORY_BUDGET_GB` is advisory only. Initial workers are independent processes; boundary and river thread counts inherit NPROCS by default. Reduce workers and tile sizes if RAM is limited.

**Important date check:** GloFAS download and runoff dates now default to the simulation period. Ocean boundary data must also cover the configured extra day before and after the simulation. For the example, that means 2018-12-31 through 2019-04-01. Ensure atmospheric forcing covers any interpolation records needed by NEMO.

## 4. Input datasets

| Dataset | Default location / requirement |
|---|---|
| GEBCO elevation | `Data/GEBCO/gebco_2026.nc` |
| Land polygon shapefile | `Data/Coastline/SEA.shp` and companion files (`.shx`, `.dbf`, `.prj` where available) |
| Regional grid | `run/coordinates.nc` |
| Bathymetry | `run/bathy_meter.nc` |
| ZPS domain and mesh | `run/domain/domain_cfg.nc`, `run/domain/mesh_mask.nc` |
| CMEMS | `Data/CMEMS/CMEMS12_1dAV_{date}_{next_date}_{grid}_R{next_date}.nc` |
| Native GLORYS | `Data/GLORYS/GLORYS12V1_1dAV_{date}_{next_date}_{grid}_R{next_date}.nc` |
| ERA5 | `Data/ERA5/` daily forcing, e.g. `ERA5_1H_t2m_y2019m01d01.nc` |
| GloFAS | `Data/GloFAS/Glofass_global_01_2019.nc` (full calendar months) |
| TPXO10 | `Data/TPXO10/h_tpxo10.v2a.nc`, `u_tpxo10.v2a.nc`, `grid_tpxo10v2a.nc`, `sal_tpxo10.v2a.nc` |
| FES2014 | `Data/FES2014/` with `ocean_tide`, `eastward_velocity`, `northward_velocity` subdirectories |
| Chlorophyll | `Data/Chlorophyll/merged_ESACCI_BIOMER4V1R1_CHL_REG05.nc`, variable `CHLA` |

CMEMS and GLORYS use gridT, gridS, gridU, gridV and grid2D file groups. CMEMS is on a regular geographic grid; native GLORYS uses staggered grids. GLORYS, tide atlases and chlorophyll must be obtained separately. TPXO10 SAL is configured independently of the selected boundary tide atlas; review `TIDE_SAL_FILE` and `TIDE_SAL_OUTPUT_FILE` when changing atlas. Check access/licence requirements before distributing datasets.

### Data availability

GEBCO bathymetry data, NEMO regional grid coordinates, and TPXO tidal atlas data are available upon request to **Dr. Dwiyoga Nugroho**, Research Center for Oceanography, National Research and Innovation Agency (BRIN), Indonesia, subject to applicable data licensing and redistribution conditions. These datasets are not included in the software archive. Obtain the SEA land polygon shapefile separately; it is also required for the initial mask.

## Step 0. Create bathymetry and edit the land–sea mask (laptop)

Run this step on a laptop with a graphical desktop (Linux or WSL2 with GUI support). It is not part of the Slurm submission chain. If a compatible bathymetry already exists, this step may be skipped.

The three supplied files are:

| File | Purpose |
|---|---|
| `make_bathymetry_mask_gui_fixed.py` | Creates the initial polygon mask, opens the editor, interpolates GEBCO and writes NEMO bathymetry |
| `mask_gui_nemo.py` | Tkinter/Matplotlib interactive mask editor |
| `namelist_bathy` | INI-style settings for paths, interpolation, depths and mask reuse |

Install the updated environment (includes Shapely >= 2, Fiona, PyProj, Tk, Matplotlib, PyShp and MetPy for optional natural-neighbour interpolation):

```bash
conda env update -f environment.yml --prune
conda activate nemo_prepro
python -c "import tkinter, matplotlib, shapely, fiona, pyproj, shapefile, metpy; print('Bathymetry imports OK')"
mkdir -p Data/GEBCO Data/Coastline run
```

Place the GEBCO NetCDF, regional `coordinates.nc` and SEA land polygon shapefile in the locations listed above. The grid must contain `glamt` and `gphit`; GEBCO must contain rectilinear longitude/latitude axes and the configured elevation variable. Use an EPSG:4326 shapefile for correct GUI overlay. Keep all three scripts/settings files together in the project root, with the exact filenames shown.

Edit `namelist_bathy`. The supplied numerical defaults are preserved:

```ini
[bathy]
gebco = Data/GEBCO/gebco_2026.nc
grid = run/coordinates.nc
land_shp = Data/Coastline/SEA.shp
output = run/bathy_meter.nc
temp_mask = run/temporary_mask.nc
skip_gui = false
reuse_existing_mask = true
show_coastline_gui = true
elevation_var = elevation
interpolation = bilinear
min_depth = 0.555984
max_depth = 7383.04
sigma = 0.0
margin = 1.0
```

Paths are relative to the namelist location. Review depth limits for the intended domain. Other settings in the supplied namelist control interpolation tile sizes and natural-neighbour interpolation.

```bash
python make_bathymetry_mask_gui_fixed.py
```

The script creates the initial land–sea mask from SEA polygons (0 = land, 1 = ocean), then opens the GUI. Inspect the coastline, edit cells or rectangles, and use the trapped-sea and one-cell-strait cleaning tools only after checking their effects on important passages. Click **Save Mask**, then **Exit**. The script then interpolates GEBCO (bilinear by default; nearest and natural are alternatives), fills missing/nonpositive ocean depths using local linear interpolation with nearest fallback, applies depth limits and optional smoothing, and writes `run/bathy_meter.nc` with `Bathymetry`, `nav_lon` and `nav_lat`. Land depth is zero; ocean depth is positive in metres.

The saved `run/temporary_mask.nc` can be reused on subsequent runs. With `reuse_existing_mask = true`, the initial polygon classification is not repeated if a compatible mask exists. Set `skip_gui = true` to process without opening a window; Tk must still be installed because the script imports it. Back up the edited mask before experimenting. To create a fresh mask, choose a new `temp_mask` filename or move the old file aside; setting reuse to false alone does not overwrite it.

```bash
ncdump -h run/bathy_meter.nc
ncdump -h run/temporary_mask.nc
```

Transfer `run/coordinates.nc`, `run/bathy_meter.nc` and preferably the saved mask to HPC before Step 4. The bathymetry and mask must match the same grid. The supplied GUI and numerical algorithms have not been modified or tested with real datasets in this release.

## 5. Run the scripts in order

Run from the project root with the Conda environment activated. Execute one command at a time and check its output before proceeding.

| Step | Command | Purpose / output |
|---|---|---|
| 0 | `python make_bathymetry_mask_gui_fixed.py` | Laptop: create bathymetry and edited mask |
| 1 | `python 1_download_cmems.py` | Download daily ocean source data |
| 2 | `python 2_download_era5.py` | Download and prepare daily atmospheric forcing |
| 3 | `python 3_download_glofass.py` | Download monthly discharge data |
| 4 | `python 4_make_domain_mask.py` | Prepare domain namelists and run DOMAINcfg |
| 5 | `python 5_make_boundary_coordinates.py` | Generate `run/bdy/coordinates.bdy.nc` |
| 6 | `python 6_make_initial.py` | Interpolate initial state to ZPS model grid |
| 7 | `python 7_make_tides.py` | Generate T/U/V tidal harmonics and optional SAL |
| 8 | `python 8_make_ocean_boundary.py` | Generate monthly or yearly ocean boundaries |
| 9 | `python 9_make_era5_weights.py` | Generate bilinear and bicubic ERA5 weights |
| 10 | `python 10_make_chlorophyll_weights.py` | Generate chlorophyll weights (if enabled) |
| 11 | `python 11_make_river_runoff.py` | Map discharge to coastal cells and write monthly runoff |
| 12 | `python 12_make_namelist_cfg.py` | Generate draft `run/namelist_cfg` |

Step 4 can prepare namelists without running the executable:

```bash
python 4_make_domain_mask.py --namelists-only
```

If DOMAINcfg produces domain_cfg.nc but not mesh_mask.nc, generate a compatible mesh mask with NEMO mesh output enabled or provide an existing compatible file. Do not rename domain_cfg.nc as mesh_mask.nc. If both compatible files already exist, step 4 may be skipped. Set `REGENERATE_BOUNDARY_COORDINATES` appropriately when changing the grid or boundary settings.

## 6. Expected outputs

| Directory | Example filename |
|---|---|
| `run/init/` | `INDO36_init_y2019m01d01.nc` |
| `run/bdy/` | `INDO36_bdyT_ocean_y2019m01.nc` (also U/V) |
| `run/tides/` | `INDO36_bdytide_TPXO10_M2_grid_T.nc` (also U/V) |
| `run/tides/` | `INDO36_TPXO10_load_tide_gridT.nc` |
| `run/weights/` | `INDO36_weights_era5_bilin.nc`, `INDO36_weights_era5_bicub.nc` |
| `run/weights/` | `INDO36_weights_chl_bilin.nc`, `INDO36_weights_chl_bicub.nc` |
| `run/runoff/` | `river_runoff_y2019m01.nc` |
| `run/` | `namelist_cfg` |

River runoff deliberately has no simulation prefix. Standard grid filenames and downloaded source filenames are also independent of SIMULATION_NAME.

## 7. Laptop downloads and BRIN HPC execution

Install the Conda environment on both machines. On the laptop, edit config.py and run:

```bash
conda activate nemo_prepro
bash build_config.sh --dirs-only
bash download_laptop.sh
# If bathymetry is not already prepared, complete Step 0 before transfer.
```

Copy the program, edited config.py and Data/ to the HPC project directory (replace the example host and path):

```bash
rsync -avP ./ USER@BRIN_HOST:/path/to/nemo_prepro/
```

Supply coordinates, bathymetry, tidal atlases, chlorophyll and any native GLORYS inputs separately if not already copied. Compile or locate DOMAINcfg and WEIGHTS on HPC; laptop binaries may not be compatible. Do not copy credentials. On HPC:

```bash
conda activate nemo_prepro
bash build_config.sh --dirs-only
sinfo -o '%P %l %c %m %a'
python submit_hpc.py --dry-run
python submit_hpc.py
```

The submitter queues steps 4–12 as separate single-node Slurm jobs, using `afterok` dependencies. Downloads and the graphical bathymetry step are never submitted. Jobs run sequentially; a failed job prevents downstream jobs from running. The default resource requests are:

| Steps | Partition | CPUs | RAM | Wall time |
|---|---|---:|---:|---|
| 4–7, 9–12 | interactive | 8 | 64G | 4 hours |
| 8 | medium-small | 32 | 64G | 3 days |

These are proposed settings, not verified BRIN limits. Confirm exact partition spelling, batch submission permission on interactive, CPU/RAM quotas and maximum wall times using sinfo and site guidance. Edit HPC_* parameters in config.py as needed. Set HPC_CONDA_SH to the cluster's conda.sh path if conda is not available in batch shells. Load any required compiler/MPI/NetCDF modules in run_preprocessing.slurm before running the Python script. NPROCS automatically follows SLURM_CPUS_PER_TASK; outside Slurm it defaults to 8. No distributed MPI is used by the Python preprocessing jobs.

```bash
squeue -u "$USER"
sacct -j JOB_ID --format=JobID,JobName,State,Elapsed,ExitCode
python submit_hpc.py --start 8 --end 8
python submit_hpc.py --start 9
```

Use the last two commands only after the required earlier outputs are complete and no conflicting jobs are running. Check `run/log/slurm/` for per-job stdout/stderr and `run/log/` for processing logs. Do not edit config.py or scripts while queued jobs are pending. If a submission fails midway, already submitted jobs remain queued; inspect squeue before retrying. If step 8 exceeds the partition time limit, inspect existing output completeness before restarting; automatic checkpoint/restart is not guaranteed.

## 8. Check outputs and run NEMO

```bash
ncdump -h run/tides/INDO36_bdytide_TPXO10_M2_grid_T.nc
ncdump -h run/init/INDO36_init_y2019m01d01.nc
ncdump -h run/runoff/river_runoff_y2019m01.nc
ls run/log
```

Check dimensions, coordinate variables, time coverage, units, missing values and boundary indices. The tidal files should contain xb/yb, nav_lon/nav_lat and the appropriate z1/z2, u1/u2 or v1/v2 harmonics. Check the domain and forcing files use consistent grids and vertical levels.

The final script explicitly labels its namelist as a draft, not validated as runnable. Review all paths, forcing stems, date conventions, tide constituents, SAL switches, time step, open boundaries and MPI decomposition. Tide file checking is disabled by default (`CHECK_TIDE_FILES` in step 12); enable it for a stricter check. The script checks required river files. Supply a separately compiled NEMO executable, its reference namelist and any XIOS/XML configuration required by your build. Stage or link files where the namelist expects them and run a short test using your site's NEMO job launcher before a production simulation. This archive does not include a NEMO execution job or executable.

## 9. Troubleshooting and validation status

- `ModuleNotFoundError`: activate the environment and repeat the import check.
- Missing input: inspect config paths and dates, including boundary overlap days.
- DOMAINcfg or SCRIP executable not found: install compatible tools and check execute permissions.
- Out of memory: reduce INITIAL_WORKERS, NPROCS and tile sizes; request sufficient HPC memory.
- API errors: check credentials, dataset access and network restrictions.
- Inspect `run/log/` and `run/domain/domaincfg.log`; the namelist script currently uses the historical log name `11_make_namelist_cfg.log`.

The environment and instructions were prepared by inspecting the supplied beginner archive. No Conda solve, dataset download, numerical equivalence test or full NEMO simulation was performed for this documentation update. Existing Python scripts are unchanged. No software licence was supplied; add an appropriate licence before publishing publicly.
