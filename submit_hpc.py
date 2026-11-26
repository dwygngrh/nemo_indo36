#!/usr/bin/env python3
# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
"""Submit the numbered preprocessing jobs, not the download scripts."""
import argparse
import subprocess
import config

parser = argparse.ArgumentParser()
parser.add_argument('--start', type=int, default=4)
parser.add_argument('--end', type=int, default=12)
parser.add_argument('--dry-run', action='store_true')
args = parser.parse_args()
if not 4 <= args.start <= args.end <= 12:
    parser.error('Choose steps between 4 and 12.')

scripts = [
    '4_make_domain_mask.py',
    '5_make_boundary_coordinates.py',
    '6_make_initial.py',
    '7_make_tides.py',
    '8_make_ocean_boundary.py',
    '9_make_era5_weights.py',
    '10_make_chlorophyll_weights.py',
    '11_make_river_runoff.py',
    '12_make_namelist_cfg.py',
]
log_dir = config.LOG_DIR / 'slurm'
log_dir.mkdir(parents=True, exist_ok=True)
previous_job = ''
for step in range(args.start, args.end + 1):
    script = scripts[step - 4]
    if step == 8:
        partition = config.HPC_BOUNDARY_PARTITION
        cpus = config.HPC_BOUNDARY_CPUS
        memory = config.HPC_BOUNDARY_MEMORY
        walltime = config.HPC_BOUNDARY_TIME
    else:
        partition = config.HPC_SHORT_PARTITION
        cpus = config.HPC_SHORT_CPUS
        memory = config.HPC_SHORT_MEMORY
        walltime = config.HPC_SHORT_TIME
    name = config.SIMULATION_NAME + '_' + str(step)
    command = ['sbatch', '--parsable', '--job-name=' + name,
               '--partition=' + partition, '--cpus-per-task=' + str(cpus),
               '--mem=' + memory, '--time=' + walltime,
               '--chdir=' + str(config.BASE_DIR),
               '--output=' + str(log_dir / (name + '_%j.out')),
               '--error=' + str(log_dir / (name + '_%j.err'))]
    if config.HPC_ACCOUNT:
        command.append('--account=' + config.HPC_ACCOUNT)
    if previous_job:
        command.append('--dependency=afterok:' + previous_job)
        command.append('--kill-on-invalid-dep=yes')
    command.extend([str(config.BASE_DIR / 'run_preprocessing.slurm'), script,
                    config.HPC_CONDA_ENV, config.HPC_CONDA_SH])
    if args.dry_run:
        print(command)
        previous_job = 'DRY_RUN_' + str(step)
    else:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        previous_job = result.stdout.strip().split(';')[0]
        print(script, 'submitted as job', previous_job, flush=True)
