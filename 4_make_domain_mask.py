#!/usr/bin/env python3
# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
# Beginner guide: Run this processing step after its required input files are ready. Read the configuration in config.py first.
"""Generate isolated DOMAINcfg namelists and run NEMO DOMAINcfg in run/domain."""
from __future__ import annotations
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import config


def replace_setting(text: str, key: str, value: str, section: str = 'namdom') -> str:
    pattern = re.compile(r'(?ims)^(\s*&' + re.escape(section) + r'\b)(.*?)(^\s*/\s*$)')
    match = pattern.search(text)
    if not match:
        raise ValueError(f'Missing &{section} section')
    body = match.group(2)
    assignment = re.compile(r'(?im)^\s*' + re.escape(key) + r'\s*=.*$')
    # Remove commented duplicates only by inserting a definitive assignment at end.
    if assignment.search(body):
        body = assignment.sub('   ' + key + ' = ' + value, body, count=1)
    else:
        body += '\n   ' + key + ' = ' + value + '\n'
    return text[:match.start()] + match.group(1) + body + match.group(3) + text[match.end():]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--namelists-only', action='store_true', help='Prepare namelists without executing DOMAINcfg')
    parser.add_argument('--executable', type=Path, default=config.DOMAINCFG_EXECUTABLE)
    args = parser.parse_args()
    folder = Path(config.DOMAIN_DIR).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    for source, name in ((config.DOMAIN_COORDINATES_FILE, 'coordinates.nc'),
                         (config.DOMAIN_BATHY_METER_FILE, 'bathy_meter.nc')):
        source = Path(source).resolve()
        if not source.is_file():
            raise FileNotFoundError(f'Required DOMAINcfg input missing: {source}')
        target = folder / name
        if target.is_symlink() or target.exists():
            if target.resolve() != source:
                raise FileExistsError(f'{target} exists but does not refer to {source}')
        else:
            target.symlink_to(source)
    ref = Path(config.DOMAIN_REFERENCE_NAMELIST).read_text()
    cfg = Path(config.DOMAIN_CONFIGURATION_NAMELIST).read_text()
    cfg = replace_setting(cfg, 'cn_fcoord', "'coordinates.nc'")
    cfg = replace_setting(cfg, 'cn_topo', "'bathy_meter.nc'")
    cfg = replace_setting(cfg, 'nn_bathy', '1')
    cfg = replace_setting(cfg, 'nn_msh', '1')
    cfg = replace_setting(cfg, 'ln_zps', '.true.', 'namzgr')
    cfg = replace_setting(cfg, 'ln_zco', '.false.', 'namzgr')
    cfg = replace_setting(cfg, 'ln_sco', '.false.', 'namzgr')
    (folder / 'namelist_ref_domain').write_text(ref)
    (folder / 'namelist_cfg_domain').write_text(cfg)
    # DOMAINcfg expects standard namelist filenames in its working directory.
    shutil.copyfile(folder / 'namelist_ref_domain', folder / 'namelist_ref')
    shutil.copyfile(folder / 'namelist_cfg_domain', folder / 'namelist_cfg')
    print(f'DOMAINcfg namelists ready: {folder}')
    if args.namelists_only:
        return
    exe = args.executable.resolve()
    if not exe.is_file():
        candidates = sorted(Path(config.NEMO_DOMAINCFG_DIR).glob('*.exe'))
        raise FileNotFoundError(f'DOMAINcfg executable not found: {exe}; available .exe files: {candidates}')
    if not exe.stat().st_mode & 0o111:
        raise PermissionError(f'Not executable: {exe}')
    with (folder / 'domaincfg.log').open('w') as log:
        subprocess.run([str(exe)], cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not Path(config.DOMAIN_CFG).is_file():
        raise RuntimeError(f'DOMAINcfg did not create {config.DOMAIN_CFG}; inspect {folder / "domaincfg.log"}')
    if not Path(config.MESH_MASK).is_file():
        raise RuntimeError(
            f'DOMAINcfg generated {config.DOMAIN_CFG}, but not {config.MESH_MASK}. '
            'DOMAINcfg mesh output (nn_msh=1) does not guarantee a NEMO mesh_mask.nc. '
            'Generate mesh_mask.nc using the NEMO ocean executable with mesh output enabled, '
            'or provide a compatible mesh_mask.nc in run/domain. Do not rename domain_cfg.nc as mesh_mask.nc.'
        )
    print(f'Created {config.DOMAIN_CFG} and {config.MESH_MASK}')

if __name__ == '__main__':
    main()
