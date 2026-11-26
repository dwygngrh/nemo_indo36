#!/usr/bin/env bash
# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
set -euo pipefail
cd "$(dirname "$0")"
# Activate nemo_prepro before running this script.
python 1_download_cmems.py
python 2_download_era5.py
python 3_download_glofass.py
