#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "$(uname)" == Darwin && -z "${CAFFEINATED:-}" ]] && command -v caffeinate >/dev/null; then
    CAFFEINATED=1 exec caffeinate -i "$0" "$@"
fi
PY=${PYTHON:-.venv/bin/python}
$PY -W ignore scripts/01_simulate_tier0.py      
$PY -W ignore scripts/02_e1_train.py        
$PY -W ignore scripts/03_e2_attributions.py       
$PY -W ignore scripts/04_e3_counterfactuals.py      
$PY -W ignore scripts/05_e4_overlap.py              
$PY -W ignore scripts/06_summary.py                 
$PY -W ignore scripts/07_dice_loss_probe.py        
$PY -W ignore scripts/08_cf_provenance.py          
$PY -W ignore scripts/09_ext_ledidi.py            
