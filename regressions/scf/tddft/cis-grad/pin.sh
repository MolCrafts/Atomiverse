#!/usr/bin/env bash
set -euo pipefail
for deck in 'water sto-3g 10' 'ch2o-tda 6-31g* 208'; do
    read -r geom basis n <<< "$deck"
    python tools/pyscf_oracle/pin_scf.py tda --geom "$geom" --basis "$basis" --cart --charge 0 --spin 0 --channel singlet --conv-tol 1e-12 --conv-tol-grad 1e-8 --max-cycle 200 --nstates "$n" --td-conv-tol 1e-9 --td-max-cycle 200 --grad --td-grad-states 1 2 --cphf-conv-tol 1e-10 --cphf-max-cycle 200 | python -c 'import json,sys; print(json.dumps(json.load(sys.stdin), allow_nan=False))'
done
