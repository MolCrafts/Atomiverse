#!/usr/bin/env bash
set -eu
inputs=$(cd "$(dirname "$0")/inputs/dftbplus" && pwd)
out=$1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
s-dftd3 --version
exec 3>"$out"
cd "$work"
for geometry in "$inputs"/dftb2-dispersion-d3-periodic/{dimer_mol.xyz,dimer_pbc12.gen} "$inputs/dftb2-atm/benzene.gen"; do
    for mode in off on; do
        set --
        if [ "$mode" = on ]; then set -- --atm; fi
        s-dftd3 "$geometry" --bj dftb3 "$@" --grad --json result.json
        python - "$geometry" "$mode" >&3 <<'PY'
import json, pathlib, sys
data = json.loads(pathlib.Path("result.json").read_text())
print(json.dumps(dict(input=pathlib.Path(sys.argv[1]).name, mode=sys.argv[2],
                      **{k: data[k] for k in ("version", "energy", "gradient", "virial")})))
PY
    done
done
