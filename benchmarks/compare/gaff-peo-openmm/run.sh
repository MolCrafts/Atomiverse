#!/bin/bash
# Fragment check, optional OpenMM Reference-platform check, then the timed
# ATV-vs-OpenMM comparison per replication. gpu_job.sh runs it after the
# build; it also runs standalone on any CUDA node.
#
#   bash run.sh BUILD
#
# Required: DATA, FF (LAMMPS real data + coefficients), OPENMM_ENV.
# Optional: PRECISION [double], STEPS [100], REPLICAS ["1 3"] (n^3
#           orthorhombic), SKEW_REPLICAS [""] (same system, tilted supercell),
#           REFERENCE_CHECK_DATA (adds a nonbonded check on OpenMM Reference).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BUILD="${1:?build directory required}"
: "${OPENMM_ENV:?set OPENMM_ENV to a Python env with openmm}"
: "${DATA:?set DATA to GAFF LAMMPS data}"
: "${FF:?set FF to GAFF coefficients}"
PY="$OPENMM_ENV/bin/python"
ATV="$BUILD/bin/atv_perf"
[[ -x "$ATV" ]] || { echo "missing $ATV (build target atv_perf)" >&2; exit 1; }
mkdir -p logs/gaff-openmm
"$PY" "$HERE/compare.py" \
    --data "$HERE/fragment.data" --ff "$HERE/fragment.ff" --atv "$ATV" \
    --out "logs/gaff-openmm/fragment-${PRECISION:-double}" \
    --precision "${PRECISION:-double}" --steps 5 --budget 10
if [[ -n "${REFERENCE_CHECK_DATA:-}" ]]; then
    timeout 10s "$PY" "$HERE/compare.py" \
        --data "$REFERENCE_CHECK_DATA" --ff "$FF" --atv "$ATV" \
        --out logs/gaff-openmm/raw-reference --engine openmm \
        --platform Reference --term nonbonded --steps 1
fi
cases=()
for rep in ${REPLICAS:-1 3}; do cases+=("$rep:"); done
for rep in ${SKEW_REPLICAS:-}; do cases+=("$rep:skew"); done
for case in "${cases[@]}"; do
    rep=${case%%:*}
    skew=${case#*:}
    out="logs/gaff-openmm/${PRECISION:-double}-r$rep${skew:+-skew}"
    "$PY" "$HERE/compare.py" \
        --data "$DATA" --ff "$FF" --atv "$ATV" \
        --out "$out" --replicate "$rep" ${skew:+--skew} \
        --precision "${PRECISION:-double}" \
        --steps "${STEPS:-100}" --budget 10
    # Per-component profile (CUDA-event intervals, graphs off).
    timeout 10s "$ATV" run --case md.gaff-pme --param "input=$out/input.txt" \
        --param twin=0 --steps 50 --repeats 1 --timing components \
        --json "$out/profile.json" > "$out/profile.log"
done
