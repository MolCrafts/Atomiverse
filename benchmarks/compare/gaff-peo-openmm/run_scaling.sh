#!/bin/bash
# Speed (and optionally memory) scaling at fixed density. Engine setup is
# included in the ten-second per-engine deadline. Step times always come from
# unmonitored runs; memory comes from a separate probe run per engine
# (compare.py --measure-memory; MEASURE_MEMORY=0 skips it).
#
#   bash run_scaling.sh BUILD    (or RUN_SCRIPT=.../run_scaling.sh in gpu_job.sh)
#
# Required: DATA (equilibrated GAFF PEO data), FF, OPENMM_ENV.
# Optional: PRECISION [double], REPLICAS ["1 2 3 4"], STEPS [30], SAMPLES [3],
#           MEASURE_MEMORY [1], OUT_ROOT [logs/gaff-scaling].
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BUILD="${1:?build directory required}"
: "${OPENMM_ENV:?set OPENMM_ENV to a Python env with openmm}"
: "${DATA:?set DATA to equilibrated GAFF PEO data}"
: "${FF:?set FF to GAFF coefficients}"
resource_args=()
if [[ "${MEASURE_MEMORY:-1}" == "1" ]]; then
    resource_args+=(--measure-memory)
fi
for rep in ${REPLICAS:-1 2 3 4}; do
    "$OPENMM_ENV/bin/python" "$HERE/compare.py" \
        --data "$DATA" --ff "$FF" --atv "$BUILD/bin/bench_gaff" \
        --out "${OUT_ROOT:-logs/gaff-scaling}/${PRECISION:-double}-r$rep" \
        --replicate "$rep" --precision "${PRECISION:-double}" \
        --steps "${STEPS:-30}" --warmup 10 --samples "${SAMPLES:-3}" --budget 10 \
        "${resource_args[@]}"
done
