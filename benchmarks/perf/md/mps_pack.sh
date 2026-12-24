#!/bin/bash
# MPS packing throughput: K concurrent CUDA MD processes on one GPU under
# NVIDIA MPS. Run inside a GPU allocation after building atv_perf with the
# md.residency case (ATV_BUILD_BENCHMARKS, ATV_BUILD_CUDA, ATV_BUILD_KSPACE)
# in each tree to compare.
#
#   mps_pack.sh OUT BUILD_DIR [BUILD_DIR ...]
#
# For every build, case (lj-nve, ion-pme), size (side 13/20/32 ≈ 2k/8k/32k
# atoms) and K in {1,2,4,8}: launch K identical processes at once and report
# the aggregate steady rate, the sum of each process's steps/s over its own
# timed sample (units/seconds of its atv_perf result; process start-up, graph
# capture and warm-up excluded), next to the whole wall time. MPS shares the
# SMs.
set -uo pipefail
OUT=$1; shift
mkdir -p "$OUT"
export CUDA_MPS_PIPE_DIRECTORY=$(mktemp -d) CUDA_MPS_LOG_DIRECTORY=$(mktemp -d)
nvidia-cuda-mps-control -d || { echo "MPS daemon failed to start"; exit 1; }
trap 'echo quit | nvidia-cuda-mps-control' EXIT
STEPS=${STEPS:-2000}
printf "build case side K steps wall_s agg_steps_per_s\n" | tee "$OUT/mps.txt"
for build in "$@"; do
  for c in lj-nve ion-pme; do
    for side in 13 20 32; do
      for K in 1 2 4 8; do
        start=$(date +%s.%N)
        for ((p = 0; p < K; ++p)); do
          "$build/bin/atv_perf" run --case md.residency --variant $c --size $side \
            --steps $STEPS --repeats 1 --threads 1 \
            --json "$OUT/log-$(basename $(dirname $build))-$c-$side-$K-$p.json" >/dev/null 2>&1 &
        done
        wait
        end=$(date +%s.%N)
        wall=$(echo "$end - $start" | bc -l)
        agg=$(python3 -c 'import json, sys
print(sum(s["units"] / s["seconds"] for f in sys.argv[1:] for r in json.load(open(f))
          if r["status"] == "ok" for s in r["samples"]))' \
              "$OUT"/log-$(basename $(dirname $build))-$c-$side-$K-*.json)
        rm -f "$OUT"/log-$(basename $(dirname $build))-$c-$side-$K-*.json
        printf "%s %s %s %s %s %.3f %.1f\n" "$(basename $(dirname $build))" $c $side $K $STEPS $wall $agg | tee -a "$OUT/mps.txt"
      done
    done
  done
done
