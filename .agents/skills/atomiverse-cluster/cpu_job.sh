#!/bin/bash -l
# Batch job: configure, build and test Atomiverse on one node. For every scheduler:
# partition, account, time and cores are options of the submit command, not of this file.
#
# Submit from the repository root, e.g. with Slurm:
#
#   sbatch -n 16 -t 00:40:00 .agents/skills/atomiverse-cluster/cpu_job.sh
#   ATV_CMAKE_FLAGS="-DATV_BUILD_GPW=OFF" ATV_CTEST_RE='Pppm' sbatch -n 16 -t 00:40:00 \
#     .agents/skills/atomiverse-cluster/cpu_job.sh
#
# Environment knobs, all optional:
#   ATV_ENV_FILE     shell file to source first: `module load ...`, OPENBLAS_ROOT, PATH.
#                    It belongs to the cluster; keep it outside the repository
#   ATV_MOLPY_PATH   molpy checkout                  (default: ../molpy)
#   ATV_CMAKE_FLAGS  extra -D flags, after the defaults below
#   ATV_TARGETS      build targets, separated by spaces (default: all)
#   ATV_CTEST_LABEL  ctest -L regex                  (default: every test)
#   ATV_CTEST_RE     ctest -R regex; '^$' runs no test
#   ATV_CTEST_JOBS   tests at a time                 (default: 8)
#   ATV_BUILD_DIR    build tree                      (default: build-cpu-job)
#   ATV_KEEP_BUILD   1 keeps the tree for another run
#   ATV_RUN          shell command after ctest, in the same environment; ${BUILD} is the
#                    tree. A benchmark needs the whole node, so ask for it exclusively:
#                    ATV_CMAKE_FLAGS="-DATV_BUILD_BENCHMARKS=ON" ATV_TARGETS=atv_perf \
#                    ATV_CTEST_RE='^$' ATV_RUN='${BUILD}/bin/atv_perf list' sbatch ...

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-${PBS_O_WORKDIR:-$PWD}}"

if [[ -n "${ATV_ENV_FILE:-}" ]]; then
    # Files of a module system read variables that are not set.
    set +u
    # shellcheck disable=SC1090
    source "${ATV_ENV_FILE}"
    set -u
fi
export ATV_MOLPY_PATH="${ATV_MOLPY_PATH:-$PWD/../molpy}"
# Many modules set the path of the linker only; the programs need it at run time too.
export LD_LIBRARY_PATH="${LIBRARY_PATH:-}:${LD_LIBRARY_PATH:-}"

export BUILD="${ATV_BUILD_DIR:-build-cpu-job}"
echo "host=$(hostname) arch=$(uname -m) commit=$(git rev-parse HEAD) build=${BUILD}"

# shellcheck disable=SC2086
cmake -B "${BUILD}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DATV_BUILD_TESTS=ON \
    -DATV_BUILD_HF=ON \
    -DATV_BUILD_PW=ON \
    -DATV_BUILD_GPW=ON \
    -DATV_BUILD_KSPACE=ON \
    -DBLA_VENDOR=OpenBLAS \
    ${ATV_CMAKE_FLAGS:-}

read -ra targets <<<"${ATV_TARGETS:-all}"
cmake --build "${BUILD}" --parallel "$(nproc)" --target "${targets[@]}"

status=0
select=()
[[ -z "${ATV_CTEST_LABEL:-}" ]] || select+=(-L "${ATV_CTEST_LABEL}")
[[ -z "${ATV_CTEST_RE:-}" ]] || select+=(-R "${ATV_CTEST_RE}")
ctest --test-dir "${BUILD}" --output-on-failure -j "${ATV_CTEST_JOBS:-8}" "${select[@]}" || status=$?

if [[ -n "${ATV_RUN:-}" ]]; then
    echo "+ ${ATV_RUN}"
    bash -c "${ATV_RUN}" || status=$?
fi

if [[ "${ATV_KEEP_BUILD:-0}" != 1 ]]; then
    rm -rf "${BUILD}"
fi
echo "status=${status}"
exit "${status}"
