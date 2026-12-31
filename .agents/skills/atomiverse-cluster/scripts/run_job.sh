#!/usr/bin/env bash
# Shared by the two login-shell job templates. Keep site settings outside the checkout.
set -euo pipefail

if [[ ! -f cmake/AtvProductModules.cmake ]]; then
    echo "Submit from the Atomiverse repository root." >&2
    exit 2
fi
if [[ -n ${ATV_ENV_FILE:-} ]]; then
    # Module systems can read unset variables. Source them in this login shell.
    set +u
    # shellcheck disable=SC1090
    source "$ATV_ENV_FILE"
    set -u
fi
if [[ -n ${LIBRARY_PATH:-} ]]; then
    export LD_LIBRARY_PATH="$LIBRARY_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

backend=${1:-}
case "$backend" in
    cpu) selection=(-LE '^(cuda|mpi|regression)$') ;;
    gpu)
        selection=(-L '^cuda$' -LE regression)
        : "${ATV_TEST_GPUS:=1}"
        if [[ ! $ATV_TEST_GPUS =~ ^[1-9][0-9]*$ ]]; then
            echo "ATV_TEST_GPUS must be a positive integer." >&2
            exit 2
        fi
        if [[ ${SLURM_GPUS_ON_NODE:-} =~ ^[0-9]+$ ]] && (( ATV_TEST_GPUS > SLURM_GPUS_ON_NODE )); then
            echo "ATV_TEST_GPUS exceeds this node's allocation." >&2
            exit 2
        fi
        if command -v nvidia-smi >/dev/null; then nvidia-smi -L || true; fi
        ;;
    *) echo "Choose the CPU or GPU job template." >&2; exit 2 ;;
esac
shift
if [[ -n ${ATV_CTEST_LABEL:-} ]]; then
    selection=(-L "$ATV_CTEST_LABEL")
fi
: "${ATV_MOLPY_PATH:=$PWD/../molpy}"
export ATV_MOLPY_PATH
: "${ATV_CTEST_JOBS:=8}"
if [[ ! $ATV_CTEST_JOBS =~ ^[1-9][0-9]*$ ]]; then
    echo "ATV_CTEST_JOBS must be a positive integer." >&2
    exit 2
fi
# Match the source policy in cmake/AtvSourceStamp.cmake. A staged copy
# may sit inside an unrelated checkout on the compute node.
echo "host=$(hostname) arch=$(uname -m)"
if [[ -e .git ]]; then
    revision=$(git rev-parse HEAD)
    changes=$(git --no-optional-locks status --porcelain --untracked-files=no)
    state=clean
    if [[ -n $changes ]]; then state=dirty; fi
elif [[ -f .atv-source-commit ]]; then
    stamp=$(<.atv-source-commit)
    if [[ ! $stamp =~ ^([0-9a-f]{40})\ (clean|dirty)$ ]]; then
        echo "Invalid .atv-source-commit. Expected a full commit followed by clean or dirty." >&2
        exit 2
    fi
    revision=${BASH_REMATCH[1]}
    state=${BASH_REMATCH[2]}
else
    revision=unknown
    state=unknown
fi
echo "HEAD=$revision source=$state"

# Read every line without expanding globs or interpreting shell expressions.
read -r -d '' -a flags < <(printf '%s\0' "${ATV_CMAKE_FLAGS:-}")
read -r -d '' -a targets < <(printf '%s\0' "${ATV_TARGETS:-}")
if [[ -n ${ATV_TARGETS:-} && -z ${targets[0]:-} ]]; then
    echo "ATV_TARGETS contains no build targets." >&2
    exit 2
fi

# Append nonempty arrays only, including on Bash versions before 4.4 with nounset.
if [[ -n ${flags[0]:-} ]]; then
    set -- "$@" "${flags[@]}"
fi

# Reset the backend on a reused tree. An explicit label can select MPI on either host.
if [[ $backend == cpu ]]; then
    backend_flags=(-DATV_BUILD_CUDA=OFF)
else
    backend_flags=(-DATV_BUILD_CUDA=ON -DATV_TEST_GPUS="$ATV_TEST_GPUS")
fi
if [[ ${ATV_CTEST_LABEL:-} == mpi ]]; then
    backend_flags+=(-DATV_USE_MPI=ON)
fi
if [[ -n ${OPENBLAS_ROOT:-} ]]; then
    export CMAKE_PREFIX_PATH="$OPENBLAS_ROOT${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
fi

# Only a private directory created by this invocation is disposable.
if [[ -n "${ATV_BUILD_DIR:-}" ]]; then
    BUILD=$ATV_BUILD_DIR
else
    BUILD=$(mktemp -d "$PWD/build-$backend-job.XXXXXXXX")
    if [[ "${ATV_KEEP_BUILD:-0}" != 1 ]]; then
        trap 'rm -rf -- "$BUILD"' EXIT
    fi
fi
echo "BUILD=$BUILD"

cmake -S . -B "$BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DATV_BUILD_TESTS=ON \
    -DATV_USE_MPI=OFF \
    -DATV_MOLPY_PATH="$ATV_MOLPY_PATH" \
    -DBLA_VENDOR=OpenBLAS \
    -DATV_BUILD_HF=ON -DATV_BUILD_PW=ON -DATV_BUILD_GPW=ON -DATV_BUILD_KSPACE=ON \
    "$@" -DATV_BUILD_HIP=OFF "${backend_flags[@]}"

# Disabling testing leaves an old CTestTestfile.cmake in a reused build.
# Check the effective configuration after CMake has processed every flag.
if [[ ${ATV_CTEST_RE:-} != '^$' ]] &&
    ! grep -Eiq '^ATV_BUILD_TESTS:[^=]+=(ON|YES|TRUE|Y|1)$' "$BUILD/CMakeCache.txt"; then
    echo "ATV_BUILD_TESTS is not enabled. Set ATV_CTEST_RE='^$' for a build-only job." >&2
    exit 2
fi

parallelism=${CMAKE_BUILD_PARALLEL_LEVEL:-${SLURM_CPUS_PER_TASK:-${PBS_NP:-$(getconf _NPROCESSORS_ONLN)}}}
if [[ $backend == gpu ]]; then
    cmake --build "$BUILD" -j"$parallelism" --target atomiverse
fi
if [[ -n ${targets[0]:-} ]]; then
    cmake --build "$BUILD" -j"$parallelism" --target "${targets[@]}"
else
    cmake --build "$BUILD" -j"$parallelism"
fi

rc=0
if [[ "${ATV_CTEST_RE:-}" == '^$' ]]; then
    echo "CTest explicitly disabled (ATV_CTEST_RE=^$)."
else
    if [[ -n "${ATV_CTEST_RE:-}" ]]; then
        selection+=(-R "$ATV_CTEST_RE")
    fi
    echo "CTest selection: ${selection[*]}"
    ctest --test-dir "$BUILD" --output-on-failure --no-tests=error \
        -j"$ATV_CTEST_JOBS" "${selection[@]}" || rc=$?
fi

if [[ -n "${ATV_RUN:-}" ]]; then
    # Keep the module environment and the first failure, even if both fail.
    export BUILD
    post_rc=0
    bash -c "$ATV_RUN" || post_rc=$?
    if (( rc == 0 )); then
        rc=$post_rc
    fi
fi
echo "status=$rc"
exit "$rc"
