#!/usr/bin/env bash
# Exercise the batch runner with real CMake and CTest in an isolated checkout.
# No compiler, module system, cluster, Python package or scheduler required.
set -euo pipefail
shopt -s nullglob

scripts=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$scripts/../../../.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
cd "$scratch"
mkdir -p cmake .agents/skills/atomiverse-cluster/scripts bin
cp "$root/CMakePresets.json" .
cp "$root/cmake/AtvCudaArchitectures.cmake" cmake/
cp "$scripts"/{cpu_job,gpu_job,run_job}.sh .agents/skills/atomiverse-cluster/scripts/
printf '#!/usr/bin/env bash\nexit 0\n' > bin/nvidia-smi
chmod +x bin/nvidia-smi
printf 'ATV_CTEST_LABEL=^cp[u]$\n' > site.sh
touch cmake/AtvProductModules.cmake
cat > CMakeLists.txt <<'CMAKE'
cmake_minimum_required(VERSION 3.25)
project(Selection NONE)
if(ATV_BUILD_CUDA)
    include(cmake/AtvCudaArchitectures.cmake)
    file(WRITE "${CMAKE_BINARY_DIR}/architectures" "${CMAKE_CUDA_ARCHITECTURES}")
endif()
option(ATV_USE_MPI "Register MPI tests" OFF)
add_custom_target(atomiverse)
if(ATV_BUILD_TESTS)
    enable_testing()
    function(sample name label)
        add_test(NAME ${name} COMMAND "${CMAKE_COMMAND}" -E touch "${CMAKE_SOURCE_DIR}/${label}.ran")
        set_tests_properties(${name} PROPERTIES LABELS ${label})
    endfunction()
    sample(PW.CpuOnly cpu)
    sample(Physics.Excluded regression)
    if(ATV_BUILD_CUDA)
        sample(PW.GpuOnly cuda)
    endif()
    if(ATV_USE_MPI)
        sample(mpi_communication_halo_n2 mpi)
    endif()
endif()
CMAKE

# Reconfigure the same tree. A preset reads the current environment even
# after a command-line override, including the explicit OFF value.
check_architectures() {
    local preset=$1 env_arch=$2 expected=$3
    shift 3
    PATH="$PWD/bin:$PATH" ATV_CUDA_ARCHITECTURES="$env_arch" \
        cmake --preset "$preset" "$@" >configure.log 2>&1 || { cat configure.log >&2; exit 1; }
    local actual
    actual=$(<"build-$preset/architectures")
    if [[ $actual != "$expected" ]]; then
        echo "$preset expected architectures $expected, got $actual" >&2
        exit 1
    fi
}
for preset in cuda-unit cuda-perf; do
    check_architectures "$preset" 80 80
    check_architectures "$preset" 90 90
    check_architectures "$preset" 90 OFF -DCMAKE_CUDA_ARCHITECTURES=OFF
    check_architectures "$preset" "" '80;90;120'
done

# Reuse one build directory deliberately. Clear only this fixture's markers.
check_selection() {
    local expected=$1 backend=$2 rc=0 actual
    shift 2
    rm -f -- ./*.ran
    env -i PATH="$PWD/bin:$PATH" HOME="$PWD" ATV_BUILD_DIR="$PWD/build" \
        CMAKE_BUILD_PARALLEL_LEVEL=1 "$@" bash "$scripts/${backend}_job.sh" >job.log 2>&1 || rc=$?
    actual=$(printf '%s' ./*.ran)
    case "$expected" in
        empty) [[ $rc != 0 && -z $actual ]] && grep -q 'No tests were found' job.log && return 0 ;;
        reject) [[ $rc == 2 && -z $actual ]] && grep -q 'ATV_BUILD_TESTS is not enabled' job.log && return 0 ;;
        skip) [[ $rc == 0 && -z $actual ]] && return 0 ;;
        *) [[ $rc == 0 && $actual == "./$expected.ran" ]] && return 0 ;;
    esac
    cat job.log >&2
    echo "Expected $expected for $backend $*, got $actual with exit $rc." >&2
    exit 1
}

check_selection cuda gpu
check_selection cuda gpu ATV_CTEST_RE='^PW\.'
check_selection empty gpu ATV_CTEST_RE='CpuOnly'
check_selection mpi gpu ATV_CTEST_LABEL=mpi ATV_CTEST_RE='^mpi_communication_'
check_selection cuda gpu
grep -q '^ATV_USE_MPI:BOOL=OFF$' build/CMakeCache.txt || { echo "CUDA build retained MPI" >&2; exit 1; }
check_selection empty gpu ATV_CTEST_RE='^mpi_' ATV_CMAKE_FLAGS=-DATV_USE_MPI=ON
grep -q '^ATV_USE_MPI:BOOL=ON$' build/CMakeCache.txt || { echo "Explicit MPI flag was lost" >&2; exit 1; }
check_selection cpu cpu
check_selection cpu gpu ATV_ENV_FILE="$PWD/site.sh" PBS_O_WORKDIR="$PWD"
check_selection cuda gpu ATV_CTEST_LABEL='^cu[a-z]+$' SLURM_SUBMIT_DIR="$PWD"
check_selection mpi cpu ATV_CTEST_LABEL=mpi
check_selection reject cpu ATV_CMAKE_FLAGS='-DATV_BUILD_TESTS=OFF'
check_selection reject cpu ATV_CMAKE_FLAGS='-D ATV_BUILD_TESTS=OFF'
check_selection skip cpu ATV_CMAKE_FLAGS='-DATV_BUILD_TESTS=OFF' ATV_CTEST_RE='^$'
check_selection cpu cpu
echo "Batch selection checks passed."
