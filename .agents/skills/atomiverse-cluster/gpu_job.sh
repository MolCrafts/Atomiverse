#!/bin/bash -l
# Batch job: the CUDA build, every method in it, and its unit tests on a GPU node. It sets
# the CUDA flags and runs cpu_job.sh, which explains the submit command and every other knob.
#
#   sbatch --gpus 1 -c 8 -t 01:00:00 .agents/skills/atomiverse-cluster/gpu_job.sh
#
# The toolkit is the nvcc on PATH; ATV_ENV_FILE can put it there. More knobs:
#   ATV_CUDA_ARCHITECTURES  GPU of the node: 80 A100, 90 GH200, 120 RTX 5090 (default: 90;120)
#   ATV_TEST_GPUS           GPUs of the node (default: 1); more add the *On<N>Gpus tests

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-${PBS_O_WORKDIR:-$PWD}}"
nvidia-smi -L

export ATV_BUILD_DIR="${ATV_BUILD_DIR:-build-gpu-job}"
export ATV_CTEST_LABEL="${ATV_CTEST_LABEL:-cuda}"
flags="-DATV_BUILD_CUDA=ON -DATV_TEST_GPUS=${ATV_TEST_GPUS:-1}"
export ATV_CMAKE_FLAGS="${flags} ${ATV_CMAKE_FLAGS:-}"
# A scheduler runs a copy of this file, so its own path does not help.
exec .agents/skills/atomiverse-cluster/cpu_job.sh
