#!/bin/bash
# The CUDA packages of NVIDIA: CUDA_PACKAGE (toolkit to build, libraries to run) of CUDA_VERSION.
# Empty version: none. The driver belongs to the host.
set -euo pipefail
[[ -n "${CUDA_VERSION:-}" ]] || exit 0

# shellcheck disable=SC1091
release=$(. /etc/os-release && echo "${ID}${VERSION_ID/./}")
arch=$(uname -m)
[[ "${arch}" != aarch64 ]] || arch=sbsa
repo="https://developer.download.nvidia.com/compute/cuda/repos/${release}/${arch}"
key=3bf863cc.pub
[[ "${release}" != ubuntu2604 ]] || key=60DF8A40.pub
install -d -m 0755 /etc/apt/keyrings
curl -fsSL --retry 5 "${repo}/${key}" -o /etc/apt/keyrings/cuda.asc
echo "deb [signed-by=/etc/apt/keyrings/cuda.asc] ${repo} /" >/etc/apt/sources.list.d/cuda.list
apt-get update
apt-get install -y --no-install-recommends "cuda-${CUDA_PACKAGE:-toolkit}-${CUDA_VERSION/./-}"
rm -rf /var/lib/apt/lists/*
