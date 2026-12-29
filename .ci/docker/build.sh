#!/bin/bash
# Build the image that a name describes, then ask the tools in it for their versions.
#
#   .ci/docker/build.sh atomiverse-ubuntu26.04-gcc15-clang23 [option of docker build]...
#   .ci/docker/build.sh atomiverse-ubuntu26.04-gcc15-clang23-cuda13.5
#
# ubuntu is required. Without gcc the image keeps the compiler of the distribution; without
# clang or cuda it has none. Rust and Python are the versions that the repository pins.
set -euo pipefail

image=${1:?usage: .ci/docker/build.sh atomiverse-ubuntu<version>[-gcc<n>][-clang<n>][-cuda<n.n>] [docker option]...}
shift
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

UBUNTU_VERSION='' GCC_VERSION='' CLANG_VERSION='' CUDA_VERSION=''
IFS=- read -ra parts <<<"${image}"
for part in "${parts[@]}"; do
    case "${part}" in
        atomiverse) ;;
        ubuntu[0-9]*) UBUNTU_VERSION=${part#ubuntu} ;;
        gcc[0-9]*) GCC_VERSION=${part#gcc} ;;
        clang[0-9]*) CLANG_VERSION=${part#clang} ;;
        cuda[0-9]*) CUDA_VERSION=${part#cuda} ;;
        *) echo "build.sh: '${part}' in '${image}' names nothing that this script installs" >&2; exit 2 ;;
    esac
done
[[ -n "${UBUNTU_VERSION}" ]] || { echo "build.sh: '${image}' names no ubuntu version" >&2; exit 2; }
RUST_VERSION=$(sed -n 's/^channel = "\(.*\)"/\1/p' "${root}/rust-toolchain.toml")
PYTHON_VERSION=$(<"${root}/python/.python-version")

args=(--build-arg "BUILD_ENVIRONMENT=${image}")
for name in UBUNTU_VERSION GCC_VERSION CLANG_VERSION CUDA_VERSION RUST_VERSION PYTHON_VERSION; do
    args+=(--build-arg "${name}=${!name}")
done
docker build "${args[@]}" -t "${image}" -f "${root}/.ci/docker/ubuntu/Dockerfile" "$@" "${root}/.ci/docker"

# expect <version> <command>...: the first lines of the command name the version.
expect() {
    local version=$1 output
    shift
    [[ -n "${version}" ]] || return 0
    output=$(docker run --rm "${image}" "$@")
    if ! grep -qE "(^|[^0-9.])${version//./\\.}([^0-9]|$)" <<<"${output}"; then
        printf 'build.sh: expected version %s of %s, but:\n%s\n' "${version}" "$1" "${output}" >&2
        exit 1
    fi
}
expect "${UBUNTU_VERSION}" cat /etc/os-release
expect "${GCC_VERSION}" g++ --version
expect "${CLANG_VERSION}" clang++ --version
expect "${CUDA_VERSION}" nvcc --version
expect "${RUST_VERSION}" rustc --version
expect "${PYTHON_VERSION}" python3 --version
