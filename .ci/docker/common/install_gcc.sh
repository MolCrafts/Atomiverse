#!/bin/bash
# GCC_VERSION as the default compiler. Empty: the compiler of the distribution.
set -euo pipefail
[[ -n "${GCC_VERSION:-}" ]] || exit 0

apt-get update
# Asked of the installer: apt-cache also knows the names of packages that no source has.
if ! apt-get install --simulate "g++-${GCC_VERSION}" "gfortran-${GCC_VERSION}" >/dev/null 2>&1; then
    apt-get install -y --no-install-recommends software-properties-common
    add-apt-repository -y ppa:ubuntu-toolchain-r/test
fi
apt-get install -y --no-install-recommends "g++-${GCC_VERSION}" "gfortran-${GCC_VERSION}"
# Not cpp: the distribution manages that name itself, and a second link closes a loop.
for tool in gcc g++ gfortran gcov gcc-ar gcc-nm gcc-ranlib; do
    update-alternatives --install "/usr/bin/${tool}" "${tool}" "/usr/bin/${tool}-${GCC_VERSION}" 50
done
rm -rf /var/lib/apt/lists/*
