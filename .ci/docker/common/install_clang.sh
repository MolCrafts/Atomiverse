#!/bin/bash
# clang and lld of CLANG_VERSION, from the LLVM project. Empty: none.
set -euo pipefail
[[ -n "${CLANG_VERSION:-}" ]] || exit 0

# shellcheck disable=SC1091
codename=$(. /etc/os-release && echo "${VERSION_CODENAME}")
install -d -m 0755 /etc/apt/keyrings
curl -fsSL --retry 5 https://apt.llvm.org/llvm-snapshot.gpg.key -o /etc/apt/keyrings/llvm.asc
echo "deb [signed-by=/etc/apt/keyrings/llvm.asc] https://apt.llvm.org/${codename}/ llvm-toolchain-${codename}-${CLANG_VERSION} main" \
    >/etc/apt/sources.list.d/llvm.list
apt-get update
apt-get install -y --no-install-recommends "clang-${CLANG_VERSION}" "lld-${CLANG_VERSION}" "libomp-${CLANG_VERSION}-dev"
# clang and clang-tidy take the headers of the newest GCC, and Open MPI brings a gfortran newer than g++, without a C++ library.
newest=$(find /usr/lib/gcc/*-linux-gnu -mindepth 1 -maxdepth 1 -name '[0-9]*' -printf '%f\n' | sort -n | tail -n 1)
apt-get install -y --no-install-recommends "libstdc++-${newest}-dev"
for tool in clang clang++ lld ld.lld; do
    update-alternatives --install "/usr/bin/${tool}" "${tool}" "/usr/bin/${tool}-${CLANG_VERSION}" 50
done
rm -rf /var/lib/apt/lists/*
