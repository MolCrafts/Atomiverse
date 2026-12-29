#!/bin/bash
# What every build of Atomiverse needs from the distribution (docs/developer/project-contract.md, "Build & test").
set -euo pipefail

# A stalled download is tried again instead of waited for.
printf 'Acquire::Retries "5";\nAcquire::http::Timeout "30";\nAcquire::https::Timeout "30";\n' >/etc/apt/apt.conf.d/80-retries
apt-get update
apt-get install -y --no-install-recommends \
    build-essential ca-certificates ccache cmake curl doxygen file git gnupg jq ninja-build pkg-config sudo \
    libfftw3-dev libopenblas-pthread-dev libopenmpi-dev openmpi-bin zlib1g-dev
rm -rf /var/lib/apt/lists/*
