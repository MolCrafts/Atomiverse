#!/usr/bin/env bash
# GitHub runners only. molci keys both caches by check, OS and architecture.
set -euo pipefail

if [[ $(uname) == Darwin ]]; then
    HOMEBREW_NO_AUTO_UPDATE=1 brew install --quiet libomp openblas fftw ninja ccache
else
    sudo apt-get update -qq
    sudo apt-get install -y -qq --no-install-recommends \
        libopenblas-pthread-dev libfftw3-dev zlib1g-dev ninja-build ccache "$@"
fi

{
    echo "CCACHE_DIR=$GITHUB_WORKSPACE/build/ccache"
    echo "CCACHE_MAXSIZE=2G"
    echo "ATV_CHECK_CACHE=$GITHUB_WORKSPACE/build/check-cache"
} >> "$GITHUB_ENV"
