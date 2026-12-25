#!/bin/bash
# What the native build needs on a GitHub runner, beyond uv, Python and Rust.
set -euo pipefail
if [ "$(uname)" = Darwin ]; then
    export HOMEBREW_NO_AUTO_UPDATE=1
    brew install --quiet libomp openblas fftw ninja ccache doxygen
else
    sudo apt-get update -qq
    sudo apt-get install -y -qq --no-install-recommends \
        libopenblas-pthread-dev libfftw3-dev zlib1g-dev ninja-build ccache doxygen
fi
echo "CCACHE_DIR=$GITHUB_WORKSPACE/build/ccache" >> "$GITHUB_ENV"
echo "CCACHE_MAXSIZE=2G" >> "$GITHUB_ENV"
echo "ATV_CHECK_CACHE=$GITHUB_WORKSPACE/build/check-cache" >> "$GITHUB_ENV"
