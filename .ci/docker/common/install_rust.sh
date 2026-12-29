#!/bin/bash
# The Rust that rust-toolchain.toml names, for every user of the image.
set -euo pipefail

curl -fsSL --retry 5 https://sh.rustup.rs |
    sh -s -- -y --no-modify-path --profile minimal --component llvm-tools --default-toolchain "${RUST_VERSION:?}"
chmod -R a+rwX "${RUSTUP_HOME:?}" "${CARGO_HOME:?}"
