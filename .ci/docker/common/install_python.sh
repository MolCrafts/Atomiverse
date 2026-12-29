#!/bin/bash
# uv, and with it Python PYTHON_VERSION. The checks make their own environment (.github/check.py).
set -euo pipefail

curl -fsSL --retry 5 https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
uv python install "${PYTHON_VERSION:?}"
ln -sf "$(uv python find --managed-python "${PYTHON_VERSION}")" /usr/local/bin/python3
