#!/bin/bash
# The programs that start the checks. pre-commit and .github/check.py fetch the linters
# themselves, in the versions that the repository pins.
set -euo pipefail

uv tool install pre-commit
uv tool install git+https://github.com/MolCrafts/molcrafts-ci@v1
