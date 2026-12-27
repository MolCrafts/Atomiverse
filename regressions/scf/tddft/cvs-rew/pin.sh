#!/usr/bin/env bash
set -eu
PYTHONPATH=. python -B "$(dirname "$0")/reference.py" "$@"
