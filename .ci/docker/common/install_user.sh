#!/bin/bash
# A user for the jobs. 1001 is the user of GitHub's runners, who owns the checkout there.
set -euo pipefail

useradd --create-home --uid 1001 --shell /bin/bash ci
echo 'ci ALL=(ALL) NOPASSWD:ALL' >/etc/sudoers.d/ci
# The checkout is mounted and may belong to someone else.
git config --system --add safe.directory '*'
