#!/bin/bash -l
# Submit from the checkout root. Pass allocation options to the scheduler.
# The scheduler may copy this script. Load the runner from the checkout.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-${PBS_O_WORKDIR:-$PWD}}"
# shellcheck disable=SC1091
source .agents/skills/atomiverse-cluster/scripts/run_job.sh cpu
