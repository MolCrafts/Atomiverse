#!/usr/bin/env bash
# Run an offline DFTB+ pin case.
# Usage:
#   source tools/tb_oracle/setup_dftbplus_env.sh
#   tools/tb_oracle/run_dftbplus_pin.sh tools/tb_oracle/inputs/dftbplus/h2_mio_scc [mio|3ob]
set -euo pipefail
CASE_DIR=${1:?case directory with geo.gen and dftb_in.hsd}
SK_KIND=${2:-mio}
: "${ATV_DFTBPLUS_SK_MIO:?source setup_dftbplus_env.sh first}"
: "${ATV_DFTBPLUS_SK_3OB:?}"
if [[ "$SK_KIND" == "3ob" ]]; then
  SK="$ATV_DFTBPLUS_SK_3OB"
else
  SK="$ATV_DFTBPLUS_SK_MIO"
fi
WORKDIR=$(mktemp -d "${TMPDIR:-/tmp}/atv-dftbplus-XXXXXX")
trap 'rm -rf "$WORKDIR"' EXIT
cp -a "$CASE_DIR/." "$WORKDIR/"
cd "$WORKDIR"
# Rewrite SlaterKoster Prefix to absolute SK dir if present
if [[ -f dftb_in.hsd ]]; then
  # inject absolute Prefix — cases often use Prefix = "./"
  sed -i "s|Prefix = \".*\"|Prefix = \"${SK}/\"|g" dftb_in.hsd
fi
# Never report output copied from an earlier run. The program banner
# identifies the executable version and its summary names the solver.
rm -f detailed.out results.tag
dftb+
if [[ -f results.tag ]]; then
  grep -Eq 'total_energy|mermin_energy|forces' results.tag
  cat results.tag
fi
if [[ -f detailed.out ]]; then
  cat detailed.out
fi
