"""Check local dev before dispatching gpw-si-weighted-integral.

From the repository root run `python3 tools/check_gpw_bands.py` on every
attempt, before starting implementation, building or regenerating pins.
Only exit 0 permits dispatch. Exit 1 reports the dependency and missing or
non-blob paths as JSON. Exit 2 means inspection failed. The caller must
stop on either failure. No checkout, CP2K installation or build is needed.

Run the controls with `python3 -m unittest tools.test_check_gpw_bands`
in a repository containing both historical commits named in that file.
"""

import json
import subprocess
import sys

# Explicit manifest from pin_gpw_bands_dos.py at 76066294d1cb.
# Globbing an incomplete checkout would silently omit required decks.
_INPUTS = "tools/cp2k_oracle/inputs"
_REQUIRED = (
    "benchmarks/periodic/gpw_spectra.py",
    "tools/cp2k_oracle/pin_gpw_bands_dos.py",
    "regressions/gpw/bands-dos/cp2k.json",
    f"{_INPUTS}/gpw-bands-si.inp",
    f"{_INPUTS}/gpw-bands-uks/si_uks_bands.inp",
    f"{_INPUTS}/gpw-bands-metallic/na_bcc_smear_bands.inp",
    f"{_INPUTS}/gpw-dos-si/si_gpw_dos.inp",
    f"{_INPUTS}/gpw-dos-uks/si_gpw_dos_uks.inp",
    f"{_INPUTS}/gpw-dos-metallic/na_bcc_fd_dos.inp",
    *(
        f"{_INPUTS}/gpw-spectra/{stem}.inp"
        for stem in (
            "na-fine-mesh",
            "na-fine-path",
            "na-mesh",
            "na-path",
            "na-tight-long-path",
            "na-tight-mesh",
            "na-tight-path",
            "si-changed",
            "si-mesh",
            "si-moderate",
            "si-path",
            "si-weighted",
            "uks-mesh",
            "uks-path",
        )
    ),
)


def _unavailable(commit):
    queries = [f"{commit}:{path}" for path in _REQUIRED]
    result = subprocess.check_output(
        ["git", "cat-file", "--batch-check=%(objecttype)"],
        input="\n".join(queries) + "\n",
        text=True,
    )
    missing = []
    for path, query, kind in zip(_REQUIRED, queries, result.splitlines(), strict=True):
        if kind in (f"{query} missing", "tree", "commit", "tag"):
            missing.append(path)
        elif kind != "blob":
            raise ValueError(f"Unexpected Git response for {path}: {kind!r}")
    return missing


def main():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", "refs/heads/dev^{commit}"], text=True
        ).strip()
        missing = _unavailable(commit)
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        print(f"Cannot inspect local dev: {error}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "commit": commit,
                "waits_for": ["gpw-bands"] if missing else [],
                "unavailable": missing,
            }
        )
    )
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
