"""Check committed GPW bands inputs before starting gpw-si-weighted-integral.

Run `python3 tools/check_gpw_bands.py` from the repository root before every
attempt. Proceed only on exit 0, when local dev contains every pinned blob.
The check ignores working files and accepts any commit with the same inputs.

Exit 1 prints JSON naming the inspected commit and the gpw-bands dependency
in waits_for. The unavailable list includes missing paths, non-blobs and
changed blobs. The changed list contains only the last group. Exit 2 reports
an inspection error on stderr. Stop on either failure.

Run `python3 -m unittest -v python.tests.test_check_gpw_bands` in any checkout.
With full history, run `python3 -m python.tests.test_check_gpw_bands` to verify
the recorded blobs against the four original commits. Neither check needs a
build or a CP2K installation.
"""

import json
import re
import subprocess
import sys

# git ls-tree -r --full-tree 76066294d1cb5f8e08d7d8bd44a4463fcf0b45cc
# Pin original decks, including PDOS sections stripped by the generator.
_INPUTS = "tools/cp2k_oracle/inputs"
_SPECTRA = f"{_INPUTS}/gpw-spectra"
_REQUIRED = {
    "benchmarks/periodic/gpw_spectra.py": "b6c6b242c3d27540a8313c4f2b42d8dbdddf1d80",
    "tools/cp2k_oracle/pin_gpw_bands_dos.py": "62dc3d9972ad83e82c7400950421a85dd872f7ce",
    "regressions/gpw/bands-dos/cp2k.json": "5768d639ff4fed96337980d24c8e122534a56308",
    f"{_INPUTS}/gpw-bands-si.inp": "417d467b431c7edff28d588b81deb36d216944ce",
    f"{_INPUTS}/gpw-bands-uks/si_uks_bands.inp": "9bf49a4a14ba87af18a8ca73cd2d69a736cccb66",
    f"{_INPUTS}/gpw-bands-metallic/na_bcc_smear_bands.inp": "ba05f8664fcde1a5d532b76b48e8902c73042cfa",
    f"{_INPUTS}/gpw-dos-si/si_gpw_dos.inp": "f200c88456fb6293f3ad4b87975d86742f5eed24",
    f"{_INPUTS}/gpw-dos-uks/si_gpw_dos_uks.inp": "c9888e81a56052935362b574d703efcf7fdb84a3",
    f"{_INPUTS}/gpw-dos-metallic/na_bcc_fd_dos.inp": "d3f207f101cceafdfca1997e95122660de603d78",
    f"{_SPECTRA}/na-fine-mesh.inp": "12cbf9b356db43ed329595912fd21309920ab562",
    f"{_SPECTRA}/na-fine-path.inp": "255a80badc30e3ea2397c8293c7bbc1ed9d4838f",
    f"{_SPECTRA}/na-mesh.inp": "3b3e600c62ab5026d1b7146ff23867d2a17dd3a7",
    f"{_SPECTRA}/na-path.inp": "ede99fe57ffcaf244c60b5b36cc387eb035fa734",
    f"{_SPECTRA}/na-tight-long-path.inp": "4e0670164395213ca8a9f84a32504eee083e7d9a",
    f"{_SPECTRA}/na-tight-mesh.inp": "4a7d748940e7547760dc40d45dda3ad2c606e56e",
    f"{_SPECTRA}/na-tight-path.inp": "ac6e66059eba17084e25f87903d0d4d736997651",
    f"{_SPECTRA}/si-changed.inp": "f9d79aabcd036b7749e49378678fc2a85b6ddacb",
    f"{_SPECTRA}/si-mesh.inp": "53ba336cedee152475e0dc2f8ec5e7172609b57d",
    f"{_SPECTRA}/si-moderate.inp": "f2da2c76dc88146f680dd8daa84a5faef5c8a703",
    f"{_SPECTRA}/si-path.inp": "0aee11755b86b1a2ec376d082ad58d7ce551bcb8",
    f"{_SPECTRA}/si-weighted.inp": "02f0b4899bb8dd25a0188780d66b2e80f880986e",
    f"{_SPECTRA}/uks-mesh.inp": "1b1405a0b609c0261a77423dd9c11ad7c00c2d7e",
    f"{_SPECTRA}/uks-path.inp": "349edf9b3f8cd6c53e36d0e0eefdec4574e8f3a9",
}

_OBJECT_ID = r"[0-9a-f]{40}"


def _unavailable(commit):
    queries = [f"{commit}:{path}" for path in _REQUIRED]
    result = subprocess.check_output(
        ["git", "cat-file", "--batch-check=%(objecttype) %(objectname)"],
        input="\n".join(queries) + "\n",
        text=True,
    )
    unavailable = []
    changed = []
    for (path, expected), query, reply in zip(
        _REQUIRED.items(), queries, result.splitlines(keepends=True), strict=True
    ):
        if reply == f"{query} missing\n":
            unavailable.append(path)
            continue
        match = re.fullmatch(rf"(blob|tree|commit|tag) ({_OBJECT_ID})\n", reply)
        if not match:
            raise ValueError(f"Unexpected Git response for {path}: {reply!r}")
        kind, oid = match.groups()
        if kind != "blob":
            unavailable.append(path)
        elif oid != expected:
            unavailable.append(path)
            changed.append(path)
    return unavailable, changed


def main():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", "refs/heads/dev^{commit}"], text=True
        ).removesuffix("\n")
        if not re.fullmatch(_OBJECT_ID, commit):
            raise ValueError(f"Unexpected Git commit: {commit!r}")
        unavailable, changed = _unavailable(commit)
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        print(f"Cannot inspect local dev: {error}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "commit": commit,
                "waits_for": ["gpw-bands"] if unavailable else [],
                "unavailable": unavailable,
                "changed": changed,
            }
        )
    )
    return 1 if unavailable else 0


if __name__ == "__main__":
    sys.exit(main())
