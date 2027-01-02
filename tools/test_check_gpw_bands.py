"""Check the GPW bands manifest against the original Git trees (requires full history)."""

import json
import subprocess
import unittest
from unittest.mock import patch

from tools import check_gpw_bands as check

if not __debug__:
    raise RuntimeError("Run the GPW bands controls with Python assertions enabled")

_DEV = "6ba285679a7f779573897a894008e4f507fb9a99"
_PROVIDER = "76066294d1cb5f8e08d7d8bd44a4463fcf0b45cc"
_SAME_INPUTS = "70af2384adc818517cb9756cbe33dc5c0d5cf853"
_CHANGED_REPLAY = "ab89e7ad192964534aeed1a0bebd92a9f0f2c13a"


class CheckGpwBands(unittest.TestCase):
    def test_original_decks(self):
        reference = "regressions/gpw/bands-dos/cp2k.json"
        records = json.loads(subprocess.check_output(["git", "show", f"{_PROVIDER}:{reference}"]))
        assert set(check._REQUIRED) == {
            reference,
            "benchmarks/periodic/gpw_spectra.py",
            "tools/cp2k_oracle/pin_gpw_bands_dos.py",
            *(f"tools/cp2k_oracle/inputs/{record['input']}" for record in records),
        }

    def test_historical_trees(self):
        assert len(set(check._REQUIRED)) == 23
        missing, changed = check._unavailable(_DEV)
        assert len(missing) == 17
        assert "regressions/gpw/bands-dos/cp2k.json" in missing
        assert changed == []
        assert check._unavailable(_PROVIDER) == ([], [])
        assert check._unavailable(_SAME_INPUTS) == ([], [])

    def test_changed_replay_alone_blocks_dispatch(self):
        replay = "benchmarks/periodic/gpw_spectra.py"
        assert check._unavailable(_CHANGED_REPLAY) == ([replay], [replay])

    def test_one_missing_deck_and_directory(self):
        directory = "tools/cp2k_oracle/inputs/gpw-spectra"
        absent = f"{directory}/absent.inp"
        for path in (absent, directory):
            required = check._REQUIRED.copy()
            _, oid = required.popitem()
            required[path] = oid
            with self.subTest(path=path), patch.object(check, "_REQUIRED", required):
                assert check._unavailable(_PROVIDER) == ([path], [])
