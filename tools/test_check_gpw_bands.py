"""Git tree controls for the gpw-si-weighted-integral prerequisite."""

import io
import json
import subprocess
import unittest
from unittest.mock import patch

from tools import check_gpw_bands as check

_DEV = "6ba285679a7f779573897a894008e4f507fb9a99"
_PROVIDER = "76066294d1cb5f8e08d7d8bd44a4463fcf0b45cc"


class CheckGpwBands(unittest.TestCase):
    def test_historical_trees(self):
        self.assertEqual(len(set(check._REQUIRED)), 23)
        missing = check._unavailable(_DEV)
        self.assertEqual(len(missing), 17)
        self.assertIn("regressions/gpw/bands-dos/cp2k.json", missing)
        self.assertEqual(check._unavailable(_PROVIDER), [])

    def test_one_missing_deck_and_directory(self):
        directory = "tools/cp2k_oracle/inputs/gpw-spectra"
        absent = f"{directory}/absent.inp"
        for path in (absent, directory):
            with (
                self.subTest(path=path),
                patch.object(check, "_REQUIRED", (*check._REQUIRED[:-1], path)),
            ):
                self.assertEqual(check._unavailable(_PROVIDER), [path])

    @patch("sys.stdout", new_callable=io.StringIO)
    @patch("subprocess.check_output")
    def test_dispatch_rechecks_local_dev(self, git, output):
        complete = "blob\n" * 23
        git.side_effect = [_DEV, "tree\n" + "blob\n" * 22, _PROVIDER, complete]
        self.assertEqual(check.main(), 1)
        self.assertEqual(check.main(), 0)
        blocked, ready = map(json.loads, output.getvalue().splitlines())
        self.assertEqual(blocked["waits_for"], ["gpw-bands"])
        self.assertEqual(ready["waits_for"], [])
        for offset, commit in ((0, _DEV), (2, _PROVIDER)):
            resolve, batch = git.call_args_list[offset : offset + 2]
            self.assertEqual(
                resolve.args[0],
                ["git", "rev-parse", "--verify", "refs/heads/dev^{commit}"],
            )
            self.assertEqual(
                batch.kwargs["input"].splitlines(),
                [f"{commit}:{path}" for path in check._REQUIRED],
            )

    @patch("sys.stderr", new_callable=io.StringIO)
    @patch("subprocess.check_output")
    def test_inspection_errors(self, git, stderr):
        for result in (
            "blob\n" * 22,
            "blob\n" * 24,
            "bad\n" * 23,
            subprocess.CalledProcessError(1, "git"),
        ):
            with self.subTest(result=result):
                git.side_effect = [_DEV, result]
                self.assertEqual(check.main(), 2)
        self.assertIn("Cannot inspect local dev", stderr.getvalue())
