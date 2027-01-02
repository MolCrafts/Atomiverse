"""Test the GPW bands check without requiring repository history."""

import io
import json
import subprocess
import unittest
from unittest.mock import patch

from tools import check_gpw_bands as check

if not __debug__:
    raise RuntimeError("Run the GPW bands controls with Python assertions enabled")

_DEV = "6ba285679a7f779573897a894008e4f507fb9a99"
_PROVIDER = "76066294d1cb5f8e08d7d8bd44a4463fcf0b45cc"
_COMPLETE = [f"blob {oid}\n" for oid in check._REQUIRED.values()]


class CheckGpwBands(unittest.TestCase):
    @patch("sys.stdout", new_callable=io.StringIO)
    @patch("subprocess.check_output")
    def test_dispatch_rechecks_local_dev(self, git, output):
        complete = "".join(_COMPLETE)
        git.side_effect = [_DEV, complete.replace("blob", "tree", 1), _PROVIDER, complete]
        assert check.main() == 1
        assert check.main() == 0
        blocked, ready = map(json.loads, output.getvalue().splitlines())
        assert blocked["waits_for"] == ["gpw-bands"]
        assert ready["waits_for"] == []
        assert ready["unavailable"] == []
        assert ready["changed"] == []
        assert git.call_count == 4
        for offset, commit in ((0, _DEV), (2, _PROVIDER)):
            resolve, batch = git.call_args_list[offset : offset + 2]
            assert resolve.args[0] == ["git", "rev-parse", "--verify", "refs/heads/dev^{commit}"]
            assert batch.args[0] == ["git", "cat-file", "--batch-check=%(objecttype) %(objectname)"]
            assert batch.kwargs["input"].splitlines() == [f"{commit}:{path}" for path in check._REQUIRED]

    @patch("sys.stdout", new_callable=io.StringIO)
    @patch("subprocess.check_output")
    def test_changed_deck_with_and_without_missing_input(self, git, output):
        deck = "tools/cp2k_oracle/inputs/gpw-spectra/si-weighted.inp"
        reference = "regressions/gpw/bands-dos/cp2k.json"
        replies = dict(zip(check._REQUIRED, _COMPLETE, strict=True))
        replies[deck] = replies["tools/cp2k_oracle/inputs/gpw-spectra/si-path.inp"]
        for unavailable in ([deck], [reference, deck]):
            with self.subTest(unavailable=unavailable):
                if reference in unavailable:
                    replies[reference] = f"{_DEV}:{reference} missing\n"
                git.side_effect = [_DEV, "".join(replies.values())]
                assert check.main() == 1
                assert json.loads(output.getvalue().splitlines()[-1]) == {
                    "commit": _DEV,
                    "waits_for": ["gpw-bands"],
                    "unavailable": unavailable,
                    "changed": [deck],
                }

    @patch("sys.stderr", new_callable=io.StringIO)
    @patch("subprocess.check_output")
    def test_inspection_errors(self, git, stderr):
        rest = "".join(_COMPLETE[1:])
        for result in (
            rest,
            "".join(_COMPLETE) + _COMPLETE[0],
            "bad\n" * 23,
            f"bad {_DEV}\n" + rest,
            "blob\n" + rest,
            f"blob {_DEV[:-1]}\n" + rest,
            f"blob {_DEV}0\n" + rest,
            f"tree z{_DEV[1:]}\n" + rest,
            f"blob {_DEV} extra\n" + rest,
            f"{_DEV}:wrong-path missing\n" + rest,
            "".join(_COMPLETE).rstrip(),
            subprocess.CalledProcessError(1, "git"),
        ):
            with self.subTest(result=result):
                git.side_effect = [_DEV, result]
                assert check.main() == 2
        assert "Cannot inspect local dev" in stderr.getvalue()

    @patch("sys.stderr", new_callable=io.StringIO)
    @patch("subprocess.check_output")
    def test_malformed_commit_stops_before_batch(self, git, stderr):
        git.return_value = f"{_DEV}\n{_PROVIDER}\n"
        assert check.main() == 2
        git.assert_called_once()
        assert "Cannot inspect local dev" in stderr.getvalue()
