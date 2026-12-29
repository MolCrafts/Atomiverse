"""Git tree controls for the gpw-si-weighted-integral prerequisite."""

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
_SAME_INPUTS = "70af2384adc818517cb9756cbe33dc5c0d5cf853"
_CHANGED_REPLAY = "ab89e7ad192964534aeed1a0bebd92a9f0f2c13a"
# Recorded with git ls-tree -r --full-tree for each commit above.
_DEV_BLOBS = {
    "tools/cp2k_oracle/inputs/gpw-bands-si.inp": "417d467b431c7edff28d588b81deb36d216944ce",
    "tools/cp2k_oracle/inputs/gpw-bands-uks/si_uks_bands.inp": "9bf49a4a14ba87af18a8ca73cd2d69a736cccb66",
    "tools/cp2k_oracle/inputs/gpw-bands-metallic/na_bcc_smear_bands.inp": "ba05f8664fcde1a5d532b76b48e8902c73042cfa",
    "tools/cp2k_oracle/inputs/gpw-dos-si/si_gpw_dos.inp": "f200c88456fb6293f3ad4b87975d86742f5eed24",
    "tools/cp2k_oracle/inputs/gpw-dos-uks/si_gpw_dos_uks.inp": "c9888e81a56052935362b574d703efcf7fdb84a3",
    "tools/cp2k_oracle/inputs/gpw-dos-metallic/na_bcc_fd_dos.inp": "d3f207f101cceafdfca1997e95122660de603d78",
}
_REPLAY = "benchmarks/periodic/gpw_spectra.py"
_BLOBS = {
    _REPLAY: "b6c6b242c3d27540a8313c4f2b42d8dbdddf1d80",
    "tools/cp2k_oracle/pin_gpw_bands_dos.py": "62dc3d9972ad83e82c7400950421a85dd872f7ce",
    "regressions/gpw/bands-dos/cp2k.json": "5768d639ff4fed96337980d24c8e122534a56308",
    **_DEV_BLOBS,
    "tools/cp2k_oracle/inputs/gpw-spectra/na-fine-mesh.inp": "12cbf9b356db43ed329595912fd21309920ab562",
    "tools/cp2k_oracle/inputs/gpw-spectra/na-fine-path.inp": "255a80badc30e3ea2397c8293c7bbc1ed9d4838f",
    "tools/cp2k_oracle/inputs/gpw-spectra/na-mesh.inp": "3b3e600c62ab5026d1b7146ff23867d2a17dd3a7",
    "tools/cp2k_oracle/inputs/gpw-spectra/na-path.inp": "ede99fe57ffcaf244c60b5b36cc387eb035fa734",
    "tools/cp2k_oracle/inputs/gpw-spectra/na-tight-long-path.inp": "4e0670164395213ca8a9f84a32504eee083e7d9a",
    "tools/cp2k_oracle/inputs/gpw-spectra/na-tight-mesh.inp": "4a7d748940e7547760dc40d45dda3ad2c606e56e",
    "tools/cp2k_oracle/inputs/gpw-spectra/na-tight-path.inp": "ac6e66059eba17084e25f87903d0d4d736997651",
    "tools/cp2k_oracle/inputs/gpw-spectra/si-changed.inp": "f9d79aabcd036b7749e49378678fc2a85b6ddacb",
    "tools/cp2k_oracle/inputs/gpw-spectra/si-mesh.inp": "53ba336cedee152475e0dc2f8ec5e7172609b57d",
    "tools/cp2k_oracle/inputs/gpw-spectra/si-moderate.inp": "f2da2c76dc88146f680dd8daa84a5faef5c8a703",
    "tools/cp2k_oracle/inputs/gpw-spectra/si-path.inp": "0aee11755b86b1a2ec376d082ad58d7ce551bcb8",
    "tools/cp2k_oracle/inputs/gpw-spectra/si-weighted.inp": "02f0b4899bb8dd25a0188780d66b2e80f880986e",
    "tools/cp2k_oracle/inputs/gpw-spectra/uks-mesh.inp": "1b1405a0b609c0261a77423dd9c11ad7c00c2d7e",
    "tools/cp2k_oracle/inputs/gpw-spectra/uks-path.inp": "349edf9b3f8cd6c53e36d0e0eefdec4574e8f3a9",
}
_TREES = {
    _DEV: _DEV_BLOBS,
    _PROVIDER: _BLOBS,
    _SAME_INPUTS: _BLOBS,
    _CHANGED_REPLAY: _BLOBS | {_REPLAY: "adaeefa7fab62da8233bb54df84a446a585ad617"},
}
_COMPLETE = [f"blob {oid}\n" for oid in _BLOBS.values()]


class CheckGpwBands(unittest.TestCase):
    @patch("subprocess.check_output")
    def test_historical_trees(self, git):
        assert len(check._REQUIRED) == 23
        missing = [path for path in _BLOBS if path not in _DEV_BLOBS]
        assert len(missing) == 17
        assert "regressions/gpw/bands-dos/cp2k.json" in missing
        git.return_value = "".join(
            f"blob {_DEV_BLOBS[path]}\n" if path in _DEV_BLOBS else f"{_DEV}:{path} missing\n" for path in _BLOBS
        )
        assert check._unavailable(_DEV) == (missing, [])
        git.return_value = "".join(_COMPLETE)
        assert check._unavailable(_PROVIDER) == ([], [])
        assert check._unavailable(_SAME_INPUTS) == ([], [])

    @patch("subprocess.check_output")
    def test_changed_replay_alone_blocks_dispatch(self, git):
        git.return_value = "".join(f"blob {oid}\n" for oid in _TREES[_CHANGED_REPLAY].values())
        assert check._unavailable(_CHANGED_REPLAY) == ([_REPLAY], [_REPLAY])

    @patch("subprocess.check_output")
    def test_one_missing_deck_and_directory(self, git):
        directory = "tools/cp2k_oracle/inputs/gpw-spectra"
        absent = f"{directory}/absent.inp"
        for path, reply in (
            (absent, f"{_PROVIDER}:{absent} missing\n"),
            (directory, "tree 92469546a61229cce3064e582fd915697b897f89\n"),
        ):
            required = check._REQUIRED.copy()
            _, oid = required.popitem()
            required[path] = oid
            with self.subTest(path=path), patch.object(check, "_REQUIRED", required):
                git.return_value = "".join(_COMPLETE[:-1]) + reply
                assert check._unavailable(_PROVIDER) == ([path], [])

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
            assert batch.kwargs["input"].splitlines() == [f"{commit}:{path}" for path in _BLOBS]

    @patch("sys.stdout", new_callable=io.StringIO)
    @patch("subprocess.check_output")
    def test_changed_deck_with_and_without_missing_input(self, git, output):
        deck = "tools/cp2k_oracle/inputs/gpw-spectra/si-weighted.inp"
        reference = "regressions/gpw/bands-dos/cp2k.json"
        replies = dict(zip(_BLOBS, _COMPLETE, strict=True))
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


if __name__ == "__main__":
    # Full-history check, separate from unit test discovery.
    assert check._REQUIRED == _BLOBS
    for commit, expected in _TREES.items():
        listing = subprocess.check_output(
            [
                "git",
                "ls-tree",
                "-r",
                "--full-tree",
                "--format=%(objecttype) %(objectname) %(path)",
                commit,
                "--",
                *_BLOBS,
            ],
            text=True,
        )
        assert set(listing.splitlines()) == {f"blob {oid} {path}" for path, oid in expected.items()}, commit
