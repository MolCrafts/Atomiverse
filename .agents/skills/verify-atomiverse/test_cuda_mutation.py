"""Offline unit checks for the verification helper, outside product CTest."""

import tempfile
import unittest
from pathlib import Path

import cuda_mutation as replay


class MutationTests(unittest.TestCase):
    def test_selectors_are_unique_before_any_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for name, edits in replay.EDITS.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("\n".join(old for old, _ in edits))
            header = (root / replay.HEADER).read_text()
            fixture = root / replay.TEST
            original = fixture.read_text()
            for count in (0, 2):
                fixture.write_text(original * count)
                with self.assertRaisesRegex(ValueError, "expected one"):
                    replay.mutate(root)
                self.assertEqual(header, (root / replay.HEADER).read_text())
            fixture.write_text(original)
            replay.mutate(root)
            for name, edits in replay.EDITS.items():
                self.assertEqual(
                    (root / name).read_text(), "\n".join(new for _, new in edits)
                )

    def test_build_failures_are_not_negative_controls(self):
        for edge, stage in (
            ("broken.cu.o", "compile"),
            (replay.RESOLVE, "device-link"),
            (replay.LIB, "archive"),
            (replay.EXE, "host-link"),
        ):
            self.assertEqual(replay.failure_stage(f"FAILED: {edge} \nerror"), stage)

    def test_substitution_requires_same_graph_and_each_new_object_once(self):
        before = {"graph": "g", "sha256": {"a.o": "a", "b.o": "b"}}
        after = {"graph": "g", "sha256": {"a.o": "A", "b.o": "B"}}
        log = "1\t2\t3\ta.o\t4\n1\t2\t3\tb.o\t4\n"
        replay.verify_rebuild(before, after, log)
        for invalid in (
            log.splitlines(keepends=True)[0],
            log * 2,
            log + "1\t2\t3\tbroken.o\t4\n",
        ):
            with self.assertRaises(ValueError):
                replay.verify_rebuild(before, after, invalid)
        for invalid in (before, dict(after, graph="injected")):
            with self.assertRaises(ValueError):
                replay.verify_rebuild(before, invalid, log)

    def test_only_completed_pinned_failures_count(self):
        suites = {}
        report = {
            "tests": 6,
            "failures": 0,
            "disabled": 0,
            "errors": 0,
            "testsuites": [],
        }
        for name in replay.PIN:
            suite, case = name.split(".")
            suites.setdefault(suite, []).append(
                {
                    "name": case,
                    "classname": suite,
                    "status": "RUN",
                    "result": "COMPLETED",
                }
            )
        for suite, cases in suites.items():
            report["testsuites"].append({"name": suite, "testsuite": cases})
        replay.validate(report, False)
        with self.assertRaises(ValueError):
            replay.validate(report, True)
        report["failures"] = report["tests"]
        for suite, cases in suites.items():
            for case in cases:
                pin = replay.PIN[suite + "." + case["name"]]
                case["failures"] = [
                    {"failure": f"{replay.TEST}:{line}\n{expr}"}
                    for line, expr in pin.items()
                ]
        topology = suites["WilsonLayout"][0]
        topology["failures"] *= 4
        replay.validate(report, True)
        for change in (
            {"result": "SKIPPED"},
            {"status": "NOTRUN"},
            {"name": "Unexpected"},
            {"failures": []},
            {"failures": [{"failure": f"{replay.TEST}:232\ncudaError"}]},
            {"failures": [*topology["failures"], {"failure": "driver failed"}]},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                suites["WilsonLayout"][0] = topology | change
                replay.validate(report, True)
