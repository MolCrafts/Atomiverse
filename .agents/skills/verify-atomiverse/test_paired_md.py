"""Verification-only checks. Run directly on testbox with Python -B."""

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import paired_md as md


class Schedule(unittest.TestCase):
    def setUp(self):
        self.plan = md.schedule("pme")
        self.rows = [
            {
                "case": case,
                "rep": rep,
                "engine": engine,
                "steps": steps,
                "settings": md.settings(case, engine),
                "start": i * 150,
                "end": i * 150 + 130,
                "seconds": 100,
                "pe": -1,
                "exit": 0,
                "version": 20250722 if engine != "cpu" else "cpu",
            }
            for i, (case, rep, engine, steps) in enumerate(self.plan)
        ]

    def test_order(self):
        self.assertEqual(
            self.plan,
            [("pme", i, m, 5) for i in range(6) for m in ("cpu", "overlay", "native")],
        )
        self.assertEqual(
            md.schedule("harmonic"),
            [
                (c, i, m, 40)
                for c in ("zero", "mixed", "positive")
                for i in range(1, 6)
                for m in ("cpu", "oracle")
            ],
        )
        md.validate(self.plan, self.rows)

    def test_incomplete_duplicate_reversed(self):
        rows = self.rows
        for bad in (rows[:-1], rows + [rows[-1]], [rows[1], rows[0], *rows[2:]]):
            with self.assertRaises(ValueError):
                md.validate(self.plan, bad)

    def test_reject_invalid_trial(self):
        target = self.rows[4]
        for field, value in (
            ("exit", 1),
            ("start", self.rows[3]["end"] - 0.5),
            ("end", float("inf")),
            ("steps", 100),
            ("case", "zero"),
            ("rep", 2),
            ("version", 0),
            ("seconds", 0),
            ("seconds", float("nan")),
            ("seconds", float("inf")),
            ("pe", float("nan")),
            ("settings", dict(target["settings"], dt=0.001)),
            ("settings", dict(target["settings"], threads=2)),
        ):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                md.validate(
                    self.plan,
                    [*self.rows[:4], dict(target, **{field: value}), *self.rows[5:]],
                )

    def test_missing_prerequisites(self):
        for stage in ("generate", "qualify"):
            with self.assertRaisesRegex(ValueError, "prerequisites"):
                md.check_prerequisites(stage, [])

    def test_harmonic_settings(self):
        for case in ("zero", "mixed", "positive"):
            actual = md.harmonic_bulk.settings(case)
            self.assertEqual(actual, md.settings(case, "cpu"))
            row = dict(
                self.rows[0], case=case, settings=dict(actual, dt=0.1), warm=1, ebond=1
            )
            with self.assertRaisesRegex(ValueError, "settings"):
                md.validate([(case, 0, "cpu", 5)], [row])

    def test_diagnostic_overlap(self):
        self.rows[3]["start"] = self.rows[2]["end"] - 1
        with self.assertRaisesRegex(ValueError, "overlap"):
            md.validate(self.plan, self.rows)

    def test_historical_projection(self):
        # 30 s overhead plus 20 times the 100 s loop, for each of ten children.
        warm = self.rows[:3]
        historical = [
            ("pme", rep, engine, 100)
            for rep in range(1, 6)
            for engine in ("cpu", "overlay")
        ]
        with self.assertRaisesRegex(ValueError, "budget: projected_s=20315"):
            md.budget(warm, historical, 7200)
        md.budget(warm, self.plan[3:], 7200)
        with self.assertRaisesRegex(ValueError, "budget"):
            md.budget(warm, self.plan[3:], 15 * 130 + md.RESERVE)
        with self.assertRaises(ValueError):
            md.budget([], [], float("nan"))


class Isolation(unittest.TestCase):
    def test_stale_import(self):
        with self.assertRaisesRegex(ValueError, "stale"):
            md.origin(md, Path(md.__file__).parent / "old")

    def test_wait_and_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            last = 0
            for name in ("cpu", "oracle"):
                folder = Path(tmp) / name
                folder.mkdir()
                (folder / "participant.py").write_text(f"name={name!r}")
                code = "import json,time,participant; time.sleep(.02); print(json.dumps(dict(name=participant.name)))"
                interval, result = md.child(
                    [sys.executable, "-B", "-s", "-c", code],
                    dict(os.environ, PYTHONPATH=str(folder)),
                    tmp,
                    time.monotonic() + 30,
                )
                self.assertEqual(result, [{"name": name}])
                self.assertGreaterEqual(interval["start"], last)
                self.assertGreaterEqual(interval["wall_s"], 0.02)
                last = interval["end"]

    def test_verbose_success_keeps_every_record(self):
        code = (
            "import json\n"
            "for k in range(8): print(json.dumps(dict(check=k))); print('log'*3200)"
        )
        with tempfile.TemporaryDirectory() as tmp:
            _, records = md.child(
                [sys.executable, "-B", "-c", code],
                os.environ,
                tmp,
                time.monotonic() + 60,
            )
        self.assertEqual(records, [{"check": k} for k in range(8)])

    def test_timeout_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = [sys.executable, "-B", "-c"]
            with self.assertRaisesRegex(ValueError, "exit 7"):
                md.child(
                    argv + ["raise SystemExit(7)"],
                    os.environ,
                    tmp,
                    time.monotonic() + 30,
                )
            with self.assertRaises(subprocess.TimeoutExpired):
                md.child(
                    argv + ["import os,time; os.fork(); time.sleep(10)"],
                    os.environ,
                    tmp,
                    time.monotonic() + md.RESERVE + 0.2,
                )


if __name__ == "__main__":
    unittest.main()
