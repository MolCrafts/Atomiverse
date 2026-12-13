import importlib.util
import unittest
from pathlib import Path


path = Path(__file__).resolve().parents[2] / "regressions/pw/nc-upf-kb-force/check.py"
spec = importlib.util.spec_from_file_location("kb_check", path)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


class Check(unittest.TestCase):
    def setUp(self):
        self.record = {"energy": -1, "forces": [0.0] * 6, "stress": [0.0] * 6,
                       "kb": [0.01] * 6, "without_kb": [-0.01] * 6}

    def test_compare_accepts_complete_breakdown(self):
        self.assertTrue(checker.compare(self.record, self.record)["passed"])

    def test_compare_rejects_one_weak_omission_or_inconsistent_sum(self):
        for index in range(6):
            with self.subTest(index=index):
                weak = {key: list(value) if isinstance(value, list) else value
                        for key, value in self.record.items()}
                weak["kb"][index] = 1e-4
                weak["without_kb"][index] = -1e-4
                self.assertFalse(checker.compare(weak, weak)["passed"])
                weak["without_kb"][index] = -0.01
                self.assertFalse(checker.compare(weak, weak)["passed"])
        with self.assertRaises(ValueError):
            checker.compare(dict(self.record, without_kb=[float("nan")] * 6), self.record)
