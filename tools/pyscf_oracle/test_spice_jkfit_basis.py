"""Explicit offline JKFIT fixture checks; Python stdlib only, no PySCF.

The compiled-table checks are the four Def2JKFITTable.Spice* units in
tests/cpu/scf/test_density_fitting.cpp. This checks their pins against the
snapshot and checks the frozen later-stage inputs. Never registered with CTest.
"""

import hashlib
import json
from pathlib import Path
import re
import unittest


HERE = Path(__file__).resolve().parent
SOURCE_SHA256 = "8970edf068a6010954535eb2b1ee978900dbea989b20e305c730dabb0298de5a"
ACCEPTANCE = ["H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"]
LEGACY = ["H", "C", "N", "O", "F", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SpiceJKFITBasis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = json.loads((HERE / "pins/spice_jkfit_basis.json").read_text())
        cls.inputs = json.loads((HERE / "inputs/spice_jkfit_basis.json").read_text())

    def test_snapshot_and_script_identity(self):
        source = HERE / "sources/pyscf-2.15.1/def2-universal-jkfit.dat"
        self.assertEqual(digest(source), SOURCE_SHA256)
        self.assertEqual(self.pins["source_sha256"], SOURCE_SHA256)
        self.assertEqual(self.pins["generator_sha256"], digest(HERE / "pin_spice_jkfit_basis.py"))
        self.assertEqual(self.pins["inputs_sha256"], digest(HERE / "inputs/spice_jkfit_basis.json"))
        self.assertEqual(self.inputs["subset_pins_sha256"], digest(HERE / "pins/spice_reference_subset.json"))

    def test_all_raw_rows_match_source_snapshot(self):
        # Read literal rows, independently of both the generator and PySCF.
        # This source is already in ascending l and uses one coefficient column.
        rows = {}
        shell = None
        for line in (HERE / "sources/pyscf-2.15.1/def2-universal-jkfit.dat").read_text().splitlines():
            words = line.split("#", 1)[0].split()
            if not words or words[0] in ("BASIS", "END"):
                continue
            if words[0][0].isalpha():
                sym, angular = words
                element = rows.setdefault(sym, [])
                shell = {"index": len(element), "l": "SPDFGHI".index(angular), "primitives": []}
                element.append(shell)
            else:
                self.assertIsNotNone(shell)
                values = [float(w.replace("D", "e")) for w in words]
                self.assertEqual(len(values), 2)
                shell["primitives"].append(values)
        for element in self.pins["elements"]:
            with self.subTest(element=element["symbol"]):
                self.assertEqual(element["shells"], rows[element["symbol"]])
        self.assertEqual(self.pins["acceptance_elements"], ACCEPTANCE)
        self.assertEqual(self.pins["legacy_elements"], LEGACY)
        self.assertEqual(len(self.pins["elements"]), 16)

    def test_cpp_pins_encode_every_json_row(self):
        text = (HERE / "pins/spice_jkfit_basis.h").read_text()
        expected = {"kElements": [], "kShells": [], "kPrimitives": []}
        for element in self.pins["elements"]:
            expected["kElements"].append([element["z"], len(expected["kShells"]), len(element["shells"])])
            for shell in element["shells"]:
                expected["kShells"].append([shell["index"], shell["l"], len(expected["kPrimitives"]), len(shell["primitives"])])
                expected["kPrimitives"].extend(shell["primitives"])
        for name, want in expected.items():
            block = re.search(rf"{name}\[\] = \{{(.*?)\n\}};", text, re.S)
            self.assertIsNotNone(block)
            actual = [[float(v) for v in row.split(",")]
                      for row in re.findall(r"\{([^{}]+)\}", block.group(1))]
            self.assertEqual(actual, want, name)

    def test_manifest_basis_and_ao_shell_order(self):
        raw = {entry["symbol"]: [[shell["l"], *shell["primitives"]]
                                for shell in entry["shells"]]
               for entry in self.pins["elements"]}
        self.assertEqual(self.inputs["auxiliary_map"], {sym: raw[sym] for sym in ACCEPTANCE})
        self.assertEqual(set(self.inputs["orbital_map"]), set(ACCEPTANCE))
        self.assertEqual(set(self.inputs["ecp_map"]), {"I"})
        self.assertEqual(self.inputs["ecp_map"]["I"][0], 28)
        self.assertEqual(self.inputs["unit"], "Bohr")
        self.assertFalse(self.inputs["cart"])
        covered = set()
        self.assertEqual(len(self.inputs["cases"]), 7)
        for case in self.inputs["cases"]:
            symbols = [sym for sym, _ in case["atoms_bohr"]]
            covered.update(symbols)
            for kind in ("orbital", "auxiliary"):
                order = case[kind + "_order"]
                next_shell = 0
                next_ao = 0
                for atom, sym in enumerate(symbols):
                    for index, shell in enumerate(self.inputs[kind + "_map"][sym]):
                        record = order["shells"][next_shell]
                        self.assertEqual(record, {
                            "shell": next_shell, "atom": atom, "element_shell": index,
                            "l": shell[0], "nprim": len(shell) - 1,
                            "nctr": len(shell[1]) - 1, "ao_start": next_ao,
                            "ao_stop": next_ao + (2 * shell[0] + 1) * (len(shell[1]) - 1),
                        })
                        labels = order["ao_labels"][next_ao:record["ao_stop"]]
                        self.assertTrue(all(label[0] == atom and label[1] == sym for label in labels))
                        next_shell += 1
                        next_ao = record["ao_stop"]
                self.assertEqual(next_shell, len(order["shells"]))
                self.assertEqual(next_ao, order["nao"])
                self.assertEqual(next_ao, len(order["ao_labels"]))
        self.assertEqual(covered, set(ACCEPTANCE))

    def test_manifest_geometries_are_exact_subset_inputs(self):
        subset = json.loads((HERE / "pins/spice_reference_subset.json").read_text())
        selected = {f'{r["source_group"]}/0': r for r in subset["records"]
                    if r["conformer_index"] == 0}
        for case in self.inputs["cases"]:
            record = selected[case["id"]]
            self.assertEqual([xyz for _, xyz in case["atoms_bohr"]],
                             record["spice"]["conformations"]["value"])
            self.assertEqual(case["charge"], record["charge"])
            self.assertEqual(case["spin"], record["spin"])

    def test_manifest_full_erf_and_derivative_lanes(self):
        self.assertEqual([op["omega_bohr_inverse"] for op in self.inputs["operators"]], [0.0, 0.3])
        ints = self.inputs["integrals"]
        self.assertEqual(ints["three_center"]["axes"], ["i", "j", "P"])
        self.assertEqual(ints["metric"]["axes"], ["P", "Q"])
        self.assertEqual([d["intor"] for d in ints["derivatives"]],
                         ["int3c2e_ip1_sph", "int3c2e_ip2_sph", "int2c2e_ip1_sph"])
        self.assertEqual(ints["xyz_order"], ["x", "y", "z"])


if __name__ == "__main__":
    unittest.main()
