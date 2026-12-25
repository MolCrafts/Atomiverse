"""Replay archived AmberTools GAS labels and charges against the public graph API."""

import argparse
import json
import math
from pathlib import Path

import atomiverse as atv
import molpy as mp
import numpy as np
from molpy.ff.typifier import AtdTypifier
from molpy.perceive import BondOrderSource

from benchmarks.forcefield.bench_gaff import CANONICAL, _graph
from benchmarks.forcefield.bench_gasteiger import CASES


def check(name, device="cpu"):
    directory = Path(__file__).parent / name
    pin = json.loads((directory / "pin.json").read_text())
    case = CANONICAL["systems"][name]
    assert case["input_mol2"] == (directory / "input.mol2").read_text()
    assert case["charge"] == pin["net_charge"]
    mol = _graph(mp, case)
    typed = AtdTypifier(parameter_set="gas", bond_orders=BondOrderSource.Connectivity).typify(mol)
    labels = typed.to_frame()["atoms"]["type"]
    np.testing.assert_array_equal(labels, [atom["gas"] for atom in pin["atoms"]])
    q = atv.GasteigerCharges(charge=case["charge"], device=device).assign(mol)
    reference = np.array([float(atom["charge_e"]) for atom in pin["atoms"]])
    np.testing.assert_allclose(q, reference, atol=5e-7, rtol=0)
    if device == "cuda":
        cpu = atv.GasteigerCharges(charge=case["charge"]).assign(mol)
        np.testing.assert_allclose(q, cpu, atol=0, rtol=1e-9)
    error = abs(math.fsum(q) - case["charge"])
    assert error <= 1e-10
    print(json.dumps(dict(case=name, device=device, ambertools=pin["version"], build=pin["build"],
                          atoms=len(q), max_error_e=max(abs(q - reference)), net_error_e=error)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    for name in CASES:
        check(name, "cuda" if args.cuda else "cpu")
