"""Replay archived AmberTools GAS labels and charges against Evaluate and the graph API."""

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
from tools.gasteiger_oracle.pin import mol2_atoms


def check(name, device="cpu"):
    directory = Path(__file__).parent / name
    pin = json.loads((directory / "pin.json").read_text())
    case = CANONICAL["systems"][name]
    assert case["input_mol2"] == (directory / "input.mol2").read_text()
    assert case["charge"] == pin["net_charge"]
    identities = [(atom["id"], atom["name"]) for atom in pin["atoms"]]
    for filename in ("input.mol2", "gas.mol2"):
        assert [(int(row[0]), row[1]) for row in mol2_atoms(directory / filename)] == identities
    mol = _graph(mp, case)
    typed = AtdTypifier(parameter_set="gas", bond_orders=BondOrderSource.Connectivity).typify(mol)
    labels = typed.to_frame()["atoms"]["type"]
    np.testing.assert_array_equal(labels, [atom["gas"] for atom in pin["atoms"]])
    model = atv.GasteigerCharges(charge=case["charge"], device=device)
    frame = mol.to_frame()
    atv.Evaluate(device=device).set_evaluator(model).run(frame)
    q = np.asarray(frame["atoms"]["charge"])
    graph_q = model.assign(mol)
    reference = np.array([float(atom["charge_e"]) for atom in pin["atoms"]])
    np.testing.assert_allclose(q, reference, atol=5e-7, rtol=0)
    np.testing.assert_allclose(graph_q, reference, atol=5e-7, rtol=0)
    np.testing.assert_allclose(q, graph_q, atol=0, rtol=1e-9)
    graph_error = abs(math.fsum(graph_q) - case["charge"])
    assert graph_error <= 1e-10
    parity = {}
    if device == "cuda":
        cpu = atv.GasteigerCharges(charge=case["charge"]).assign(mol)
        cpu_frame = mol.to_frame()
        atv.Evaluate().set_evaluator(atv.GasteigerCharges(charge=case["charge"])).run(cpu_frame)
        for route, actual, baseline in (
            ("assign", graph_q, cpu),
            ("evaluate", q, np.asarray(cpu_frame["atoms"]["charge"])),
        ):
            np.testing.assert_allclose(actual, baseline, atol=0, rtol=1e-9)
            # Exact zeros were checked above and contribute zero relative error.
            nz = baseline != 0
            relative = abs((actual[nz] - baseline[nz]) / baseline[nz])
            parity[f"{route}_max_relative_to_cpu"] = float(relative.max(initial=0))
    error = abs(math.fsum(q) - case["charge"])
    assert error <= 1e-10
    print(json.dumps({
        "case": name, "device": device, "ambertools": pin["version"], "build": pin["build"],
        "atoms": len(q), "max_error_e": max(abs(q - reference)), "net_error_e": error,
        "graph_difference_e": max(abs(q - graph_q)),
        "graph_net_error_e": graph_error, "graph_max_error_e": max(abs(graph_q - reference)),
        **parity,
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    for name in CASES:
        check(name, "cuda" if args.cuda else "cpu")
