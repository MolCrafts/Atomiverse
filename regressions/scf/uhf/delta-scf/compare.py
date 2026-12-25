"""Compare delta-scf.cpp stdout with archived PySCF STO-3G pins."""

import json
from pathlib import Path
import sys

import numpy as np


def align_n2(density, reference):
    # A single rotation around the bond must explain both spins on both N atoms.
    transverse = [2, 3]
    block = np.ix_(transverse, transverse)
    _, actual = np.linalg.eigh(density[0][block])
    _, pinned = np.linalg.eigh(reference[0][block])
    rotation = np.eye(10)
    rotation[block] = rotation[np.ix_([7, 8], [7, 8])] = pinned @ actual.T
    return rotation @ density @ rotation.T


cases = {"6": "n2", "4": "water", "3": "water3"}
pending = {(i, style) for i in cases for style in ("mom", "imom")}
for line in sys.stdin:
    if not line.startswith("delta "):
        continue
    _, i, style, *values = line.split()
    pending.remove((i, style))
    pin = Path(__file__).with_name(f"{cases[i]}-{style}.json")
    ref = json.loads(pin.read_text())
    data = np.asarray(values, dtype=float)
    if not np.isfinite(data).all() or not ref["converged"] or not ref["ground_converged"]:
        raise ValueError(pin)
    ground, excited, gap, frame, electronic, spin, iterations = data[:7]
    energies = np.abs(data[:2] - [ref["e_ground_ha"], ref["e_excited_ha"]])
    gap_error = abs(gap - ref["delta_e_ev"])
    n = ref["nmo"]
    spins = data[7:].reshape(2, n + n * n)
    masks = spins[:, :n]
    density = spins[:, n:].reshape(2, n, n)
    reference = np.array(ref["density"])
    if i == "6":
        density = align_n2(density, reference)
    errors = np.linalg.norm(density - reference, axis=(1, 2)) / np.linalg.norm(
        reference, axis=(1, 2)
    )
    print(pin.name, "PySCF", ref["pyscf"], "Ha", energies, "eV", gap_error,
          "relative density errors", errors)
    np.testing.assert_array_equal(masks, ref["mo_occ"])
    np.testing.assert_array_equal(masks.sum(axis=1), [ref["nocc"]] * 2)
    np.testing.assert_allclose([frame, electronic], excited * 27.211386245988,
                               rtol=1e-12, atol=0)
    if (energies.max() > 1e-8 or gap_error > 1e-4 or errors.max() > 1e-6
            or abs(spin - ref["s2"]) > 1e-6 or iterations < 1):
        raise ValueError(pin)
if pending:
    raise ValueError(f"Missing cases {pending}")
