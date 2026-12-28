"""Public PW provider slots in a displaced diamond cell."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp, extension_available

pytestmark = pytest.mark.skipif(not extension_available() or not hasattr(_cpp, "PW"), reason="requires PW")
DATA = Path(__file__).resolve().parents[2] / "tests/data/pw"
# Species and position [bohr]: diamond with its second atom displaced.
SITES = [
    ("Si1", (0, 0, 0)),
    ("Si2", (2.84, 2.39, 2.65)),
    ("Si1", (0, 5.13, 5.13)),
    ("Si2", (5.13, 0, 5.13)),
    ("Si1", (5.13, 5.13, 0)),
    ("Si2", (2.565, 7.695, 7.695)),
    ("Si1", (7.695, 2.565, 7.695)),
    ("Si2", (7.695, 7.695, 2.565)),
]
BOHR = 0.529177210903


def solve(case, reverse=False, collapse=False):
    from atomiverse.pw import PW, UpfPseudopotential

    rows = SITES if case == "original" else SITES[1:] + SITES[:1]
    labels = ["Si1", "Si2"]
    paths = ["Si_f.upf", "Si_no_f.upf"]
    if reverse:
        labels.reverse()
        paths.reverse()
    slots = [labels.index(label) for label, _ in rows]
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box(molpy.core.Cell.matrix((np.eye(3) * 10.26 * BOHR).tolist()))
    atoms = molpy.Block()
    xyz = np.array([site for _, site in rows], dtype=float) * BOHR
    for axis, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, values.copy())
    atoms.insert("atomic_number", np.full(len(rows), 14, dtype=np.uint32))
    atoms.insert("pw_species", np.array(slots, dtype=np.uint64) * (0 if collapse else 1))
    frame["atoms"] = atoms
    pw = PW(
        potentials=[UpfPseudopotential(str(DATA / p)) for p in paths], ecut_ry=26, k_mesh=1, xc="PBE", rounded_pw92=True
    )
    pw.set_grid([36] * 3)
    pw.set_convergence(1e-12)
    pw.set_mixing(0.5)
    pw.set_max_iter(200)
    forces = np.asarray(pw.calc_forces(frame)) * BOHR / 27.211386245988
    assert pw.last_result.converged
    return {
        "energy": pw.last_result.energy_ha,
        "forces": forces.ravel().tolist(),
        "stress": list(pw.calc_stress(frame)),
        "iterations": pw.last_result.iterations,
    }


def test_provider_and_atom_permutations():
    original = solve("original")
    for case, reverse in (("original", True), ("permuted", False)):
        result = solve(case, reverse=reverse)
        expected = original["forces"]
        if case == "permuted":
            expected = expected[3:] + expected[:3]
        assert result["energy"] == pytest.approx(original["energy"], rel=0, abs=1e-5)
        np.testing.assert_allclose(result["stress"], original["stress"], rtol=0, atol=2e-3)
        np.testing.assert_allclose(result["forces"], expected, rtol=0, atol=1e-4)
