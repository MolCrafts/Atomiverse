"""Public PW provider slots in a displaced silicon pair."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp, extension_available

pytestmark = pytest.mark.skipif(not extension_available() or not hasattr(_cpp, "PW"), reason="requires PW")
DATA = Path(__file__).resolve().parents[2] / "tests/data/pw"
BOHR = 0.529177210903


def solve(paths, slots):
    from atomiverse.pw import PW, UpfPseudopotential

    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box(molpy.core.Cell.matrix(((1 - np.eye(3)) * 5.13 * BOHR).tolist()))
    atoms = molpy.Block()
    # Diamond with its second atom displaced [bohr].
    for axis, values in zip("xyz", ([0, 2.84], [0, 2.39], [0, 2.65]), strict=True):
        atoms.insert(axis, np.array(values) * BOHR)
    atoms.insert("atomic_number", np.full(2, 14, dtype=np.uint32))
    atoms.insert("pw_species", np.array(slots, dtype=np.uint64))
    frame["atoms"] = atoms
    pw = PW(potentials=[UpfPseudopotential(str(DATA / p)) for p in paths], ecut_ry=8, xc="PBE", rounded_pw92=True)
    pw.set_convergence(1e-10)
    pw.calc_energy(frame)
    assert pw.last_result.converged
    return pw.last_result.energy_ha


def test_species_column_selects_provider():
    paths = ["Si_f.upf", "Si_no_f.upf"]
    first, second, mixed = (solve(paths, slots) for slots in ([0, 0], [1, 1], [0, 1]))
    assert min(abs(first - second), abs(mixed - first), abs(mixed - second)) > 1e-5
    # The same assignment through the opposite provider order.
    assert solve(paths[::-1], [1, 1]) == pytest.approx(first, rel=0, abs=1e-8)
