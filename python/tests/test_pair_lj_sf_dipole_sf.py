"""Force-shifted permanent dipoles, including torques across the periodic boundary."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, hybrid sphere dipole,
# periodic 12 x 13 x 14, lj/sf/dipole/sf L C, pair_coeff 1 1 eps 1 scale s,
# skin 0.3, run 0, thermo_modify norm no. Each row stores n, eps, L, C, s,
# three (xyz, q, mu) inputs then pe, evdwl, ecoul, vol * p{xx,yy,zz,xy,xz,yz},
# forces and torques in id order. Two-site rows have zero padding.
PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/pair_lj_sf_dipole_sf.npy")
pytestmark = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")


def sites(pin):
    n = int(pin[0])
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.ortho([12.0, 13.0, 14.0])
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    atoms.insert("type_id", np.ones(n, np.uint64))
    atoms.insert("mass", np.ones(n))
    for key, values in zip(("x", "y", "z", "charge", "mux", "muy", "muz"), pin[5:26].reshape(3, 7).T, strict=True):
        atoms.insert(key, values[:n].copy())
    frame["atoms"] = atoms
    return frame


def install(driver, pin):
    eps, lj, coul, scale = pin[1:5]
    pair = atv.potentials.pair
    term = pair.LJSFDipoleSF([pair.LJTypeCoeff(1, 1, eps, 1.0)], lj, coul, scale)
    driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
    driver.set_evaluator(term)
    return driver


def observables(frame):
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    vectors = [np.column_stack([atoms[p + a] for a in "xyz"])[order].ravel() for p in ("f", "tq")]
    meta = frame.meta
    terms = [meta["energy_point_" + k] for k in ("lj", "qq", "qmu", "mumu")]
    return np.r_[meta["energy"], meta["energy_pair"], terms[0], sum(terms[1:]), meta["stress"], *vectors]


@pytest.mark.parametrize("case", range(len(PINS)))
def test_run_matches_periodic_pin(case):
    pin = PINS[case]
    frame = sites(pin)
    install(atv.Evaluate(units="lj"), pin).run(frame)
    size = 3 * int(pin[0])
    expected = np.r_[pin[26], pin[26:35], pin[35 : 35 + size], pin[44 : 44 + size]]
    np.testing.assert_allclose(observables(frame), expected, rtol=1e-8, atol=0)
