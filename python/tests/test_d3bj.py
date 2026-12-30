"""Molecular D3(BJ) through Evaluate, with simple-dftd3 1.7.0 pins.

Atomiverse b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7,
regressions/scf/dispersion/molecular-d3-bj/{pbe,wb97m}.jsonl:
s-dftd3 INPUT.xyz --bj FUNCTIONAL --grad gradient.txt --json result.json --noedisp.
The 22 records retain energy (Ha) and gradient (Ha/Bohr), with xyz_angstrom
converted to Bohr using _ANGSTROM_IN_BOHR. The 404 additional geometries
in tests/cpu/scf/pins/wb97m_d3bj.h use the same ωB97M parameters.
PBE (s6, s8, a1, a2) = (1, 0.7875, 0.4289, 4.4407), ωB97M below.
Both use s9 = 0 and coordination/pair cutoffs of 40/60 Bohr.
"""

import gc
from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from test_scf import _ANGSTROM_IN_BOHR, _HARTREE_IN_EV, _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM

skip_module_unless("ATV_BUILD_HF")

_WB97M = (1.0, 0.3908, 0.5660, 3.1280)


def _cases(table, count):
    # tests/support/reference.h stores lengths for strings and vectors, not fixed XYZ triples.
    values = np.load(Path(__file__).resolve().parents[2] / f"tests/data/reference/{table}.npy")
    assert values.ndim == 1 and values.dtype == np.float64 and values[0] == count
    values = values[1:]
    for _ in range(count):
        size = int(values[0])
        assert values[0] == size and 0 < size < len(values)
        name = "".join(map(chr, values[1 : size + 1].astype(int)))
        values = values[size + 1 :]
        n = int(values[0])
        assert values[0] == n and n > 0
        numbers = values[1 : n + 1].astype(np.uint32)
        values = values[n + 1 :]
        assert values[0] == n
        xyz = values[1 : 3 * n + 1].reshape(n, 3)
        energy = values[3 * n + 1]
        values = values[3 * n + 2 :]
        assert values[0] == n
        gradient = values[1 : 3 * n + 1].reshape(n, 3)
        yield name, (numbers, xyz, energy, gradient)
        values = values[3 * n + 1 :]
    assert values.size == 0


_MOLECULAR = dict(_cases("d3bj_molecular", 22))
assert len(_MOLECULAR) == 22


def _frame(numbers, xyz, units="electron"):
    positions = np.asarray(xyz, dtype=float)
    if units == "metal":
        positions = positions / _ANGSTROM_IN_BOHR
    atoms = dict(zip("xyz", positions.T, strict=True))
    if numbers is not None:
        atoms["atomic_number"] = np.asarray(numbers, dtype=np.uint32)
    return molpy.Frame({"atoms": atoms}, meta={"units_style": units}, box=molpy.Box.cube(200))


def _forces(frame):
    return np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])


@pytest.mark.parametrize(
    "name,case",
    [pytest.param(name, case, id=name) for name, case in _MOLECULAR.items()]
    + [pytest.param(name, case, id=name) for name, case in _cases("wb97m_d3bj", 404)],
)
def test_run_matches_energy_and_negative_gradient(name, case):
    numbers, xyz, energy, gradient = case
    frame = _frame(numbers, xyz)
    params = () if name.startswith("pbe_") else _WB97M
    atv.Evaluate(device="cpu", units="electron").set_evaluator(atv.scf.D3BJ(*params)).run(frame)
    assert frame.meta["energy"] == pytest.approx(energy, abs=1e-10, rel=0)
    forces = _forces(frame)
    np.testing.assert_allclose(forces, -gradient, atol=1e-9, rtol=0)
    if name.endswith(("_atom", "_cut60_outside")):
        assert frame.meta["energy"] == 0
        np.testing.assert_array_equal(forces, 0)
    if name.endswith("_cut60_inside"):
        assert frame.meta["energy"] < 0
        assert forces[0, 0] != 0


@pytest.mark.parametrize("xc", ["pbe", "wb97m"])
def test_run_retains_temporary_and_converts_translated_water(xc):
    numbers, xyz, energy, gradient = _MOLECULAR[f"{xc}_pyscf_water"]
    frame = _frame(numbers, xyz, "metal")
    params = () if xc == "pbe" else _WB97M
    driver = atv.Evaluate(units="metal").set_evaluator(atv.scf.D3BJ(*params))
    gc.collect()
    for shift in (0, 1.25):
        np.asarray(frame["atoms"]["y"])[:] += shift
        driver.run(frame)
        assert frame.meta["energy"] / _HARTREE_IN_EV == pytest.approx(energy, abs=1e-10, rel=0)
        forces = _forces(frame) / _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM
        np.testing.assert_allclose(forces, -gradient, atol=1e-9, rtol=0)
        assert abs(forces[0, 1]) <= 1e-14


def test_run_adds_one_correction_to_rks_on_each_call():
    numbers, xyz, energy, gradient = _MOLECULAR["pbe_pyscf_water"]
    bare = _frame(numbers, xyz, "metal")
    combined = _frame(numbers, xyz, "metal")

    def pbe():
        rks = atv.scf.RKS("STO-3G", "PBE", tol=1e-12)
        rks.set_grid("SG1")
        return atv.Evaluate(units="metal").set_evaluator(rks)

    plain = pbe()
    corrected = pbe().set_evaluator(atv.scf.D3BJ())
    for _ in range(2):
        plain.run(bare)
        corrected.run(combined)
        delta = (combined.meta["energy"] - bare.meta["energy"]) / _HARTREE_IN_EV
        assert delta == pytest.approx(energy, abs=1e-10, rel=0)
        forces = (_forces(combined) - _forces(bare)) / _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM
        np.testing.assert_allclose(forces, -gradient, atol=1e-9, rtol=0)


def test_run_includes_coordination_only_neighbor():
    frame = _frame([6, 6, 6], [[0, 0, 0], [3, 0, 0], [-4, 0, 0]])
    # Only the first two disperse. The third can change their C6 through coordination.
    for cutoff in (5.0, 3.5):
        term = atv.scf.D3BJ(cn_cutoff=cutoff, pair_cutoff=3.5)
        atv.Evaluate(units="electron").set_evaluator(term).run(frame)
        force = _forces(frame)[2, 0]
        if cutoff == 5.0:
            assert abs(force) > 1e-9
        else:
            assert force == 0


def test_constructor_has_read_only_device():
    term = atv.scf.D3BJ()
    assert term.device == "cpu"
    with pytest.raises(AttributeError):
        term.device = "cuda"


@pytest.mark.parametrize("key", ["s6", "s8", "a1", "a2", "cn_cutoff", "pair_cutoff"])
@pytest.mark.parametrize("value", [-1, np.nan, np.inf])
def test_constructor_rejects_negative_or_nonfinite_argument(key, value):
    with pytest.raises(ValueError, match="D3BJ"):
        atv.scf.D3BJ(**{key: value})


@pytest.mark.parametrize("params", [{"cn_cutoff": 0}, {"pair_cutoff": 0}, {"a1": 0, "a2": 0}])
def test_constructor_rejects_zero_cutoff_or_damping_radius(params):
    with pytest.raises(ValueError, match="D3BJ"):
        atv.scf.D3BJ(**params)


@pytest.mark.parametrize("params", [{"a1": 0}, {"a2": 0}])
def test_constructor_accepts_zero_scales_and_one_zero_damping_coefficient(params):
    atv.scf.D3BJ(s6=0, s8=0, **params)


@pytest.mark.parametrize("numbers", [None, [104]])
def test_run_requires_elemental_identity(numbers):
    frame = _frame(numbers, [[0, 0, 0]])
    with pytest.raises((ValueError, RuntimeError), match=r"atomic_number|elemental Z"):
        atv.Evaluate(units="electron").set_evaluator(atv.scf.D3BJ()).run(frame)
