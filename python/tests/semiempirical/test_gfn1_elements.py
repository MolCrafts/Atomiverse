"""GFN1-xTB element coverage."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _semiempirical import _gfn_frame

# xtb 6.8.0 (103e542), neutral singlets, XYZ in Å in the data file.
# --gfn 1 --grad --chrg 0 --uhf 0 --etemp 300 --acc 0.0001 --iterations 500 --norestart --json
# xtbout.json total energy (Eh), partial charges, fractional occupation and
# gradient file (-Eh/Bohr), converted with 27.211386245988 eV/Eh and 1.8897261245650618 Bohr/Å.
_GFN1_PS = [json.loads(line) for line in (Path(__file__).parents[1] / "data/gfn1_ps.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("pin", _GFN1_PS, ids=lambda p: p["case"])
def test_gfn1_phosphorus_sulfur(pin):
    frame = _gfn_frame(pin["Z"], np.array(pin["xyz_A"]))
    method = atv.semiempirical.GFN1(0, 1, 300, device="cpu")
    method.set_convergence(2e-9)  # maximum shell error vs 2e-9 e RMS in the reference
    method.set_max_iter(500)
    result = method.calc_energy(frame)
    assert result.converged
    assert result.energy_ha * 27.211386245988 == pytest.approx(pin["energy_eV"], abs=1e-5, rel=0)
    forces = method.calc_forces(frame)
    np.testing.assert_allclose(forces, pin["forces_eV_A"], atol=1e-4, rtol=0)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    assert method.last_scc_residual() < 2e-9
    assert method.last_energy() == pytest.approx(pin["energy_eV"], abs=1e-5, rel=0)
    assert frame.meta["energy"] == method.last_energy()
    np.testing.assert_allclose(method.last_charges(), pin["charges"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(frame["atoms"]["charge"], pin["charges"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(method.last_occupations(), pin["occupations"], atol=1e-6, rtol=0)
    assert method.last_electron_count() == pytest.approx(sum(pin["occupations"]), abs=1e-9, rel=0)


# xtb 6.8.0 (103e542), neutral singlets at 300 K. Each row gives the command and XYZ in Å.
# xtbout.json total energy in Eh, partial charges in e, orbital energies in eV and fractional
# occupation. Negate the gradient and convert with 27.211386245988 eV/Eh and 1.8897261245650618 Bohr/Å.
_GFN1_F_CL = [
    json.loads(line) for line in (Path(__file__).parents[1] / "data/gfn1_f_cl.jsonl").read_text().splitlines()
]


@pytest.mark.parametrize("pin", _GFN1_F_CL, ids=lambda p: p["case"])
def test_gfn1_fluorine_chlorine(pin):
    electrons, orbitals = {"HF": (8, 6), "CH3Cl": (14, 19), "CH2FCl": (20, 21)}[pin["case"]]
    frame = _gfn_frame(pin["Z"], np.array(pin["xyz_A"]))
    method = atv.semiempirical.GFN1(0, 1, 300, device="cpu")
    method.set_convergence(2e-9)
    method.set_max_iter(500)
    result = method.calc_energy(frame)
    assert result.converged
    assert result.energy_ha * 27.211386245988 == pytest.approx(pin["energy_eV"], abs=1e-4, rel=0)
    assert frame.meta["energy"] == method.last_energy()
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())

    forces = method.calc_forces(frame)
    assert method.last_scc_residual() < 2e-9
    assert method.last_energy() == pytest.approx(pin["energy_eV"], abs=1e-4, rel=0)
    assert frame.meta["energy"] == method.last_energy()
    charges = method.last_charges()
    occupations = method.last_occupations()
    n = len(pin["Z"])
    for actual, key, shape, tolerance in (
        (forces, "forces_eV_A", (n, 3), 1e-3),
        (charges, "charges", (n,), 1e-4),
        (method.last_orbital_energies(), "orbital_energies_eV", (orbitals,), 1e-4),
        (occupations, "occupations", (orbitals,), 1e-6),
    ):
        assert actual.shape == shape
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, pin[key], atol=tolerance, rtol=0)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    np.testing.assert_array_equal(frame["atoms"]["charge"], charges)
    assert charges.sum() == pytest.approx(0, abs=1e-9)
    assert occupations.sum() == pytest.approx(electrons, abs=1e-9, rel=0)
    assert method.last_electron_count() == pytest.approx(electrons, abs=1e-9, rel=0)


def test_gfn1_unsupported_species():
    frame = _gfn_frame([15, 16, 35], np.arange(9, dtype=float).reshape(-1, 3))
    with pytest.raises(RuntimeError, match="unsupported element Z=35"):
        atv.semiempirical.GFN1().calc_energy(frame)
