"""NDDO input validation and SCF failure diagnostics."""

from __future__ import annotations

import math
import re

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _semiempirical import _make_ch4_frame

# ── Fail-loud boundary: unsupported element ─────────────────────────


class TestUnsupportedElement:
    def test_z99_raises_runtime_error(self) -> None:
        """Z=99 has no AM1 parameters — single_point raises RuntimeError
        across the binding boundary (no fallback, no crash)."""
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        atoms = molpy.Block()
        atoms.insert("x", np.array([0.0], dtype=np.float64))
        atoms.insert("y", np.array([0.0], dtype=np.float64))
        atoms.insert("z", np.array([0.0], dtype=np.float64))
        atoms.insert("mass", np.array([252.0], dtype=np.float64))
        atoms.insert("atomic_number", np.array([99], dtype=np.uint32))
        frame["atoms"] = atoms
        frame.box = molpy.Box.cube(20.0)

        with pytest.raises(RuntimeError):
            atv.single_point(frame, atv.semiempirical.AM1())


# ── Fail-loud boundary: overlapping nuclei and an exhausted SCF ──────

#: A carbon 0.64 Å from methane's carbon — the C13–C101 fault (0.643 Å) of
#: the 205-atom assembly that made AM1 iterate to "did not converge". The
#: NDDO limit is 0.6 × (r_C + r_C) = 0.912 Å (Cordero covalent radii).
_STRAY_C_Z = 0.64  # [Å]


def _ch4_with_stray_carbon() -> molpy.Frame:
    frame = _make_ch4_frame()
    atoms = frame["atoms"]
    grown = molpy.Block()
    for key, extra in (("x", 0.0), ("y", 0.0), ("z", _STRAY_C_Z), ("mass", 12.011)):
        grown.insert(key, np.append(np.asarray(atoms[key], dtype=np.float64), extra))
    grown.insert("atomic_number", np.append(np.asarray(atoms["atomic_number"], dtype=np.uint32), np.uint32(6)))
    frame["atoms"] = grown
    return frame


class TestImpossibleGeometry:
    @pytest.mark.parametrize(
        "factory", [atv.semiempirical.AM1, atv.semiempirical.RM1, atv.semiempirical.MNDO, atv.semiempirical.PM3]
    )
    def test_overlap_refused_before_scf_with_pair_named(self, factory) -> None:
        method = factory()
        assert method.calc_energy(_make_ch4_frame()).dipole_debye is not None
        with pytest.raises(ValueError, match="before the SCF") as excinfo:
            atv.single_point(_ch4_with_stray_carbon(), method)
        message = str(excinfo.value)
        assert "before the SCF" in message
        assert "1 atom pair" in message
        assert "C0-C5 0.640 A (limit 0.912 A)" in message
        assert np.isnan(method.last_energy())
        assert not method.last_result().converged
        assert method.last_result().dipole_debye is None

    def test_am1bcc_refuses_the_same_geometry(self) -> None:
        mol = molpy.Atomistic()
        frame = _ch4_with_stray_carbon()
        atoms = frame["atoms"]
        added = [
            mol.add_atom(atomic_number=int(z), x=float(x), y=float(y), z=float(w))
            for z, x, y, w in zip(atoms["atomic_number"], atoms["x"], atoms["y"], atoms["z"], strict=True)
        ]
        for i in (1, 2, 3, 4, 5):
            mol.add_bond(added[0], added[i], bond_type=1, bond_number=1)
        model = atv.semiempirical.AM1BCCCharges(method=atv.semiempirical.AM1(charge=0), correction="bcc")
        with pytest.raises(ValueError, match=r"C0-C5 0\.640 A .*before the SCF|before the SCF.*C0-C5 0\.640 A"):
            model.assign(mol)

    def test_h2_bond_length_is_legal(self) -> None:
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        atoms = molpy.Block()
        atoms.insert("x", np.array([0.0, 0.74]))
        atoms.insert("y", np.zeros(2))
        atoms.insert("z", np.zeros(2))
        atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
        frame["atoms"] = atoms
        method = atv.semiempirical.AM1()
        atv.single_point(frame, method)
        assert np.isfinite(method.last_energy())


@pytest.mark.parametrize("device", ["cpu", "cuda"] if hasattr(_cpp, "_CudaAM1") else ["cpu"])
def test_am1_doublet_dipole_snapshot(device):
    frame = _gfn_frame([8, 1], np.array([[0.0, 0.0, 0.0], [0.97, 0.02, 0.01]]))
    frame.box = None
    if narrowed(device):
        with pytest.raises(ValueError, match="FP64"):
            atv.semiempirical.AM1(multiplicity=2, device=device)
        return
    method = atv.semiempirical.AM1(multiplicity=2, device=device)
    result = method.calc_energy(frame)
    assert result.dipole_norm_debye > 0
    method.calc_forces(frame)
    saved = method.last_result()
    method.shutdown()
    if device == "cuda":
        assert method.last_result().dipole_debye is None
    np.testing.assert_allclose(saved.dipole_debye, result.dipole_debye, atol=1e-10, rtol=1e-9)


if hasattr(_cpp, "_CudaAM1") and not narrowed("cuda"):

    @pytest.mark.parametrize("name", ["AM1", "RM1", "MNDO", "PM3"])
    @pytest.mark.parametrize("failure, error", [("units", ValueError), ("atoms", RuntimeError), ("none", TypeError)])
    def test_cuda_nested_nddo_rejected_frame_clears_dipole(name, failure, error):
        method = getattr(atv.semiempirical, name)(device="cuda")
        driver = atv.Evaluate(device="cuda", units="metal").set_evaluator(method)
        driver.set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), _BOX_MOPAC)
        frame.box = None
        frame.meta["units_style"] = "metal"
        driver.run(frame)
        saved = method.last_result()
        vector = saved.dipole_debye
        assert saved.converged and saved.dipole_norm_debye > 0

        invalid = molpy.Frame() if failure == "atoms" else None
        if failure == "units":
            frame.meta["units_style"] = "invalid"
            invalid = frame
        with pytest.raises(error):
            driver.run(invalid)
        rejected = method.last_result()
        frame.meta["units_style"] = "metal"
        driver.run(frame)
        assert method.last_result().dipole_debye is not None
        np.testing.assert_array_equal(saved.dipole_debye, vector)
        assert rejected.dipole_debye is None and rejected.dipole_norm_debye is None
        assert not rejected.converged

    @pytest.mark.parametrize("name", [n for n in ("MD", "Minimize") if hasattr(_cpp, "_Cuda" + n)])
    def test_cuda_nddo_loop_rejection_withdraws_result(name):
        method = atv.semiempirical.AM1(device="cuda")
        frame = _make_water_frame(_c2v_water_coords(0.96, 104.5), _BOX_MOPAC)
        frame.box = None
        saved = method.calc_energy(frame)
        if name == "MD":
            driver = atv.md.MD(device="cuda", dt=0.001)
        else:
            driver = atv.minimizer.Minimize(device="cuda").set_optimizer(atv.minimizer.SteepestDescent())
        driver.set_evaluator(method)
        driver.build()
        assert method.last_result().dipole_debye is not None
        with pytest.raises(TypeError):
            driver.run(None, 1)
        assert method.last_result().dipole_debye is None
        assert method.has_density() and saved.dipole_norm_debye > 0


class TestScfExhaustion:
    def test_message_reports_iterations_residuals_and_thresholds(self) -> None:
        method = atv.semiempirical.AM1()
        method.set_max_iter(2)
        with pytest.raises(RuntimeError) as excinfo:
            atv.single_point(_make_ch4_frame(), method)
        message = str(excinfo.value)
        assert "AM1 SCF did not converge in 2 iteration(s)" in message
        assert "density_tol 1.000e-08" in message
        assert "energy_tol 1.000e-10 eV" in message
        match = re.search(r"max\|dP\| = (\S+) .*\|dE\| = (\S+) eV", message)
        assert match, message
        # Two iterations of a cold start are far from both thresholds.
        assert float(match.group(1)) > 1e-8
        assert math.isfinite(float(match.group(2)))
        assert np.isnan(method.last_energy())
