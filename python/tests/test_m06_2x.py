"""Molecular M06-2X energy and analytic force pins."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp, extension_available

_BOHR_PER_ANGSTROM = 1.8897261245650618


if extension_available() and hasattr(_cpp, "RKS"):
    # PySCF 2.15.1, Libxc 7.2.2 (450,236), spherical def2-SVP.
    # Bohr inputs below, RKS (5,5) or UKS as indicated. Level 3, alignment 1,
    # unsorted, small_rho_cutoff=0, minao, DIIS 8, damp=0, 200 cycles,
    # conv_tol=1e-11, conv_tol_grad=1e-8. kernel() and -grad.kernel() with
    # grid_response=True in Ha and Ha/Bohr.
    @pytest.mark.parametrize(
        "numbers,xyz,spin,charge,energy,forces",
        [
            (
                [8, 1, 1],
                [[0, 0, 0], [1.41, 1.09, -0.22], [-1.28, 1.13, 0.62]],
                (),
                0,
                -76.32302226692106,
                [
                    [-0.009562977950922008, -0.006844350421356005, 0.0016460729177306677],
                    [0.012149972138964404, 0.007083702792098467, -0.002371713525306851],
                    [-0.002586994188041425, -0.00023935237073047233, 0.0007256406075764055],
                ],
            ),
            (
                [8, 1],
                [[0, 0, 0], [0, 0, 1.83]],
                (5, 4),
                0,
                -75.63321559655468,
                [[0, 0, -0.007623366577762969], [0, 0, 0.007623366577765633]],
            ),
            ([1], [[0, 0, 0]], (1, 0), 0, -0.49741164511284497, [[0, 0, 0]]),
            (
                [8, 1, 1],
                [[0, 0, 0], [1.41, 1.09, -0.22], [-1.28, 1.13, 0.62]],
                (5, 4),
                1,
                -75.86458410099603,
                [
                    [-0.012214972513870603, -0.046127741473101835, -0.005370518144102054],
                    [0.0522568664519385, 0.026302116758066818, -0.01092926095558916],
                    [-0.040041893938062234, 0.01982562471503435, 0.016299779099691936],
                ],
            ),
        ],
        ids=["water", "OH", "H", "water-cation"],
    )
    @pytest.mark.parametrize("observable", ["energy", "forces"])
    def test_m06_2x(numbers, xyz, spin, charge, energy, forces, observable):
        frame = molpy.Frame()
        frame.meta["units_style"] = "metal"
        frame.box = molpy.Box.cube(40.0)
        atoms = molpy.Block()
        for axis, column in zip("xyz", np.transpose(xyz), strict=True):
            atoms.insert(axis, column / _BOHR_PER_ANGSTROM)
        atoms.insert("atomic_number", np.asarray(numbers, dtype=np.uint32))
        frame["atoms"] = atoms
        method = atv.scf.UKS if spin else atv.scf.RKS
        mf = method("def2-SVP", *spin, xc="M06-2X", charge=charge, tol=1e-11, max_iter=200)
        mf.set_grid("Fine")
        mf.set_init_guess("minao")
        mf.set_damping(0.0)
        mf.set_diis(8)
        mf.set_convergence(1e-11, residual=1e-8)
        if observable == "energy":
            actual_energy = mf.calc_energy(frame).energy_ha
        else:
            actual = mf.calc_forces(frame) / (27.211386245988 * _BOHR_PER_ANGSTROM)
            actual_energy = mf.energy()
        assert mf.converged()
        references = [(energy, forces)]
        if numbers == [8, 1]:
            # The OH pi doublet has no preferred azimuth. The discrete grid
            # splits its stationary solutions. PySCF 2.15.1 as above with
            # dm0 = MINAO + 1e-5 |p><p| in the beta O 2p block. Start p at
            # 0, 22, 32 or 45 degrees from x in the xy plane, respectively.
            # Keep each stationary energy paired with its own force.
            references.extend(
                [
                    (-75.63317488812747, [[0, 0, -0.007603710114576945], [0, 0, 0.007603710114579609]]),
                    (-75.63317458343666, [[0, 0, -0.007603416574854194], [0, 0, 0.00760341657485597]]),
                    (-75.63321593346295, [[0, 0, -0.007600432237657273], [0, 0, 0.007600432237657717]]),
                    (-75.633172444316, [[0, 0, -0.007596789887274191], [0, 0, 0.007596789887274191]]),
                ]
            )
        reference, expected = min(references, key=lambda pair: abs(pair[0] - actual_energy))
        assert actual_energy == pytest.approx(reference, rel=0, abs=1e-8)
        if observable == "energy":
            if numbers != [8, 1]:
                return
            # Reuse the converged OH density. The force solve must stay on
            # the same stationary solution as the preceding energy solve.
            actual = mf.calc_forces(frame) / (27.211386245988 * _BOHR_PER_ANGSTROM)
            assert mf.converged()
            assert mf.energy() == pytest.approx(reference, rel=0, abs=1e-8)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)

    def test_m06_2x_uniform_grid():
        method = atv.scf.RKS("def2-SVP", "M06-2X")
        method.set_grid(100, 770)
        assert method.grid == "SG0"
        method.set_grid(n_radial=99, n_angular=1454)
        for count in (1, 700):
            with pytest.raises(ValueError, match="Lebedev"):
                method.set_grid(100, count)
            assert (method.n_radial, method.n_angular) == (99, 1454)
        with pytest.raises(ValueError, match="n_radial"):
            method.set_grid(0, 770)
