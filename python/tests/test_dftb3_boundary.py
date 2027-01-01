"""DFTB3 boundary selection and coincident periodic images."""

import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
import molpy
from _dftb3 import _molecule
from _dftb3 import water as water


def test_constructor_selects_boundary():
    assert (
        atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob).boundary == atv.semiempirical.DftbBoundary.cluster
    )
    assert atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.mio).boundary == atv.semiempirical.DftbBoundary.lattice
    with pytest.raises(ValueError, match="boundary"):
        atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster)


def test_run_rejects_coincident_images(water):
    method = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob, atv.semiempirical.DftbBoundary.lattice)
    method.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
    water.box = molpy.Box(molpy.core.Cell.matrix([[0.98, 0, 0], [0.02, 8, 0], [-0.03, 0, 8]]))
    with pytest.raises(ValueError, match="coincident"):
        method.calc_energy(water)


def test_calc_energy_rejects_coincident_atoms_on_k_mesh():
    frame = _molecule([1, 1], [[0.0, 0.0, 0.0]] * 2)
    se = atv.semiempirical
    method = se.DFTB3(se.DftbSkSet.threeob, se.DftbBoundary.lattice)
    method.set_hubbard_derivatives(se.k3obHubbardDerivsHa)
    method.set_k_points(se.MonkhorstPack((3, 1, 1)))
    with pytest.raises(ValueError, match="coincident periodic atoms"):
        method.calc_energy(frame)
