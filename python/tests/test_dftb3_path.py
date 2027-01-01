"""DFTB3 energies and charges along reaction paths."""

import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _dftb3 import _check_snapshot, _threeob
from _dftb3 import mobile_water as mobile_water
from _dftb3 import water as water


@needs("ATV_BUILD_PATH")
def test_neb_borrows_one_method_per_image(mobile_water):
    end = mobile_water.copy()
    end["atoms"]["x"][1] += 0.08
    band = atv.path.NEB(end, 3, 2.0)
    with pytest.raises(ValueError, match="distinct"):
        band.set_evaluator(_threeob())
    band.set_evaluator([_threeob() for _ in range(3)])
    assert band.run(mobile_water, 1) == 1
    for image in band.images:
        copy = image.copy()
        _threeob().calc_energy(copy)
        assert image.meta["energy"] == pytest.approx(copy.meta["energy"], abs=1e-5, rel=0)


@needs("ATV_BUILD_PATH")
@pytest.mark.parametrize("precharged", [False, True])
@pytest.mark.parametrize("prescribed", [False, True])
def test_neb_exports_dftb3_charges_per_image(mobile_water, precharged, prescribed):
    if precharged:
        _threeob().calc_energy(mobile_water)
    end = mobile_water.copy()
    end["atoms"]["x"][1] += 0.08
    middle = mobile_water.copy()
    middle["atoms"]["x"][1] += 0.03
    band = atv.path.NEB(end, [middle] if prescribed else 3, 2.0)
    methods = [_threeob() for _ in range(3)]
    band.set_evaluator(methods)
    band.run(mobile_water, 1)

    # The endpoints have zero projected forces but still have their own SCC charges.
    for image, method in zip(band.images, methods, strict=True):
        reference = image.copy()
        _threeob().calc_energy(reference)
        expected = reference["atoms"]["charge"]
        np.testing.assert_allclose(method.last_charges(), expected, atol=1e-5, rtol=0)
        assert "charge" in image["atoms"]
        np.testing.assert_allclose(image["atoms"]["charge"], expected, atol=1e-5, rtol=0)


@needs("ATV_BUILD_PATH")
def test_string_preserves_each_evaluated_charge_column(mobile_water):
    end = mobile_water.copy()
    end["atoms"]["x"][1] += 0.08
    path = atv.path.StringMethod(3, max_iter=1)
    path.set_evaluator(_threeob())
    path.run(mobile_water, end)
    for i in range(3):
        _check_snapshot(path.image(i))


@needs("ATV_BUILD_PATH")
def test_eigenvector_following_exports_charges_before_hessian_probes(mobile_water):
    search = atv.path.EigenvectorFollowing()
    search.set_evaluator(_threeob())
    search.run(mobile_water, 0)
    _check_snapshot(mobile_water)


@needs("ATV_BUILD_PATH")
def test_irc_retains_charges_for_each_bent_water(mobile_water):
    # Both signs of the bend lower the energy of linear water.
    atoms = mobile_water["atoms"]
    atoms["x"][:] = [5.0, 5.96, 4.04]
    atoms["y"][:] = atoms["z"][:] = 5.0
    path = atv.path.Irc(max_steps=1)
    path.set_evaluator(_threeob())
    path.run(mobile_water, np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]))
    for image in (path.forward_image, path.backward_image):
        _check_snapshot(image(0))
        _check_snapshot(image(1))
