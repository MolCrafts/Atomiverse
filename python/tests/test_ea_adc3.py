"""Restricted electron attachment with the full third-order transition operator."""

import gc

import atomiverse as atv
import molpy
import numpy as np
import pytest
from test_hf_bindings import h2_frame, water_frame


# PySCF 2.15.1, all-electron Cartesian STO-3G, no symmetry or fitting, RHF
# MINAO, conv_tol=1e-11, conv_tol_grad=1e-9. RADC adc(3), ea, full moments.
# Diagonalize RADCEA.gen_matvec on unit columns, sort by signed energy,
# take E in Ha and P from get_properties. Distances in Angstrom.
# HeH+ along z, 0.8. O(0,0,.1173) H(0,+/-.7572,-.4692), repeated along x.
@pytest.mark.parametrize(
    "waters,energy_ha,strength",
    [
        (0, [-0.18413300957631262, 0.8278278105421711], [1.9879377227430381, 0.012540933266922325]),
        (
            1,
            [0.5992057981693262, 0.7233636487538371, 1.008278042387895, 1.0685853977644164],
            [1.9310646618594083, 1.887022475369994, 0.0006056420720791194, 4.903272272044675e-31],
        ),
        (
            3,
            [0.5960849322314818, 0.5996832696751906, 0.6036457880560644, 0.7227914184866385],
            [1.9312847721054591, 1.930926735935798, 1.9304424481331406, 1.8870624732182277],
        ),
    ],
)
def test_ea_adc3_signed_attachments(waters, energy_ha, strength):
    if waters:
        frame = water_frame()
        if waters > 1:
            atoms = molpy.Block()
            for key in ("atomic_number", "mass", "x", "y", "z"):
                values = np.tile(frame["atoms"][key], waters)
                if key == "x":
                    values += np.repeat(4.0 * np.arange(waters), 3)
                atoms.insert(key, values)
            frame["atoms"] = atoms
    else:
        frame = h2_frame(0.8)
        frame["atoms"]["atomic_number"] = np.array([2, 1], dtype=np.uint32)
        frame["atoms"]["mass"] = np.array([4.0026, 1.008])
    mf = atv.scf.RHF("STO-3G", charge=int(waters == 0), max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-9)
    solver = atv.scf.ADC(mf)
    mf.calc_energy(frame)
    energy = frame.meta["energy"]
    coords = np.array(frame["atoms"]["z"], copy=True)
    del mf
    gc.collect()
    result = solver.ea_adc3(n_states=len(strength))
    assert isinstance(result, atv.scf.EAADC3Result)
    ev = np.asarray(result.energy_ev)
    np.testing.assert_allclose(ev / 27.211386245988, energy_ha, rtol=0, atol=1e-6)
    np.testing.assert_allclose(ev, np.asarray(energy_ha) * 27.211386245988, rtol=0, atol=1e-5)
    np.testing.assert_allclose(result.spec_factor, strength, rtol=0, atol=1e-6)
    assert len(result.residual_norm_ha) == len(strength)
    assert all(0 <= r <= 1e-9 for r in result.residual_norm_ha)
    assert frame.meta["energy"] == energy
    np.testing.assert_array_equal(frame["atoms"]["z"], coords)
    for name in ("energy_ev", "spec_factor", "residual_norm_ha"):
        with pytest.raises(AttributeError):
            setattr(result, name, [])


def test_ea_adc3_uses_latest_reference():
    mf = atv.scf.RHF("STO-3G")
    solver = atv.scf.ADC(mf)
    mf.calc_energy(h2_frame())
    first = solver.ea_adc3()
    mf.calc_energy(water_frame())
    assert solver.ea_adc3().energy_ev != pytest.approx(first.energy_ev)
    for count in (-1, 0, 23):
        with pytest.raises(ValueError, match="root count"):
            solver.ea_adc3(count)
    mf.set_density_fitting("JK")
    with pytest.raises((RuntimeError, ValueError)):
        solver.ea_adc3()
