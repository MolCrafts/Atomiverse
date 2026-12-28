"""Public DFTB2.td_casida query and result contract."""

import molpy
import numpy as np
import pytest

import atomiverse as atv
from atomiverse import units
from _domains import needs

pytestmark = needs("ATV_BUILD_SEMIEMPIRICAL")


@pytest.fixture
def water():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
    atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
    atoms.insert("x", np.array([0.0, 0.96, -0.24]))
    atoms.insert("y", np.array([0.0, 0.0, 0.93]))
    atoms.insert("z", np.zeros(3))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
    method.boundary = atv.semiempirical.DftbBoundary.cluster
    return method, frame


def test_td_casida_default_result_preserves_frame(water):
    method, frame = water
    before = {key: np.array(frame["atoms"][key]) for key in frame["atoms"].keys()}
    frame.meta["energy"] = 42.0
    result = method.td_casida(frame, 2)
    assert isinstance(result, atv.semiempirical.TdDftbResult)
    assert result.channel == atv.semiempirical.TdDftbChannel.singlet
    assert result.coupling_scale == 1
    assert (result.n_atoms, result.n_pair) == (3, 8)
    assert len(result.pair_occ) == len(result.pair_virt) == 8
    assert (
        len(result.energy_ev)
        == len(result.ks_gap_ev)
        == len(result.oscillator_strength)
        == 2
    )
    assert len(result.transition_dipole) == 6
    assert len(result.transition_charge) == 24
    assert len(result.casida_ev2) == 64
    with pytest.raises(AttributeError):
        result.n_pair = 0
    assert frame.meta["energy"] == 42.0
    assert set(frame["atoms"].keys()) == set(before)
    for key, values in before.items():
        np.testing.assert_array_equal(frame["atoms"][key], values)


def test_td_casida_respects_frame_length_units(water):
    method, frame = water
    bohr = units.convert(frame, "electron")
    before = np.array(bohr["atoms"]["x"])
    expected = method.td_casida(frame, 2)
    result = method.td_casida(bohr, 2)
    np.testing.assert_allclose(result.energy_ev, expected.energy_ev, atol=1e-10, rtol=0)
    assert bohr.meta["units_style"] == "electron"
    np.testing.assert_array_equal(bohr["atoms"]["x"], before)


def test_td_casida_triplet_requires_spin_constants(water):
    method, frame = water
    with pytest.raises(ValueError, match="spin_w_ha"):
        method.td_casida(frame, 2, atv.semiempirical.TdDftbChannel.triplet)
    method.spin_w_ha = atv.semiempirical.kDftbSpinConstantsPbeHa
    result = method.td_casida(frame, 2, atv.semiempirical.TdDftbChannel.triplet)
    assert result.channel == atv.semiempirical.TdDftbChannel.triplet
    assert result.energy_ev[1] < result.ks_gap_ev[1]
    assert result.oscillator_strength == [0.0, 0.0]


def test_td_casida_uncoupled_window(water):
    method, frame = water
    result = method.td_casida(
        frame, 2, n_occ_window=2, n_virt_window=1, coupling_scale=0
    )
    assert result.pair_occ == [2, 3]
    assert result.pair_virt == [4, 4]
    np.testing.assert_allclose(result.energy_ev, result.ks_gap_ev, atol=1e-10, rtol=0)


def test_td_casida_rejects_invalid_windows(water):
    method, frame = water
    with pytest.raises(ValueError, match="window"):
        method.td_casida(frame, 1, n_occ_window=-1)
    with pytest.raises(ValueError, match="exceeds"):
        method.td_casida(frame, 2, n_occ_window=1, n_virt_window=1)


@pytest.fixture(params=["water", "h4"])
def cluster(request, water):
    method, frame = water
    if request.param == "h4":
        atoms = molpy.Block()
        atoms.insert("atomic_number", np.ones(4, dtype=np.uint32))
        atoms.insert("mass", np.full(4, 1.008))
        atoms.insert("x", np.array([0.0, 0.74, 0.0, 0.74]))
        atoms.insert("y", np.array([0.0, 0.0, 1.9, 1.9]))
        atoms.insert("z", np.zeros(4))
        frame["atoms"] = atoms
    return method, frame


@pytest.mark.parametrize("spin", ["singlet", "triplet"])
def test_td_casida_cluster_ignores_box(cluster, spin):
    method, frame = cluster
    method.spin_w_ha = atv.semiempirical.kDftbSpinConstantsPbeHa
    channel = getattr(atv.semiempirical.TdDftbChannel, spin)
    reference = method.td_casida(frame, 2, channel)
    for length in (4.0, 6.0):
        frame.box = molpy.Box.cube(length)
        result = method.td_casida(frame, 2, channel)
        for field in ("energy_ev", "ks_gap_ev", "oscillator_strength", "casida_ev2"):
            np.testing.assert_allclose(
                getattr(result, field), getattr(reference, field), atol=1e-10, rtol=0
            )


def test_run_cluster_ignores_box(cluster):
    _, frame = cluster
    for length in (20.0, 4.0, 6.0):
        frame.box = molpy.Box.cube(length)
        method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
        method.boundary = atv.semiempirical.DftbBoundary.cluster
        method.calc_energy(frame)
        values = [frame.meta["energy"], *method.last_charges()]
        if length == 20.0:
            reference = values
        else:
            np.testing.assert_allclose(values, reference, atol=1e-10, rtol=0)
