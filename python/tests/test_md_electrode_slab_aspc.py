"""Physical charge prediction in globally neutral open-z cells."""

import math

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
import atomiverse as atv
from test_md_electrode_charge import cell

# Parry, Surf. Sci. 49, 433 (1975), correction 54, 195 (1976), and Kolafa,
# J. Comput. Chem. 25, 335 (2004), Eq. 10. Python 3.12.3 math.fsum, erf, erfc.
# Aligned 0 V sites z=2,6 Å, eta=1.4/Å, 6x6 Å plane, +0.3 e at z=2.5+step/8.
# Sum the planar Gaussian Green function G(a,z) through |nx|,|ny|<=32
# (checked at 24), with finite zero mode and diagonal. For a=eta/sqrt(2),
# Qlower-Qupper=0.3*(G(eta,z-6)-G(eta,z-2))/(G(a,0)-G(a,4)). Sum=-0.3 e.
# Lower, upper in e. Predictions from the preceding K+1 exact pairs start at step K+2.
CHARGES = (
    (-0.3011190463405328, 0.0011190463405328366),
    (-0.28375871575191325, -0.01624128424808674),
    (-0.2665628423046201, -0.033437157695379915),
    (-0.25006529992889953, -0.049934700071100444),
    (-0.23456281160604714, -0.06543718839395285),
    (-0.22015253607459428, -0.07984746392540569),
    (-0.20678816635882685, -0.09321183364117315),
    (-0.19433597351143872, -0.10566402648856127),
    (-0.18261948768103634, -0.11738051231896365),
    (-0.17144886982555224, -0.12855113017444775),
    (-0.16063615982873888, -0.1393638401712611),
)
GUESSES = {
    2: (
        (-0.2494491974279901, -0.05055080257200992),
        (-0.2339169230889653, -0.06608307691103468),
        (-0.21955785030962882, -0.08044214969037117),
        (-0.20628836693884117, -0.09371163306115879),
        (-0.19394674955090213, -0.10605325044909789),
        (-0.18233986909824024, -0.11766013090175975),
        (-0.17127085535912684, -0.12872914464087318),
        (-0.1605511859575273, -0.13944881404247267),
    ),
    5: (
        (-0.2064799259238794, -0.09352007407612059),
        (-0.1940898879558328, -0.10591011204416718),
        (-0.18243824925778943, -0.11756175074221058),
        (-0.1713306255435663, -0.12866937445643373),
        (-0.16057799202884943, -0.1394220079711506),
    ),
}


def _frame():
    frame = cell([1, 2, 3], [0.0, 0.0, 0.3])
    frame.box = molpy.Box.from_lengths_tilts([6, 6, 18], [0, 0, 0])
    atoms = frame["atoms"]
    atoms.insert("tag", np.array([42, 17, 91], dtype=np.int32))
    for key, values in zip("xyz", [[1, 1, 1], [2, 2, 2], [2, 6, 2.5]], strict=True):
        atoms.insert(key, np.array(values, dtype=float))
    return frame


def _trajectory(order, speed):
    bo = atv.md.ConstPotBO(1.4, 0.5, 10, 1e-20)
    bo.add_electrode(1, 0)
    bo.add_electrode(2, 0)
    bo.set_solver("cg")
    bo.set_convergence(1e-13)
    bo.set_predictor(order)
    md = atv.md.MD(units="metal").set_integrator(atv.md.integrator.VelocityVerlet(0.01))
    for type_id, velocity in enumerate((0, 0, speed), 1):
        md.set_observer(atv.md.FixMove(0, 0, velocity, type_id, 0.01))
    md.set_observer(bo)
    return md, bo


@pytest.mark.parametrize("order, reset", [(2, 0), (5, 0), (2, 8)])
def test_last_slab_guess_tracks_moving_ion(order, reset):
    frame = _frame()
    md, bo = _trajectory(order, 12.5)
    md.run(frame, 0)
    assert bo.predictor_history_size == 0 and not bo.last_used_predictor
    assert bo.last_slab_guess == []
    with pytest.raises(AttributeError):
        bo.last_slab_guess = []
    count = 0
    for step, charges in enumerate(CHARGES, 1):
        if step == reset:
            assert bo.last_used_predictor and bo.last_iters > 0
            guess, iters = bo.last_slab_guess, bo.last_iters
            bo.set_predictor(order)
            assert bo.last_used_predictor and bo.last_slab_guess == guess
            assert bo.last_iters == iters
            bo.set_predictor(0)
            assert not bo.last_used_predictor and bo.last_slab_guess == []
            assert bo.last_iters == iters
            count = 0
        bo.set_predictor(order)
        md.run(frame, 1)
        count += 1
        assert bo.predictor_history_size == min(count, order + 2)
        assert bo.last_used_predictor is (count >= order + 2)
        if bo.last_used_predictor:
            guess = bo.last_slab_guess
            expected = GUESSES[order][step - order - 2]
            np.testing.assert_allclose(guess, expected[::-1], rtol=1e-8, atol=0)
            assert abs(math.fsum([*guess, 0.3])) <= 1e-12
            guess.clear()
            assert len(bo.last_slab_guess) == 2
        else:
            assert bo.last_slab_guess == []
        atoms = frame["atoms"]
        by_tag = dict(zip(atoms["tag"], atoms["charge"], strict=True))
        ion_z = dict(zip(atoms["tag"], atoms["z"], strict=True))[91]
        assert ion_z == pytest.approx(2.5 + step / 8, rel=1e-8, abs=0)
        assert by_tag[91] == 0.3
        np.testing.assert_allclose([by_tag[42], by_tag[17]], charges, rtol=1e-8, atol=0)
        np.testing.assert_allclose([bo.total_charge(0), bo.total_charge(1)], charges, rtol=1e-8, atol=0)
        np.testing.assert_allclose(
            [math.fsum(by_tag.values()), bo.neutrality_residual, bo.constrained_residual], 0, rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("restart", ["frame", "geometry", "charge"])
def test_run_stationary_slab_restarts_history(restart):
    frame = _frame()
    md, bo = _trajectory(2, 0)
    md.run(frame, 4)
    assert bo.last_used_predictor and bo.last_iters == 0
    if restart == "frame":
        frame = _frame()
    elif restart == "geometry":
        frame["atoms"]["z"][2] += 0.25
    else:
        frame["atoms"]["charge"][2] = 0.4
    md.run(frame, 0)
    assert bo.predictor_history_size == 0 and bo.last_slab_guess == []
    md.run(frame, 3)
    assert bo.last_iters > 0 and not bo.last_used_predictor
    assert bo.predictor_history_size == 3
    md.run(frame, 1)
    assert bo.last_used_predictor and bo.last_iters == 0
