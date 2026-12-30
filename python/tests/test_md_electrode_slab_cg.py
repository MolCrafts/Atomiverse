"""Conjugate gradients on neutral variations of xy-periodic Gaussian electrodes."""

import gc

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")
from test_md_electrode_charge import cell

# Parry, Surf. Sci. 49, 433 (1975), corrected 54, 195 (1976). Metal units.
# Sum the Gaussian-convolved planar Fourier series directly for |nx|,|ny| <= 32
# (checked at 24), including the finite zero mode and Gaussian diagonals.
# Point self term: k/L * (-4 + 2 sum_{n!=0} erfc(sqrt(pi)|n|)/|n|), L=6 Å,
# k=8.9875517923e9 * 1.602176634e-9. Solve [A,-1;-1^T,0] [Q,c] = [Psi-b,sum(qion)].
# Entries are q, b, c, q^T K q/2 and -sum_j q_i q_j grad_i K_ij at fixed q.
PLATES = [[1, 2, 2], [4, 2, 2], [1, 2, 6], [4, 2, 6]]
IONS = [[1.6, 3.1, 3], [3.2, 1.1, 5]]
MOVED_IONS = [[2.2, 3.4, 3.2], [3.4, 1.3, 4.8]]
INITIAL = (
    [-0.2379326289725588, -0.08664350533715458, -0.007216243471308507, 0.03179237778102189, 0.45, -0.15],
    [0.9271042687748069, -0.5121854590262486, -2.7819611606356687, -3.402947172645003],
    -0.3341190122078945,
    -0.7069626856689422,
    [
        [0.19804531409124373, 0.3750410948267764, 0.3606877107433387],
        [-0.026084214616853865, 0.02602412762974043, 0.02341925315289329],
        [-0.000695507179153664, 0.0015786682042229876, -0.0012419404983502287],
        [-0.011373878366964262, -0.01694128750762466, -0.012906406213989263],
        [-0.15063527033083887, -0.42085616253088554, -0.3700370900139584],
        [-0.009256443597433078, 0.0351535593777704, 0.00007847283006592876],
    ],
)
MOVED = (
    [-0.16830810972262567, -0.1254873168322467, -0.022504127131521248, 0.016299553686393582, 0.45, -0.15],
    [-0.1928063825158327, -0.6052533251614194, -2.5746153177284397, -3.1726711602038424],
    -0.5721660729153221,
    -0.5615113813637779,
    [
        [0.0969808267979208, 0.11926143496780672, 0.11717369017966464],
        [-0.05488922312324587, 0.055587491872663194, 0.04419914560741088],
        [0.000030050969812091526, 0.004410904091681736, -0.003347358452973726],
        [-0.003860665488069493, -0.008320917620879111, -0.008430922903372969],
        [-0.011358552232343742, -0.2143172956048933, -0.13950561481398663],
        [-0.02690243692407377, 0.04337838229362076, -0.010088939616742149],
    ],
)


def _slab(shift=1.25):
    frame = cell([1, 1, 2, 2, 3, 3], [0.0, 0.0, 0.0, 0.0, 0.45, -0.15])
    frame.box = molpy.Box.from_lengths_tilts([6, 6, 18], [0, 0, 0])
    atoms = frame["atoms"]
    atoms.insert("tag", np.arange(1, 7, dtype=np.int32))
    atoms.insert("mass", np.array([197.0] * 4 + [23.0, 35.0]))
    for axis, values in zip("xyz", np.array(PLATES + IONS).T, strict=True):
        atoms.insert(axis, values.copy())
    bo = atv.md.ConstPotBO(eta=1.4, alpha=0.5, cutoff=10, accuracy=1e-20)
    bo.add_electrode(1, -0.35 + shift)
    bo.add_electrode(2, 0.6 + shift, 1.9)
    bo.set_solver(solver="cg")
    bo.set_convergence(tol=1e-13)
    bo.set_max_iter(max_iter=50)
    sim = atv.md.MD(units="metal").set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    return frame, bo, sim


def _check(frame, bo, pin, shift=1.25):
    q, b, offset, energy, forces = pin
    atoms = frame["atoms"]
    charges = np.asarray(atoms["charge"])
    force = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    actual = [
        *charges,
        *bo.ion_potentials,
        bo.potential_offset,
        frame.meta["energy"],
        bo.total_charge(0),
        bo.total_charge(1),
    ]
    expected = [*q, *b, offset - shift, energy, sum(q[:2]), sum(q[2:4])]
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0)
    np.testing.assert_array_equal(charges[4:], q[4:])
    np.testing.assert_allclose(force, forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(force.sum(axis=0), 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose([charges.sum(), bo.neutrality_residual, bo.constrained_residual], 0, rtol=0, atol=1e-12)
    assert 0 < bo.last_iters <= bo.max_iter


def test_run_slab_cg_after_ion_motion():
    frame, bo, sim = _slab()
    sim.set_observer(bo).run(frame, 0)
    _check(frame, bo, INITIAL)
    for axis, values in zip("xyz", np.array(MOVED_IONS).T, strict=True):
        frame["atoms"][axis][4:] = values
    sim.run(frame, 0)
    _check(frame, bo, MOVED)
    iterations = bo.last_iters
    del sim
    gc.collect()
    assert bo.last_iters == iterations


def test_run_slab_cg_exhaustion_preserves_charges():
    frame, bo, sim = _slab()
    bo.set_max_iter(1)
    before = np.array(frame["atoms"]["charge"])
    with pytest.raises(RuntimeError, match="max_iter"):
        sim.set_observer(bo).run(frame, 0)
    np.testing.assert_array_equal(frame["atoms"]["charge"], before)


def test_set_solver_validates_options():
    bo = atv.md.ConstPotBO(1.4, 0.5, 10, 1e-20)
    assert (bo.solver, bo.tol, bo.max_iter, bo.last_iters) == ("cholesky", 1e-10, 500, 0)
    bo.set_solver("cg")
    with pytest.raises(ValueError, match="solver"):
        bo.set_solver("unknown")
    assert bo.solver == "cg"
    bo.set_solver("cholesky")
    assert bo.solver == "cholesky"
    with pytest.raises(ValueError, match="tol"):
        bo.set_convergence(np.nan)
    with pytest.raises(ValueError, match="max_iter"):
        bo.set_max_iter(0)
    for name in ("solver", "tol", "max_iter", "last_iters"):
        with pytest.raises(AttributeError):
            setattr(bo, name, getattr(bo, name))
