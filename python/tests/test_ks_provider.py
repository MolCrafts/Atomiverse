"""Batched molecular XC through the public Kohn-Sham constructors."""

import gc
import weakref

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import h2_frame
from test_scf import _HARTREE_IN_EV, _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM, _make_frame


def exchange(a, b, *sigma):
    va = -0.8 * np.cbrt(6 / np.pi * a)
    vb = -0.8 * np.cbrt(6 / np.pi * b)
    f = 0.75 * (a * va + b * vb)
    if not sigma:
        return f, va, vb
    u, v, w = sigma
    t = u + 2 * v + w

    def h(x):
        return 0.002 * x / (1 + x)

    def d(x):
        return 0.002 / (1 + x) ** 2

    dt = d(t)
    return f + h(u) + h(w) + h(t), va, vb, d(u) + dt, 2 * dt, d(w) + dt


# PySCF 2.15.1 define_xc_, Libxc 7.2.2 LDA_X scaled by 0.8, zero hybrid.
# GGA adds h(|grad a|²) + h(|grad b|²) + h(|grad(a+b)|²) per volume,
# evaluated as 2 h(|grad n|²/4) + h(|grad n|²) for restricted total n.
# kernel() [Ha] and -nuc_grad_method().kernel() [Ha/Bohr], grid_response=True.
# Cartesian STO-3G, Bohr coordinates from Å below, 1e guess, thresholds below,
# level 3 Treutler grid and radii, NWChem pruning, original Becke, small_rho_cutoff=0.
# Neutral H2O (5/5), neutral OH (5/4, C2v to fix the degenerate pi occupation).
@pytest.mark.parametrize(
    "radical, ingredients, energy, forces",
    [
        (
            False,
            "rho",
            -72.43068722040209,
            [
                [0.01645636836152, -0.00437242943835, 0.15156406402216],
                [-0.00380432133806, 0.07638673658871, -0.07355850314596],
                [-0.01265204702345, -0.07201430715036, -0.07800556087619],
            ],
        ),
        (
            False,
            "rho_sigma",
            -72.40762793067637,
            [
                [0.01664472657297, -0.00442749251102, 0.15330298641520],
                [-0.00384297061950, 0.07734975999792, -0.07440206072141],
                [-0.01280175595347, -0.07292226748690, -0.07890092569378],
            ],
        ),
        (
            True,
            "rho",
            -71.90180016785902,
            [
                [-0.14106037304994, 0.0, 0.0],
                [0.14106037304993, 0.0, 0.0],
            ],
        ),
        (
            True,
            "rho_sigma",
            -71.87911318093096,
            [
                [-0.14237818924390, 0.0, 0.0],
                [0.14237818924390, 0.0, 0.0],
            ],
        ),
    ],
)
def test_provider_energy_and_forces(radical, ingredients, energy, forces):
    xc = atv.scf.XcFunctional(exchange, ingredients=ingredients)
    if radical:
        frame = _make_frame([8, 1], [15.999, 1.008], [(0.0, 0.0, 0.0), (0.96966, 0.0, 0.0)])
        method = atv.scf.UKS("STO-3G", 5, 4, xc=xc, tol=1e-11, max_iter=200)
        method.set_level_shift(0.3)
        method.set_diis(4)
    else:
        frame = _make_frame(
            [8, 1, 1], [15.999, 1.008, 1.008], [(0.05, 0.02, 0.11), (0.03, 0.80, -0.47), (-0.06, -0.72, -0.51)]
        )
        method = atv.scf.RKS("STO-3G", xc=xc, tol=1e-11, max_iter=200)
    keys = ("fx", "fy", "fz")
    for key in keys:
        frame["atoms"].insert(key, np.ones(len(forces)))
    method.set_init_guess("hcore")
    method.set_convergence(1e-11, residual=1e-8)
    method.set_grid("Fine")
    result = method.calc_energy(frame)
    assert result.converged
    assert result.energy_ha == pytest.approx(energy, abs=1e-8, rel=0)
    assert frame.meta["energy"] / _HARTREE_IN_EV == pytest.approx(energy, abs=1e-8, rel=0)
    for key in keys:
        np.testing.assert_array_equal(frame["atoms"][key], np.ones(len(forces)))

    actual = method.calc_forces(frame)
    assert method.converged()
    assert frame.meta["energy"] / _HARTREE_IN_EV == pytest.approx(energy, abs=1e-8, rel=0)
    np.testing.assert_allclose(actual / _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM, forces, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(np.column_stack([frame["atoms"][key] for key in keys]), actual)


@pytest.mark.parametrize("ingredients", ["rho", "rho_sigma"])
def test_provider_parameters_are_read_only(ingredients):
    xc = atv.scf.XcFunctional(exchange, ingredients)
    assert xc.callback is exchange
    assert xc.ingredients == ingredients
    with pytest.raises(AttributeError):
        xc.callback = exchange
    with pytest.raises(AttributeError):
        xc.ingredients = ingredients


@pytest.mark.parametrize("method, spins", [(atv.scf.RKS, ()), (atv.scf.UKS, (1, 1))])
@pytest.mark.parametrize("invalid, message", [({"tol": 0.0}, "set_convergence"), ({"max_iter": 0}, "set_max_iter")])
def test_rejected_method_releases_callback(method, spins, invalid, message):
    def callback(a, b):
        return exchange(a, b)

    ref = weakref.ref(callback)
    with pytest.raises(ValueError, match=message):
        method("STO-3G", *spins, xc=atv.scf.XcFunctional(callback), **invalid)
    del callback
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize(
    "ingredients, callback",
    [
        ("rho", lambda a, b: (a * a, 2 * a, 0 * b)),
        ("rho_sigma", lambda a, b, aa, ab, bb: (aa, 0 * a, 0 * b, np.ones_like(aa), 0 * ab, 0 * bb)),
    ],
)
def test_only_rks_requires_spin_symmetric_derivatives(ingredients, callback):
    xc = atv.scf.XcFunctional(callback, ingredients)
    with pytest.raises(ValueError, match="RKS"):
        atv.scf.RKS("STO-3G", xc).calc_energy(h2_frame())
    assert atv.scf.UKS("STO-3G", 1, 1, xc).calc_energy(h2_frame()).converged


@pytest.mark.parametrize("method, spins", [(None, ()), (atv.scf.RKS, ()), (atv.scf.UKS, (1, 1))])
def test_bound_callback_cycle_is_collected(method, spins):
    class Model:
        def xc(self, a, b):
            return exchange(a, b)

    owner = Model()
    ref = weakref.ref(owner)
    provider = atv.scf.XcFunctional(owner.xc)
    owner.method = provider if method is None else method("STO-3G", *spins, xc=provider)
    del owner
    gc.collect()
    assert ref() is provider.callback.__self__
    del provider
    gc.collect()
    assert ref() is None


def test_shared_provider_keeps_callback_and_releases_it():
    retained = []
    sizes = set()

    def callback(a, b):
        if not retained:
            retained.append((a, b, a.copy()))
        sizes.add(a.size)
        return exchange(a, b)

    ref = weakref.ref(callback)
    xc = atv.scf.XcFunctional(callback)
    rks = atv.scf.RKS("STO-3G", xc)
    uks = atv.scf.UKS("STO-3G", 1, 1, xc)
    assert rks.xc is uks.xc is xc
    del xc, callback, rks
    gc.collect()
    assert ref() is not None
    assert uks.calc_energy(h2_frame()).converged
    del uks
    gc.collect()
    assert ref() is None
    assert len(sizes) > 1 and max(sizes) > 1
    a, b, saved = retained[0]
    assert a.ndim == 1 and a.dtype == np.float64 and a.flags.c_contiguous
    assert not np.shares_memory(a, b)
    np.testing.assert_array_equal(a, saved)


def test_provider_constructor_and_named_functionals():
    with pytest.raises(ValueError, match="ingredients"):
        atv.scf.XcFunctional(exchange, "tau")
    with pytest.raises(TypeError):
        atv.scf.XcFunctional(1)
    with pytest.raises(TypeError):
        atv.scf.ROKS("STO-3G", 1, 0, xc=atv.scf.XcFunctional(exchange))
    assert atv.scf.RKS("STO-3G", "PBE").xc == "PBE"
    assert atv.scf.UKS("STO-3G", 1, 0).xc == "LSDA"


@pytest.mark.parametrize(
    "callback, error, message",
    [
        (lambda a, b: [a, a, b], ValueError, "tuple"),
        (lambda a, b: (a, b), ValueError, "tuple"),
        (lambda a, b: (a, a[:-1], b), ValueError, "va "),
        (lambda a, b: (a, a, b[:, None]), ValueError, "vb "),
        (lambda a, b: (a.astype(np.float32), a, b), ValueError, "f "),
        (lambda a, b: (a, a, np.repeat(b, 2)[::2]), ValueError, "vb "),
        (lambda a, b: (a, a, np.full_like(b, np.nan)), RuntimeError, "nonfinite"),
    ],
)
def test_provider_rejects_incomplete_output(callback, error, message):
    method = atv.scf.RKS("STO-3G", atv.scf.XcFunctional(callback))
    with pytest.raises(error, match=message):
        method.calc_energy(h2_frame())


def test_provider_rejects_nonfinite_mixed_spin_derivative():
    def bad_sigma(a, b, aa, ab, bb):
        return a, a, b, aa, np.full_like(ab, np.inf), bb

    method = atv.scf.UKS("STO-3G", 1, 1, atv.scf.XcFunctional(bad_sigma, "rho_sigma"))
    with pytest.raises(RuntimeError, match="nonfinite"):
        method.calc_forces(h2_frame())


@pytest.mark.parametrize("threads", [1, 4])
def test_callback_exception_and_retry(threads):
    fail = True

    def callback(a, b):
        if fail:
            raise ArithmeticError("failed density batch")
        return exchange(a, b)

    method = atv.scf.RKS("STO-3G", atv.scf.XcFunctional(callback))
    method.set_threads(threads)
    frame = h2_frame()
    with pytest.raises(ArithmeticError, match="failed density batch"):
        method.calc_energy(frame)
    assert frame.meta["energy"] == -314.15
    fail = False
    assert method.calc_energy(frame).converged
