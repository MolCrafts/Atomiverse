"""Local driver ownership, validation and shell weights for screened charges."""

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

# Looked up when a test runs: a build may lack a module.
_DRIVERS = {
    "Evaluate": lambda: atv.Evaluate,
    "MD": lambda: atv.md.MD,
    "Minimize": lambda: atv.minimizer.Minimize,
}


@pytest.fixture(params=[atv.potentials.pair.CoulDSF, atv.potentials.pair.CoulWolf])
def style(request):
    return request.param


@pytest.mark.parametrize(
    "options",
    [
        {"alpha": -1},
        {"alpha": np.inf},
        {"cutoff": 0},
        {"cutoff": np.nan},
        {"s12": -0.1},
        {"s13": 1.1},
        {"s14": np.nan},
        {"coulomb": 0},
        {"coulomb": -1},
        {"coulomb": np.inf},
        {"coulomb": np.nan},
    ],
)
def test_constructor_rejects_invalid_parameters(style, options):
    with pytest.raises(ValueError, match=r"alpha >= 0|shell weights|Coulomb constant"):
        style(**({"alpha": 0, "cutoff": 4} | options))


@pytest.mark.parametrize(
    "driver",
    [
        "Evaluate",
        pytest.param("MD", marks=needs("ATV_BUILD_MD")),
        pytest.param("Minimize", marks=needs("ATV_BUILD_MINIMIZER")),
    ],
)
def test_run_requires_charges(style, driver, bonded_frame):
    sim = _DRIVERS[driver]()(units="lj")
    if driver == "MD":
        sim.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    elif driver == "Minimize":
        sim.set_optimizer(atv.minimizer.LBFGS(memory=5, alpha0=0.01, max_ls=10))
    if driver != "Evaluate" or hasattr(_cpp._Evaluate, "set_neighbor"):
        sim.set_neighbor(atv.neighbor.NeighborList(4, 0.5))
    assert sim.set_evaluator(style(0.2, 4)) is sim
    with pytest.raises(RuntimeError, match="charge"):
        sim.run(bonded_frame, *(() if driver == "Evaluate" else (1,)))


@pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")
def test_run_reuses_parameters_and_refreshes_self_energy(style, bonded_frame):
    # The only charged bond has length exactly one, at the cutoff.
    term = style(alpha=0, cutoff=1, coulomb=2)
    first, second = [
        atv.Evaluate(units="lj").set_neighbor(atv.neighbor.NeighborList(1, 0.5)).set_evaluator(term) for _ in range(2)
    ]
    del term
    for sim, q in ((first, 1.0), (second, 2.0), (first, 3.0)):
        bonded_frame["atoms"].insert("charge", np.array([q, -q, 0.0, 0.0]))
        sim.run(bonded_frame)
        expected = -4 if style is atv.potentials.pair.CoulDSF else -2
        assert bonded_frame.meta["energy"] == pytest.approx(expected * q * q)
        np.testing.assert_array_equal(bonded_frame["atoms"]["fx"], 0)


@pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")
def test_run_excludes_only_bare_coulomb(style, bonded_frame):
    bonded_frame["atoms"].insert("charge", np.array([1.0, -1.0, 0.0, 0.0]))
    energies = []
    for weight in (1.0, 0.0):
        sim = atv.Evaluate(units="lj").set_neighbor(atv.neighbor.NeighborList(4, 0.5))
        sim.set_evaluator(style(0.32, 4, s12=weight)).run(bonded_frame)
        energies.append(bonded_frame.meta["energy"])
    assert energies[1] - energies[0] == pytest.approx(1.0)
    assert bonded_frame["atoms"]["fx"][0] != 0


@pytest.fixture(params=["Evaluate", "MD"])
def cuda_driver(request):
    sim = _DRIVERS[request.param]()(device="cuda", units="lj")
    if request.param == "MD":
        sim.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    sim.set_neighbor(atv.neighbor.NeighborList(4, 0.5))
    return sim, (0,) if request.param == "MD" else ()


@pytest.mark.skipif(not hasattr(_cpp, "_CudaMD"), reason="needs ATV_BUILD_CUDA and MD")
def test_cuda_requires_charges(style, cuda_driver, bonded_frame):
    sim, steps = cuda_driver
    sim.set_evaluator(style(0.2, 4))
    with pytest.raises(RuntimeError, match="charge"):
        sim.run(bonded_frame, *steps)


@pytest.mark.skipif(not hasattr(_cpp, "_CudaMD"), reason="needs ATV_BUILD_CUDA and MD")
@pytest.mark.parametrize("shell", [1, 2, 3])
def test_cuda_owns_shell_weights_and_refreshes_charges(style, cuda_driver, bonded_frame, shell):
    sim, steps = cuda_driver
    # In the right-angled chain, site j is sqrt(j) from site zero.
    bonds = molpy.Block()
    for key, start in (("atomi", 0), ("atomj", 1)):
        bonds.insert(key, np.arange(start, start + 3, dtype=np.uint64))
    bonds.insert("type_id", np.zeros(3, dtype=np.uint64))
    bonded_frame["bonds"] = bonds
    weights = [1.0] * 3
    weights[shell - 1] = 0.25
    assert sim.set_evaluator(style(0, 4, *weights, coulomb=2)) is sim
    for q in (1.0, 2.0):
        charges = np.zeros(4)
        charges[0], charges[shell] = q, -q
        bonded_frame["atoms"].insert("charge", charges)
        sim.run(bonded_frame, *steps)
        # Opposite charges cancel the constant shift against the self terms.
        r = np.sqrt(shell)
        expected = -2 * q**2 * (0.25 / r + (r / 16 if style is atv.potentials.pair.CoulDSF else 0))
        assert bonded_frame.meta["energy"] == pytest.approx(expected)
    with pytest.raises(RuntimeError, match="already run"):
        sim.set_evaluator(style(0, 4))
