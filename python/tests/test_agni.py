"""AGNI through the public driver slots."""

import gc

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

needs_neighbor = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")

# LAMMPS 22 Jul 2025 Update 4. Periodic 20 A cube, units metal, one type,
# pair_style agni, neighbor 0.3 bin, run 0, gather_atoms("f", 1, 3) in eV/A.
XYZ = [[0.55, 4.25, 5.1], [18.1, 5.3, 4.35], [2.9, 3.8, 6.75], [1.4, 6.85, 6.2], [4.8, 5.7, 4.9]]
CENTRES = [(0.2, -0.3), (-0.45, 0.1), (0.05, 0.25)]
MIXED = {
    1: [
        1.0372542428775193,
        0.943571484027805,
        0.9918972217274921,
        0.943324016085345,
        1.0689482569248148,
        1.0099272700814588,
        1.0834364312704128,
        0.9719924189958246,
        1.1007568755757702,
        1.039370684568866,
        1.117626038346342,
        1.065249812845678,
        1.072298036360521,
        1.0581935685424413,
        1.0095891835547317,
    ],
    2: [
        1.044999780761101,
        1.041895121940796,
        1.0435336232555885,
        1.036941318224953,
        1.038521738016626,
        1.0379807096888733,
        1.0357865392293482,
        1.0460865290823735,
        1.0304540375028663,
        1.038803392228995,
        1.028031087616891,
        1.036157453212839,
        1.0336569516835505,
        1.0346326018889418,
        1.0420976926709813,
    ],
}
# Unit weights isolate each kernel. Log differences with centres +/-0.5
# along a feature recover that feature for sigma=1. Pins below are for tag 1.
KERNEL = {
    1: [
        [0.9365340254918395, 0.900493898112179, 0.9205397160045847],
        [0.8997121997067886, 0.9504881449717749, 0.9276976692309633],
        [0.9682708622747696, 0.9496386682907006, 0.961350493271004],
    ],
    2: [
        [0.9405710273633162, 0.9446638058222087, 0.9428515969267831],
        [0.8953918420764135, 0.9005973184925694, 0.8982556039383217],
        [0.9665103958560155, 0.9570772545513736, 0.9617990935994583],
    ],
}
FEATURE = {
    1: [
        [-0.0009952600167743852, -0.14840334685133846, -0.07595326038261101],
        [0.0012304030825999873, -0.0029496862438017912, -0.0009346821824599005],
    ],
    2: [
        [0.007625572308304851, -0.01408912827474415, -0.0036268789089159287],
        [-0.0075477747610145085, -0.03919701536085082, -0.023904258705459702],
    ],
}


def _term(gen, centres=CENTRES, weights=(1.25, -0.8, 0.43), bias=0.17):
    radial = "eta 0.125 0.6" if gen == 1 else "eta 2 3\ngwidth 0.45"
    text = f"""n_elements 1
element Al
interaction Al
generation {gen}
{radial}
Rc 5
n_train {len(centres)}
sigma 1
b {bias}
endVar
"""
    for i, ((u, v), w) in enumerate(zip(centres, weights, strict=True)):
        index = f"{i} " if gen == 1 else ""
        text += f"{index}{u} {v} 0 {w}\n"
    return atv.potentials.AGNI(text, {13: "Al"})


def _frame(xyz=XYZ, number=13, units="metal", length=20):
    f = molpy.Frame()
    f.box = molpy.Box.cube(length)
    f.meta["units_style"] = units
    a = molpy.Block()
    n = len(xyz)
    for key, col in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        a.insert(key, col.copy())
        a.insert("v" + key, np.zeros(n))
    a.insert("mass", np.full(n, 26.9815385))
    a.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    a.insert("type_id", np.zeros(n, dtype=np.uint64))
    if number is not None:
        a.insert("atomic_number", np.full(n, number, dtype=np.uint64))
    f["atoms"] = a
    return f


def _forces(driver, f, md=False):
    if md:
        driver.run(f, 0)
    else:
        driver.run(f)
    a = f["atoms"]
    return np.column_stack([a["f" + key] for key in "xyz"])[np.argsort(a["tag"])]


@needs_neighbor
@pytest.mark.parametrize("gen", [1, 2])
@pytest.mark.parametrize("md", [False, pytest.param(True, marks=needs("ATV_BUILD_MD"))])
def test_set_evaluator_retains_model_and_matches_periodic_forces(gen, md):
    driver = atv.md.MD(device="cpu", units="metal") if md else atv.Evaluate(units="metal")
    if md:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    term = _term(gen)
    assert term.device == "cpu"
    assert term.neighbor_cutoff == 5
    driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
    driver.set_evaluator(term)
    del term
    gc.collect()
    np.testing.assert_allclose(_forces(driver, _frame(), md).ravel(), MIXED[gen], rtol=1e-8, atol=0)


@needs_neighbor
@pytest.mark.parametrize("gen", [1, 2])
def test_run_isolates_kernels_and_directional_features(gen):
    def probe(centres, index):
        driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(5, 0.3))
        driver.set_evaluator(_term(gen, centres, np.eye(3)[index], 0))
        return _forces(driver, _frame())[0]

    for t, expected in enumerate(KERNEL[gen]):
        np.testing.assert_allclose(probe(CENTRES, t), expected, rtol=1e-8, atol=0)
    for k, expected in enumerate(FEATURE[gen]):
        h = 0.5 * np.eye(2)[k]
        centres = [h, -h, (0, 0)]
        value = np.log(probe(centres, 0)) - np.log(probe(centres, 1))
        np.testing.assert_allclose(value, expected, rtol=1e-8, atol=0)


@needs_neighbor
@pytest.mark.parametrize("distance", [0, 5, 5.15, 8])
def test_run_predicts_at_zero_fingerprint(distance):
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(5, 0.3))
    driver.set_evaluator(_term(2, [(0, 0)], [2], -0.5))
    f = _frame([[1, 4, 5], [1 + distance, 4, 5]])
    np.testing.assert_array_equal(_forces(driver, f), np.full((2, 3), 1.5))


@pytest.mark.parametrize("cutoff", [None, pytest.param(4.9, marks=needs_neighbor)])
def test_run_requires_covering_list(cutoff):
    driver = atv.Evaluate(units="metal")
    if cutoff:
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 0.3))
    with pytest.raises((RuntimeError, ValueError), match=r"(?i)neighbor|cutoff"):
        driver.set_evaluator(_term(1)).run(_frame())


@needs_neighbor
@pytest.mark.parametrize("number", [None, 14])
def test_run_checks_species(number):
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(5, 0.3))
    with pytest.raises((ValueError, RuntimeError, IndexError), match="atomic_number"):
        driver.set_evaluator(_term(2)).run(_frame(number=number))


@needs_neighbor
def test_run_requires_metal_units():
    driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(5, 0.3))
    with pytest.raises(ValueError, match="metal"):
        driver.set_evaluator(_term(2)).run(_frame(units="real"))


@needs_neighbor
def test_run_accumulates_across_neighbor_tiles():
    # Identical neighbours at 4 Å each contribute the same radial weight.
    count = 301
    f = _frame([[2, 4, 5]] + [[6, 4, 5]] * count)
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(5, 0.3))
    driver.set_evaluator(_term(1, [(0, 0)], [1], 0))
    v = count * 0.5 * (1 + np.cos(4 * np.pi / 5)) * np.exp(-np.array([0.125, 0.6]) * 4**2)
    pin = np.exp(-0.5 * (v @ v))
    np.testing.assert_allclose(_forces(driver, f)[0], [pin, 1, 1], rtol=1e-8, atol=0)


@needs_neighbor
def test_set_evaluator_preserves_other_energy_and_virial():
    # Two-body Tersoff dimer with b=1, repulsion 30 exp(-2r), attraction 5 exp(-r).
    f = _frame([[2, 4, 5], [4, 4, 5]])
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(5, 0.3))
    driver.set_evaluator(atv.potentials.Tersoff("Al Al Al 3 1 0.6 2 1 -0.4 1 1 1 5 3 0.25 2 30", {13: "Al"}))
    driver.set_evaluator(_term(1, [(0, 0)], [0], 0.17))
    force = _forces(driver, f)
    repulsion, attraction = 30 * np.exp(-4), 5 * np.exp(-2)
    radial = 2 * repulsion - attraction
    np.testing.assert_allclose(force[:, 0], [0.17 - radial, 0.17 + radial], rtol=1e-8, atol=0)
    np.testing.assert_allclose(f.meta["energy"], repulsion - attraction, rtol=1e-8, atol=0)
    np.testing.assert_allclose(f.meta["stress"], [2 * radial, 0, 0, 0, 0, 0], rtol=1e-8, atol=0)
