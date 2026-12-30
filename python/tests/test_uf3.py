"""UF3 unified tables through public evaluators."""

import itertools

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse._binding import _cpp

needs_neighbor = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")

labels = ("Si", "C")
pairs = list(itertools.combinations_with_replacement(labels, 2))


def row(seq):
    return " ".join(map(str, seq))


def knots(R, n):
    return [0] * 4 + [R * i / n for i in range(1, n)] + [R] * 4


xyz = [(0.5, 3.0, 3.0), (14.5, 3.4, 3.3), (1.95, 5.65, 4.09)]


def model(mode, body, zero, transpose=False):
    h = "#UF3 POT UNITS: metal"
    lines = []
    for t, (a, b) in enumerate(pairs, 1):
        c = [0 if zero else t * (13 - q) ** 2 / 200 for q in range(12)] + [0] * 3
        lines += [h, f"2B {a} {b} 0 3 {mode}", "6 19", row(knots(6, 12)), "15", row(c), "#"]
    if body == 3:
        for s, i in enumerate(labels, 1):
            for t, pair in enumerate(pairs, 1):
                j, k = pair
                A, B, C = knots(4, 8), knots(4, 8), knots(8, 16)
                if mode == "nk":
                    A[7] = 1.875
                    B[7] = 2.125 if j != k else 1.875
                    C[11] = 4.125
                swap = transpose and j != k
                if swap:
                    j, k, A, B = k, j, B, A
                lines += [h, f"3B {i} {j} {k} 0 3 {mode}", "8 4 4 23 15 15", row(C), row(B), row(A), "11 11 19"]
                for u, v in itertools.product(range(11), repeat=2):
                    a, b = (v, u) if swap else (u, v)
                    lines.append(
                        row(
                            (s + 2 * t + 3 * a + (3 if j == k else 7) * b + 2 * c + a * b + b * a * c) / 4096
                            if a < 8 and b < 8 and c < 16
                            else 0
                            for c in range(19)
                        )
                    )
                lines.append("#")

    return "\n".join(lines) + "\n"


# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units metal, newton on,
# periodic cube 16, pair_style uf3 3, pair_coeff * * model Si C.
# run 0 with xyz below, pe = epair, gather_atoms f, p_ij * vol / 1602176.5.
PINS = [
    (
        "uk",
        1.582430815535129,
        [
            0.011010729634080896,
            -0.5594053070463944,
            -0.24945539623553675,
            -0.5151172734011944,
            -0.0923761554797395,
            -0.009632065549062936,
            0.5041065437671135,
            0.651781462526134,
            0.2590874617845997,
        ],
        [
            1.761189035264703,
            1.6902704135023598,
            0.2795157136804947,
            1.129835431622373,
            0.3949409506857955,
            0.6827289475095643,
        ],
    ),
    (
        "nk",
        1.5828027221178842,
        [
            0.01096676980691108,
            -0.5599761073735906,
            -0.24970656311949319,
            -0.5152251430815582,
            -0.09224036992854648,
            -0.00956509200627036,
            0.5042583732746471,
            0.652216477302137,
            0.25927165512576356,
        ],
        [
            1.7616249274113542,
            1.6914775168792444,
            0.2797365764852011,
            1.1301946319451917,
            0.3950740839448979,
            0.6832438492807655,
        ],
    ),
]


def cluster(order, numbers=(14, 14, 6)):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(16)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for key, col in zip("xyz", np.array(xyz)[order].T, strict=True):
        atoms.insert(key, col.copy())
        atoms.insert("v" + key, np.zeros(len(order)))
    atoms.insert("tag", np.array(order, dtype=np.int32) + 1)
    carbon = np.array(numbers if numbers is not None else (14, 14, 6))[order] == 6
    atoms.insert("type_id", carbon.astype(np.uint64))
    if numbers is not None:
        atoms.insert("atomic_number", np.array(numbers, dtype=np.uint64)[order])
    atoms.insert("mass", np.where(carbon, 12.011, 28.0855))
    frame["atoms"] = atoms
    return frame


@needs_neighbor
@pytest.mark.parametrize("mode,energy,forces,virial", PINS)
@pytest.mark.parametrize("transpose", [False, True])
def test_run(mode, energy, forces, virial, transpose):
    frame = cluster([0, 1, 2])
    term = atv.potentials.UF3(model(mode, 3, False, transpose), {14: "Si", 6: "C"}, threebody=True)
    driver = atv.Evaluate(units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
    driver.set_evaluator(term).run(frame)
    for key in ("energy", "energy_pair"):
        np.testing.assert_allclose(frame.meta[key], energy, rtol=1e-8, atol=0)
    atoms = frame["atoms"]
    f = np.column_stack([atoms[key] for key in ("fx", "fy", "fz")])[np.argsort(atoms["tag"])]
    np.testing.assert_allclose(f.ravel(), forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)


@needs_neighbor
def test_run_requires_list_and_mapped_species():
    term = atv.potentials.UF3(model("uk", 3, False), {14: "Si", 6: "C"})
    with pytest.raises(RuntimeError, match="neighbor"):
        atv.Evaluate(units="metal").set_evaluator(term).run(cluster([0, 1]))
    for numbers in (None, (14, 8, 6)):
        driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(6.0, 0.3))
        with pytest.raises((RuntimeError, ValueError, IndexError), match="atomic_number"):
            driver.set_evaluator(term).run(cluster([0, 1], numbers))


@needs_neighbor
def test_run_excludes_zero_pair_dimer():
    term = atv.potentials.UF3(model("nk", 3, True), {14: "Si", 6: "C"})
    frame = cluster([0, 1])
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(6.0, 0.3))
    driver.set_evaluator(term).run(frame)
    assert frame.meta["energy"] == frame.meta["energy_pair"] == 0
    np.testing.assert_array_equal(frame.meta["stress"], np.zeros(6))
    for key in ("fx", "fy", "fz"):
        np.testing.assert_array_equal(frame["atoms"][key], np.zeros(2))


def test_constructor_rejects_inconsistent_triplet_blocks():
    text = model("uk", 3, False)
    marker = "3B Si Si Si 0 3 uk"
    prefix, block = text.split(marker)
    lines = block.splitlines()
    for idx, change in [(1, "8 4 3 23 15 15"), (5, "11 11 18"), (7, "0 " * 19)]:
        broken = lines.copy()
        broken[idx] = change
        with pytest.raises(ValueError, match="UF3"):
            atv.potentials.UF3(prefix + marker + "\n".join(broken) + "\n", {14: "Si", 6: "C"})


@pytest.fixture
def silicon_pair():
    return atv.potentials.UF3(model("nk", 3, False), {14: "Si"}, threebody=False)


def test_pair_selection_ignores_unselected_tables(silicon_pair):
    assert silicon_pair.device == "cpu"
    assert silicon_pair.neighbor_cutoff == 6


@needs_neighbor
def test_run_selected_pair(silicon_pair):
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(6.0, 0.3))
    frame = cluster([0, 1])
    driver.set_evaluator(silicon_pair).run(frame)
    # The first two atoms above with the uk table and pair_style uf3 2.
    np.testing.assert_allclose(frame.meta["energy"], 0.6237879831850943, rtol=1e-8, atol=0)
