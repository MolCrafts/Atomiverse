"""UF3 unified tables through public evaluators."""

import itertools

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

labels = ("Si", "C")
pairs = list(itertools.combinations_with_replacement(labels, 2))


def row(seq):
    return " ".join(map(str, seq))


def knots(R, n):
    return [0] * 4 + [R * i / n for i in range(1, n)] + [R] * 4


xyz = [(0.5, 3.0, 3.0), (14.5, 3.4, 3.3), (1.95, 5.65, 4.09)]


def model(mode, body, zero):
    h = "#UF3 POT UNITS: metal"
    lines = []
    for t, (a, b) in enumerate(pairs, 1):
        c = [0 if zero else t * (13 - q) ** 2 / 200 for q in range(12)] + [0] * 3
        lines += [h, f"2B {a} {b} 0 3 {mode}", "6 19", row(knots(6, 12)), "15", row(c), "#"]
    if body == 3:
        for s, i in enumerate(labels, 1):
            for t, (j, k) in enumerate(pairs, 1):
                A, B, C = knots(4, 8), knots(4, 8), knots(8, 16)
                if mode == "nk":
                    A[7] = 1.875
                    B[7] = 2.125 if j != k else 1.875
                    C[11] = 4.125
                lines += [h, f"3B {i} {j} {k} 0 3 {mode}", "8 4 4 23 15 15", row(C), row(B), row(A), "11 11 19"]
                for a in range(11):
                    for b in range(11):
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
# periodic cube 16, pair_style uf3 body, pair_coeff * * model Si C.
# run 0 with xyz below, pe = epair, gather_atoms f, p_ij * vol / 1602176.5.
PINS = [
    (
        "uk",
        2,
        False,
        3,
        1.5201731611105114,
        [
            0.10421279739474712,
            -0.42931116076483344,
            -0.19728929926271313,
            -0.5433800032161791,
            -0.09389562638588834,
            -0.008582252014369015,
            0.439167205821432,
            0.5232067871507218,
            0.20587155127708215,
        ],
        [
            1.723552454873434,
            1.3489397353950576,
            0.22182531528770882,
            0.9464410941403232,
            0.31567825338050715,
            0.5421267100785202,
        ],
    ),
    (
        "uk",
        2,
        False,
        2,
        0.6237879831850943,
        [
            0.30566840006975793,
            -0.06113368001395157,
            -0.04585026001046366,
            -0.30566840006975793,
            0.06113368001395157,
            0.04585026001046366,
        ],
        [
            0.6113368001395159,
            0.02445347200558065,
            0.013755078003139104,
            -0.12226736002790314,
            -0.0917005200209273,
            0.018340104004185454,
        ],
    ),
    (
        "uk",
        3,
        False,
        3,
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
        "uk",
        3,
        True,
        3,
        0.06225765442461757,
        [
            -0.09320206776066622,
            -0.13009414628156105,
            -0.05216609697282362,
            0.02826272981498467,
            0.0015194709061488437,
            -0.0010498135346939225,
            0.06493933794568155,
            0.1285746753754122,
            0.05321591050751754,
        ],
        [
            0.03763658039126891,
            0.3413306781073019,
            0.057690398392785926,
            0.18339433748205003,
            0.07926269730528827,
            0.14060223743104389,
        ],
    ),
    (
        "nk",
        3,
        False,
        3,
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
    (
        "nk",
        3,
        True,
        3,
        0.0626295610073729,
        [
            -0.09324602758783604,
            -0.1306649466087572,
            -0.05241726385678007,
            0.02815486013462091,
            0.0016552564573418744,
            -0.0009828399919013437,
            0.06509116745321512,
            0.12900969015141533,
            0.053400103848681414,
        ],
        [
            0.03807247253792011,
            0.34253778148418745,
            0.05791126119749234,
            0.1837535378048685,
            0.07939583056439074,
            0.14111713920224525,
        ],
    ),
]


@pytest.mark.parametrize("mode,body,zero,n,energy,forces,virial", PINS)
def test_evaluate_run(mode, body, zero, n, energy, forces, virial):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(16)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for key, col in zip("xyz", np.array(xyz[:n]).T, strict=True):
        atoms.insert(key, col.copy())
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    atoms.insert("type_id", np.array([0, 0, 1][:n], dtype=np.uint64))
    atoms.insert("atomic_number", np.array([14, 14, 6][:n], dtype=np.uint64))
    frame["atoms"] = atoms
    term = atv.potentials.UF3(model(mode, body, zero), {14: "Si", 6: "C"}, threebody=body == 3)
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
    driver.set_evaluator(term).run(frame)
    for key in ("energy", "energy_pair"):
        np.testing.assert_allclose(frame.meta[key], energy, rtol=1e-8, atol=0)
    f = np.column_stack([frame["atoms"][key] for key in ("fx", "fy", "fz")])
    np.testing.assert_allclose(f.ravel(), forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)
