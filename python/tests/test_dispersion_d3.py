"""LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), metal, atomic, newton on.

Periodic 22 x 23 x 24 A, dispersion/d3 <damping> pbe 9 4.5, C O H,
0.5 A skin, run 0 post no, thermo_modify norm no. Columns are pe (= epair),
gather_atoms f by tag, and compute pressure NULL pair times volume / 1.6021765e6.
"""

import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
import molpy
from atomiverse._binding import _cpp

needs_neighbor = pytest.mark.skipif(not hasattr(_cpp._Evaluate, "set_neighbor"), reason="needs ATV_BUILD_NEIGHBOR")

MIXED = [
    [6, 0.35, 4.1, 4.4],
    [8, 21.1, 4.57, 4.83],
    [1, 0.89, 5.03, 4.18],
    [6, 3.8, 2.7, 6.14],
    [8, 7.55, 3.24, 5.6],
    [1, 8.48, 3.48, 5.91],
]
AXIS = [[6, 1, 2, 3], [8, 2.4, 2, 3]]

PINS = {
    ("mixed", "zero"): (
        -0.01418985523672095,
        [
            [0.0027426622027027885, -0.0011892040383116045, 0.001203584846835446],
            [-0.005512833823915534, -0.0018541310772435054, 0.0025724126069786397],
            [0.0077290224556271865, 0.0004889771086042103, -0.0012673431493742486],
            [0.0011243856265885194, 0.003414912563961543, -0.0032554421493648394],
            [-0.005250667512903566, -0.0007394996084046241, 0.0006587971246432129],
            [-0.0008325689480993942, -0.00012105494860601924, 0.00008799072028178997],
        ],
        [
            -0.02962974682329026,
            -0.0044865467534849855,
            -0.0033560938888343096,
            0.008054585918187744,
            -0.009672452621371999,
            0.003966904031704814,
        ],
    ),
    ("mixed", "bj"): (
        -0.034871602425429096,
        [
            [0.00443217660183257, -0.001996377486773379, 0.002313578619045178],
            [0.0012417526803857899, -0.00021130615497711493, 0.00006278012216362494],
            [0.00084359174133737, -0.0008481379738336735, 0.0008837879918765268],
            [-0.001081280106043386, 0.003820296764833227, -0.00392751761201147],
            [-0.0047892474297769605, -0.0006783504479128477, 0.0005716998326831617],
            [-0.000646993487735382, -0.00008612470133621173, 0.00009567104624297814],
        ],
        [
            -0.044569706225692514,
            -0.005599718979237578,
            -0.006170815471535741,
            0.007401844979689941,
            -0.008257120997256605,
            0.005798976241899964,
        ],
    ),
    ("mixed", "zerom"): (
        -0.07102441718502718,
        [
            [-0.015664773759536954, 0.05493150471562648, 0.007734761089680301],
            [0.0448669077635589, -0.016547964820470152, -0.01500931172050183],
            [-0.022902550032062114, -0.04131048783610661, 0.010432133814720334],
            [-0.0009826195441609308, 0.003675351462678689, -0.0038190910114318083],
            [0.009478065644043033, 0.0029969998248755734, 0.0053144407054467905],
            [-0.014795030071841924, -0.0037454033466039964, -0.004652932877913788],
        ],
        [
            -0.12388257099608234,
            -0.051597058975448876,
            -0.01604289163805928,
            0.0021855246715452043,
            0.011654756702914297,
            0.0063086347326808965,
        ],
    ),
    ("mixed", "bjm"): (
        -0.03985710360712025,
        [
            [0.004721030337235268, -0.0021357447229034534, 0.0026211748635513827],
            [0.0014712459429561562, -0.00023366265774070501, -0.00004992831106559814],
            [0.0006901736794086667, -0.0008127422602731443, 0.0008762411816421709],
            [-0.0010104212412725467, 0.004009886468110358, -0.004184706580978917],
            [-0.005275512147396528, -0.0007493679161609464, 0.0006458302798220177],
            [-0.0005965165709310163, -0.00007836891103210844, 0.00009138856702894344],
        ],
        [
            -0.04778568410712896,
            -0.005786467673808334,
            -0.006582638612622675,
            0.007654717573559263,
            -0.008508690012794657,
            0.006037952253891987,
        ],
    ),
    ("axis", "zero"): (
        -0.0000485019230399086,
        [[-0.0002774521090942133, 0, 0], [0.0002774521090942133, 0, 0]],
        [0.0003884329527318986, 0, 0, 0, 0, 0],
    ),
    ("axis", "bj"): (
        -0.011159326254070413,
        [[0.00008733139238811963, 0, 0], [-0.00008733139238811963, 0, 0]],
        [-0.00012226394934336749, 0, 0, 0, 0, 0],
    ),
    ("axis", "zerom"): (
        -0.0360432015041642,
        [[0.05879560481447214, 0, 0], [-0.05879560481447214, 0, 0]],
        [-0.08231384674026099, 0, 0, 0, 0, 0],
    ),
    ("axis", "bjm"): (
        -0.016197469131707515,
        [[0.0003327681762366148, 0, 0], [-0.0003327681762366148, 0, 0]],
        [-0.00046587544673126074, 0, 0, 0, 0, 0],
    ),
}


def _frame(points, reverse=False):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag([22.0, 23.0, 24.0]).tolist()))
    atoms = molpy.Block()
    tags = np.arange(1, len(points) + 1, dtype=np.int32)
    if reverse:
        tags = tags[::-1].copy()
    data = np.asarray(points, dtype=float)[tags - 1]
    for key, col in zip("xyz", data[:, 1:].T, strict=True):
        atoms.insert(key, col.copy())
    atoms.insert("atomic_number", data[:, 0].astype(np.uint64))
    atoms.insert("tag", tags)
    atoms.insert("type_id", np.zeros(len(tags), dtype=np.uint64))
    atoms.insert("mass", np.ones(len(tags)))
    frame["atoms"] = atoms
    return frame


@needs_neighbor
@pytest.mark.parametrize("case,damping", PINS)
@pytest.mark.parametrize("reverse", [False, True])
def test_run_pbe(case, damping, reverse):
    frame = _frame(MIXED if case == "mixed" else AXIS, reverse)
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(9.0, 0.5))
    driver.set_evaluator(atv.potentials.DispersionD3(damping, "pbe", 9.0, 4.5))
    driver.run(frame)
    energy, forces, virial = PINS[case, damping]
    for key in ("energy", "energy_pair"):
        np.testing.assert_allclose(frame.meta[key], energy, rtol=1e-8, atol=0)
    atoms = frame["atoms"]
    f = np.column_stack([atoms["f" + axis] for axis in "xyz"])
    np.testing.assert_allclose(f[np.argsort(atoms["tag"])], forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)


def test_constructor_read_only_defaults():
    term = atv.potentials.DispersionD3()
    assert (term.damping, term.functional, term.cutoff, term.cn_cutoff, term.device) == ("bj", "pbe", 12.0, 6.0, "cpu")
    with pytest.raises(AttributeError):
        term.cutoff = 8.0


@needs_neighbor
@pytest.mark.parametrize("damping", ["zero", "bj", "zerom", "bjm"])
@pytest.mark.parametrize("distance", [9.0, 10.0])
def test_run_hard_cutoff(damping, distance):
    frame = _frame([[6, 1, 2, 3], [8, 1 + distance, 2, 3]])
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(9.0, 0.5))
    driver.set_evaluator(atv.potentials.DispersionD3(damping, cutoff=9.0))
    driver.run(frame)
    assert frame.meta["energy"] == frame.meta["energy_pair"] == 0
    for axis in "xyz":
        np.testing.assert_array_equal(frame["atoms"]["f" + axis], 0)
    np.testing.assert_array_equal(frame.meta["stress"], 0)


@needs_neighbor
@pytest.mark.parametrize("skin", [0.0, 0.5])
@pytest.mark.parametrize(
    "cutoff,energy,fx,xx",
    [
        # Same reference deck, pair_coeff * * C, dispersion/d3 bj pbe <cutoff> 2.
        (2.0, -0.028047213168243115, 2.8444552235215694e-05, -5.688910447043138e-05),
        (2.5, -0.04313818782830868, 0.0011222124977035832, -0.0022444249954071665),
    ],
)
def test_run_coordination_boundary(skin, cutoff, energy, fx, xx):
    # The end pair counts toward CN but has no CN derivative. With a 2 A
    # dispersion cutoff it affects only the two shorter interactions.
    frame = _frame([[6, x, 2, 3] for x in (0, 1, 2)])
    list_cutoff = cutoff if skin else 2.5
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(list_cutoff, skin))
    driver.set_evaluator(atv.potentials.DispersionD3(cutoff=cutoff, cn_cutoff=2.0))
    driver.run(frame)
    np.testing.assert_allclose(frame.meta["energy_pair"], energy, rtol=1e-8, atol=0)
    atoms = frame["atoms"]
    forces = atoms["fx"][np.argsort(atoms["tag"])]
    np.testing.assert_allclose(forces[[0, 2]], [fx, -fx], rtol=1e-8, atol=0)
    # Reflection symmetry leaves only summation roundoff at the centre.
    assert abs(forces[1]) <= np.finfo(float).eps * fx
    np.testing.assert_array_equal(atoms["fy"], 0)
    np.testing.assert_array_equal(atoms["fz"], 0)
    np.testing.assert_allclose(frame.meta["stress"], [xx, 0, 0, 0, 0, 0], rtol=1e-8, atol=0)


@needs("ATV_BUILD_MD")
def test_md_retains_evaluator_with_short_coordination_cutoff():
    # Same axis deck and BJ fit, changing only the CN cutoff to 1.25 A.
    frame = _frame(AXIS)
    driver = atv.md.MD(units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(9.0, 0.5))
    driver.set_evaluator(atv.potentials.DispersionD3(cutoff=9.0, cn_cutoff=1.25))
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    driver.run(frame, 0)
    np.testing.assert_allclose(frame.meta["energy_pair"], -0.01315946864909881, rtol=1e-8, atol=0)
    atoms = frame["atoms"]
    np.testing.assert_allclose(
        atoms["fx"][np.argsort(atoms["tag"])], [0.00018532111666911993, -0.00018532111666911993], rtol=1e-8, atol=0
    )


@needs_neighbor
@pytest.mark.parametrize(
    "points,damping,energy,fx",
    [
        # Same settings with pair_coeff * * Ra Pu H. The original heavy-element fit.
        ([[88, 1, 2, 3], [94, 3.9, 2, 3]], "zero", -0.001328617915425551, -0.003668679798417239),
        ([[88, 1, 2, 3], [94, 3.9, 2, 3]], "bj", -0.061008723819342386, 0.0005048839999795742),
        # Dense H cluster with high CN and unnormalized weights below the floor.
        (
            [[1, 4 + 0.55 * i, 4 + 0.55 * j, 4 + 0.55 * k] for i in range(3) for j in range(2) for k in range(2)],
            "bj",
            -0.15837628190084438,
            0.0001387045910528229,
        ),
    ],
)
def test_run_reference_states(points, damping, energy, fx):
    frame = _frame(points)
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(9.0, 0.5))
    driver.set_evaluator(atv.potentials.DispersionD3(damping, cutoff=9.0, cn_cutoff=4.5))
    driver.run(frame)
    np.testing.assert_allclose(frame.meta["energy_pair"], energy, rtol=1e-8, atol=0)
    atoms = frame["atoms"]
    np.testing.assert_allclose(atoms["fx"][np.argmin(atoms["tag"])], fx, rtol=1e-8, atol=0)


@needs_neighbor
def test_run_requires_list_including_coordination_boundary():
    frame = _frame([[6, x, 2, 3] for x in (0, 1, 2)])
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(2.0, 0.0))
    driver.set_evaluator(atv.potentials.DispersionD3(cutoff=2.0, cn_cutoff=2.0))
    with pytest.raises(RuntimeError, match="positive skin"):
        driver.run(frame)


@needs_neighbor
@pytest.mark.parametrize("cutoff", [None, 8.5])
def test_run_requires_covering_list(cutoff):
    driver = atv.Evaluate(units="metal")
    if cutoff is not None:
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 1.0))
    driver.set_evaluator(atv.potentials.DispersionD3(cutoff=9.0))
    with pytest.raises((ValueError, RuntimeError), match=r"(?i)neighbor|cutoff"):
        driver.run(_frame(AXIS))


@needs_neighbor
@pytest.mark.parametrize(
    "points,message",
    [
        ([[95, 1, 2, 3], [8, 2, 2, 3]], "atomic_number"),
        ([[6, 1, 2, 3], [6, 1, 2, 3]], "distinct"),
    ],
)
def test_run_rejects_invalid_sites(points, message):
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(9.0, 0.5))
    driver.set_evaluator(atv.potentials.DispersionD3(cutoff=9.0))
    with pytest.raises((ValueError, RuntimeError), match=message):
        driver.run(_frame(points))


@needs_neighbor
def test_run_rejects_missing_species_even_with_types():
    frame = molpy.Frame(
        {
            "atoms": {
                "x": np.array([1.0, 2.4]),
                "y": np.full(2, 2.0),
                "z": np.full(2, 3.0),
                "type_id": np.array([6, 8], dtype=np.uint64),
                "tag": np.array([1, 2], dtype=np.int32),
            }
        },
        meta={"units_style": "metal"},
        box=molpy.Box.cube(28),
    )
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(12.0, 0.5))
    driver.set_evaluator(atv.potentials.DispersionD3())
    with pytest.raises((ValueError, RuntimeError), match="atomic_number"):
        driver.run(frame)


@needs_neighbor
def test_run_rejects_nonmetal_units():
    frame = _frame(AXIS)
    frame.meta["units_style"] = "real"
    driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(12.0, 0.5))
    driver.set_evaluator(atv.potentials.DispersionD3())
    with pytest.raises((ValueError, RuntimeError), match="metal"):
        driver.run(frame)
