"""Short-range Gaussian wells on periodic frames."""

import atomiverse as atv
import molpy
import numpy as np
import pytest

Gauss = atv.potentials.pair.Gauss


def _frame(xyz, types, charge=None):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag([12.0, 13.0, 14.0]).tolist()))
    atoms = molpy.Block()
    for key, column in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("tag", np.arange(1, len(xyz) + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(len(xyz)))
    if types is not None:
        atoms.insert("type_id", np.array(types, dtype=np.uint64))
    if charge is not None:
        atoms.insert("charge", np.asarray(charge, dtype=float))
    frame["atoms"] = atoms
    return frame


def _evaluate(frame, pair):
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3)).set_evaluator(pair).run(frame)


# LAMMPS 22 Jul 2025 (2025.7.22.4.0), units lj, periodic 12 x 13 x 14,
# atom_style atomic, unit masses, zero velocities, coordinates and types below
# (one-based in the input). pair_style gauss 2.75, pair_coeff rows below,
# pair_modify mix as indicated, shift no/yes, tail no, neighbor 0.3 bin,
# thermo_modify norm no, run 0. Each row holds pe = epair for both shifts,
# then the common f by tag and vol * p{xx,yy,zz,xy,xz,yz}.
# fmt: off
_PINS = [
    ("geometric", [1.1, 0.72, 1.5], (-1.3612170283410152, -0.8013803607664399),
     [-0.2098152535957588, 1.1670513479840274, 0.12168227384258429,
      0.427827122584781, -0.40461258619718393, -0.3715014496428497,
      -0.9624621897810297, -0.048487566462187395, 0.39158000170463253,
      0.28089518459594087, -0.31461152283912586, -0.2619745351363213,
      0.4635551361960666, -0.3993396724855304, 0.1202137092319542,
      0.0, 0.0, 0.0],
     [-1.905000015087478, -1.6249078324653303, -0.5373782119581159,
      0.5348013516968118, 0.5018733989088189, -0.1530095137718267]),
    ("geometric", [1.1, 0.72, 3.25], (-1.7760352803581625, -1.6471937430583103),
     [-0.15815510540038302, 1.269946760776597, 0.1510495540375263,
      0.39508540803605285, -0.10641967863271651, -0.7227845958104651,
      -0.9122791045316041, -0.14822005252694115, 0.57743548809146,
      0.07267692629703917, -0.46994918175842737, -0.37898950043434476,
      0.7536658533758482, -0.622513403457829, 0.5349970209033386,
      -0.15099397777695325, 0.07715555559931696, -0.16170796678751517],
     [-2.606809255811119, -2.214552816744143, -1.2396062203179021,
      0.5431371258750823, 0.08845998711839603, 0.20125153472097604]),
    ("geometric", [-1.1, 0.72, 3.25], (0.3660499406774684, 0.48612746255886274),
     [0.6414804670274763, 0.3116927111759489, -0.6601482303678669,
      -0.4423870316851018, 0.04965773025385778, 0.7322449205402748,
      -0.49815652948762246, -0.6347400744545442, -0.30876423022502775,
      -0.02537530264799029, 0.5267111301372861, 0.369529175704535,
      0.1734444190162849, -0.17616594151323167, -0.2945696024394302,
      0.15099397777695325, -0.07715555559931696, 0.16170796678751517],
     [-0.14010731359275372, 0.12101166088028648, 1.021005870568488,
      -0.5523705860359238, -0.03492716646951555, 0.47750769828789624]),
    ("geometric", [1.1, 1.43, 3.25], (-0.966881400071488, -0.842419445345655),
     [-0.10184547420279089, 1.084707885774831, 0.03451866138688592,
      0.2873893780759551, -0.21455237496653004, -0.39819131058935076,
      -0.804324814130253, -0.2532365074755086, 0.2702814023206541,
      0.10783533735519757, -0.13672985153290215, -0.13355649978220216,
      0.5287593578165961, -0.4916863825143899, 0.24835226571349922,
      -0.01781378491470487, 0.011497230714499807, -0.021404519049486297],
     [-1.8041923992582785, -1.5042161498393916, -0.5458894343131513,
      0.3564568243896862, 0.23948495428151315, 0.1669351835960911]),
    ("geometric", [0.0, 0.72, 3.25], (-0.704992669840347, -0.5805331402497238),
     [0.24166268081354664, 0.790819735976273, -0.2545493381651703,
      -0.023650811824524453, -0.028380974189429344, 0.004730162364904891,
      -0.7052178170096133, -0.3914800634907426, 0.1343356289332161,
      0.023650811824524453, 0.028380974189429344, -0.004730162364904891,
      0.4635551361960666, -0.3993396724855304, 0.1202137092319542,
      0.0, 0.0, 0.0],
     [-1.3734582847019356, -1.0467705779319283, -0.10930017487470692,
      -0.004616730080420073, 0.026766410324440493, 0.33937961650443627]),
    ("geometric", None, (0.3338777297467123, 0.4032643688825052),
     [0.7138436084361053, 0.28971634142542113, -0.6815542064152644,
      -0.4731453420773013, 0.07623723107352476, 0.7748953828237813,
      -0.48875186122669434, -0.6564392056495885, -0.31376623238360324,
      -0.04536312550609217, 0.5342344783779494, 0.37848628417083474,
      0.17455772332139682, -0.16450951385891646, -0.30333333570446436,
      0.11885899705258564, -0.07923933136839043, 0.14527210750871578],
     [-0.19284970346511898, 0.1473597203344228, 1.0408430833337254,
      -0.6137299000868016, -0.09786492751120124, 0.49716632649234715]),
    ("arithmetic", None, (0.42548577419621914, 0.48114054937965517),
     [0.7109844587047687, 0.2764312755487701, -0.6840516820064051,
      -0.47927063752042104, 0.06170916596193121, 0.7939183842850392,
      -0.48132600327012076, -0.6573368248430478, -0.341065776820647,
      -0.03391090340453534, 0.5634920872477271, 0.3980389166113336,
      0.15337167354066794, -0.15752809594895367, -0.3259137900077703,
      0.13015141194964056, -0.08676760796642703, 0.15907394793844956],
     [-0.12259350700245886, 0.2079639772747387, 1.0953940931574766,
      -0.6150608228790856, -0.07829791082136237, 0.4883755107682974]),
    ("sixthpower", None, (0.029042932324847073, 0.08418532402048495),
     [0.4573518518241219, 0.5190375955845832, -0.4629588734571742,
      -0.2547739285836895, -0.012298631169207652, 0.4135221691229315,
      -0.5840518020305441, -0.515531662451317, -0.14295105902542035,
      0.02118275369748518, 0.33829430643879205, 0.22210688040305063,
      0.27679751516783585, -0.27383920178632365, -0.13176686250702052,
      0.08349360992479063, -0.05566240661652709, 0.10204774546363299],
     [-0.641492810244109, -0.33464646894002686, 0.5632792597046521,
      -0.2901725651724819, 0.012824105374077785, 0.39375528812967087]),
]
# fmt: on


@pytest.mark.parametrize("mix,cross,energies,forces,virial", _PINS)
@pytest.mark.parametrize("shift", [False, True])
@pytest.mark.parametrize("charge", [None, [1, 2, -1, -2, 3, -3], [-2, 1, 3, 2, -3, -1]])
def test_periodic_gaussian_wells(mix, cross, energies, forces, virial, shift, charge):
    coeffs = {(0, 0): [1.7, 0.49], (1, 1): [-0.85, 1.21, 2.375]}
    if cross is not None:
        coeffs[1, 0] = cross
    pair = Gauss(coeffs, cutoff=2.75, mix=mix, shift=shift)
    frame = _frame(
        [
            [0.25, 1.125, 1.75],
            [11.5, 1.75, 2.375],
            [1.5, 2.25, 1.375],
            [0.75, 3.25, 2.125],
            [11.125, 2.75, 1.25],
            [2.625, 1.5, 2.75],
        ],
        [0, 1, 0, 1, 0, 1],
        charge,
    )
    _evaluate(frame, pair)
    for key in ("energy", "energy_pair"):
        assert frame.meta[key] == pytest.approx(energies[shift], rel=1e-8, abs=0)
    atoms = frame["atoms"]
    actual = np.column_stack([atoms["f" + k] for k in "xyz"])[np.argsort(atoms["tag"])]
    np.testing.assert_allclose(actual.ravel(), forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)


def test_registration_and_reach():
    pair = Gauss({(0, 0): [1, 2], (1, 1): [-1, 1], (1, 0): [2, 1, 4]}, 3)
    assert pair.cutoff == 4
    with pytest.raises(AttributeError):
        pair.cutoff = 3
    atv.md.MD(device="cpu", units="lj").set_evaluator(pair)
    atv.Evaluate(device="cpu", units="lj").set_evaluator(Gauss(amplitude=1, B=2, cutoff=3))


@pytest.mark.parametrize("radius", [None, 3.9])
def test_requires_coverage_without_skin(radius):
    pair = Gauss({(0, 0): [1, 2], (1, 1): [-1, 1], (0, 1): [2, 1, 4]}, 3)
    driver = atv.Evaluate(device="cpu", units="lj").set_evaluator(pair)
    if radius is not None:
        driver.set_neighbor(atv.neighbor.NeighborList(radius, 0.3))
    with pytest.raises(RuntimeError, match="neighbor"):
        driver.run(_frame([[1, 1, 1], [2, 1, 1]], [0, 1]))


@pytest.mark.parametrize("types", [None, [0, 1]])
def test_table_requires_covered_types(types):
    with pytest.raises((ValueError, RuntimeError), match="type"):
        _evaluate(_frame([[1, 1, 1], [2, 1, 1]], types), Gauss({(0, 0): [1, 1]}, 3))


@pytest.mark.parametrize("rc", [1.5, 2.0, 2.5])
def test_explicit_pair_cutoff(rc):
    pair = Gauss({(0, 0): [1, 1], (1, 1): [2, 1], (1, 0): [3, 0.25, rc]}, 3)
    frame = _frame([[2, 2, 2], [4, 2, 2]], [0, 1])
    _evaluate(frame, pair)
    # At B r² = 1, U = -A/e and |F| = 2 B r A/e.
    value = 3 / np.e if rc > 2 else 0
    assert frame.meta["energy"] == pytest.approx(-value, rel=1e-12, abs=0)
    np.testing.assert_allclose(frame["atoms"]["fx"], [value, -value], rtol=1e-12, atol=0)
    for key in ("fy", "fz"):
        np.testing.assert_array_equal(frame["atoms"][key], 0)
    np.testing.assert_allclose(frame.meta["stress"], [-2 * value, 0, 0, 0, 0, 0], rtol=1e-12, atol=0)


@pytest.mark.parametrize("w", [0, 0.25, 1])
def test_bond_weight_scales_shifted_well(w):
    frame = _frame([[1, 1, 1], [2, 1, 1]], [0, 0])
    bonds = molpy.Block()
    for key, value in (("atomi", 0), ("atomj", 1), ("type_id", 0)):
        bonds.insert(key, np.array([value], dtype=np.uint64))
    frame["bonds"] = bonds
    _evaluate(frame, Gauss(2, 1, 2, shift=True, special=(w, 1, 1)))
    # U(1) - U(2) = 2 (exp(-4) - exp(-1)), dU/dr at 1 = 4/e.
    force = w * 4 / np.e
    assert frame.meta["energy"] == pytest.approx(w * 2 * (np.exp(-4) - 1 / np.e), rel=1e-12, abs=0)
    np.testing.assert_allclose(frame["atoms"]["fx"], [force, -force], rtol=1e-12, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], [-force, 0, 0, 0, 0, 0], rtol=1e-12, atol=0)
