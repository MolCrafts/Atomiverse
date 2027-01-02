"""Force fields: systems, calls and rows."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
from model import (
    _CRYSTAL,
    _FF,
    _ISOLATED,
    _PAIRS,
    FORCE,
    FORCE_SYMMETRY,
    SIZE,
    STRESS,
    SYMMETRY,
    Method,
    _attach_bar,
    _start,
    alchemical_argon,
    classical,
)
from systems import (
    System,
    argon,
    branched_chain,
    chain,
    charged_chain,
    oxygen_cage,
    point_dipoles,
    polar_water,
    salt,
    salt_film,
    silicon,
    sparse_salt,
    three_atoms,
    tip4p_pair,
    water_box,
    water_trimer,
)


def _obc(term):
    def solve(frame, want):
        # NoCutoff includes the distant copy in the size-consistency test.
        extent = [np.ptp(frame["atoms"][axis]) for axis in "xyz"]
        classical(float(np.linalg.norm(extent)) + 1.0, term)(frame, want)

    return solve


def _solvation_pair():
    system = polar_water().doubled([2.6, 1.4, 1.9])
    masks = np.repeat(np.array([1, 2], dtype=np.uint64), 3)
    return replace(system, columns={**system.columns, "group_mask": masks})


def _solvation_windows(frame, want):
    (result,) = atv.sampling.solvation_windows(
        atv.neighbor.NeighborList(8, 0.3),
        [[], [(0, frame)], [], []],
        charge_grid=(1, 0.4, 0),
        lj_grid=(1, 0),
        epsilon=0.01,
        sigma=0.8,
        sigma_c=1.2,
        cutoff=8,
        temperature=300,
        units="metal",
    )
    frame.meta["energy"] = result["solvation"]["energy"][1]
    if FORCE in want:
        frame["atoms"] = result["atoms"]


def _martini3_beads():
    system = charged_chain()
    return replace(
        system,
        xyz=(system.xyz * 2.8 - 1.0) % 32,
        cell=np.eye(3) * 32,
        topology={key: system.topology[key] for key in ("bonds", "angles")},
    )


def _martini3(frame, want):
    model = atv.forcefield.compile_martini3(
        frame, pairs={(0, 0): (0.47, 3.39)}, bonds={1: (0.47, 3800)}, angles={1: (139.1, 31.2)}, units="metal"
    )
    driver = atv.Evaluate(units=model.units)
    driver.set_neighbor(atv.neighbor.NeighborList(model.cutoff, 2.75))
    for term in model.evaluators:
        driver.set_evaluator(term)
    driver.run(model.frame)
    frame.meta["energy"] = model.frame.meta["energy"]
    frame["atoms"] = model.frame["atoms"]


def _mbar_reduced(frame, want):
    frame.meta["trajectory_id"] = "chain"
    source, target = (
        atv.Evaluate(units="metal").set_evaluator(atv.potentials.bond.Harmonic([0.0, k], [0.0, 1.53]))
        for k in (10.0, 15.0)
    )
    states = [("a", source, 300), ("b", target, 350)]
    record = next(atv.sampling.reduced_potentials(states, [("a", 0, frame)]))
    if FORCE in want:
        target.run(frame)
    frame.meta["energy"] = record.reduced_potentials[1] * atv.units.from_style("metal").thermal_energy(350)


def _open_salt(frame, want):
    frame.box = molpy.Box(frame.box.matrix, pbc=[False] * 3)
    classical(6.0, lambda: atv.longrange.MultilevelSummation(6.0, (8, 8, 8), order=6))(frame, want)


def _ti_window(frame, want):
    term = atv.potentials.pair.CoulSoft(8, 3, p=2, lambda_=0.68)
    windows = [("water", term.lambda_, 300, [(0, frame)])]
    record = next(atv.sampling.ti_windows(term, atv.neighbor.NeighborList(8, 0.3), windows, units="metal"))
    if FORCE in want:
        classical(8, lambda: term)(frame, want)
    frame.meta["energy"] = record.energy


def ionic(reciprocal: Callable[[], object], repulsion=lambda: atv.potentials.pair.Buck(1000.0, 0.3, 0.0, 5.0)):
    """A salt with the reciprocal part of the Coulomb sum from ``reciprocal``."""
    return classical(5.0, repulsion, lambda: atv.longrange.CoulLong(0.7, 5.0), reciprocal)


def _tip4p_film():
    return replace(
        tip4p_pair().moved([6, 6, 8]),
        cell=np.eye(3) * 20,
        topology={"bonds": [[0, 1], [0, 2], [3, 4], [3, 5]]},
    )


def _pppm_tip4p_slab(frame, want):
    frame.box = molpy.Box.cube(20, pbc=[True, True, False])
    pair = atv.potentials.pair.LJCutTip4pLong(
        0,
        1,
        0.15,
        0.9572,
        np.deg2rad(104.52),
        0.0067,
        3.154,
        8.0,
        8.0,
        0.4,
        lj_weights=(0, 0, 0),
        coul_weights=(0, 0, 0),
    )
    # Keep the 0.33 Å spacing through the vacuum. As in bulk PPPM, translating
    # the film changes the interpolation error on the fixed ik mesh.
    mesh = atv.longrange.KSpacePPPMTip4p(pair, [60, 60, 180], order=7, slab_factor=3)
    classical(pair.neighbor_cutoff(), lambda: pair, lambda: mesh)(frame, want)


def _pppm_absolute(frame, want):
    # Select on the unperturbed salt so every difference uses the same split.
    p = atv.longrange.KSpacePPPM.from_accuracy(salt().frame(), cutoff=5.0, absolute_force=1e-8, order=7, units="metal")
    classical(5.0, lambda: atv.longrange.CoulLong(p.alpha, 5.0), lambda: p)(frame, want)


def _ewald_per_atom(frame, want):
    """The neutral salt has no pairs within the short cutoff, even under strain."""
    sim = atv.Evaluate(units="metal")
    sim.set_neighbor(atv.neighbor.NeighborList(1.5, 0.2))
    sim.set_evaluator(atv.longrange.CoulLong(0.7, 1.5))
    sim.set_evaluator(atv.longrange.KSpaceEwald(0.7, 1e-13), per_atom=True)
    sim.run(frame)
    atoms = frame["atoms"]
    frame.meta["energy"] = float(np.sum(atoms["ewald_energy"]))
    if STRESS in want:
        frame.meta["stress"] = [float(np.sum(atoms["ewald_virial_" + d])) for d in ("xx", "yy", "zz", "xy", "xz", "yz")]


def _ewald_direct_slab(frame, want):
    frame.box = molpy.Box(frame.box.matrix, pbc=[True, True, False])
    ionic(lambda: atv.longrange.KSpaceEwald(0.7, 1e-10, slab_factor=3.0))(frame, want)


def _ewald_group_group(frame, want):
    """Cation–anion interaction. Each singleton sees the opposite species."""
    sim = atv.Evaluate(units="metal")
    sim.set_neighbor(atv.neighbor.NeighborList(5.0, 0.3))
    sim.set_observer(atv.longrange.EwaldGroupGroup(0.7, 5.0, 1e-10))
    positive = np.asarray(frame["atoms"]["charge"]) > 0
    frame["atoms"].insert("group_mask", np.where(positive, 1, 2).astype(np.uint64))
    sim.run(frame)
    energy = frame.meta["ewald_group_energy"]
    if FORCE in want:
        forces = np.empty((len(positive), 3))
        for i, sign in enumerate(positive):
            mask = np.where(positive != sign, 2, 0).astype(np.uint64)
            mask[i] = 1
            frame["atoms"]["group_mask"] = mask
            sim.run(frame)
            forces[i] = frame.meta["ewald_group_force"]
        for axis, values in zip("xyz", forces.T, strict=True):
            frame["atoms"]["f" + axis] = values.copy()
    frame.meta["energy"] = energy


def _hybrid_bonded(frame, want):
    """Recompile the perturbed geometry, retaining the two source types per block."""
    ff = molpy.ff.forcefield.ForceField(units="metal")
    a = ff.def_style("atom", "full").def_type("0", mass=12.0)
    ff.def_style("bond", "harmonic").def_type("one", a, a, k=42.0, r0=1.19, lammps_type_id=1)
    ff.def_style("bond", "class2").def_type("two", a, a, r0=1.34, k2=32.0, k3=-2.0, k4=1.5, lammps_type_id=2)
    ff.def_style("angle", "harmonic").def_type("one", a, a, a, k=8.0, theta0=106.0, lammps_type_id=1)
    ff.def_style("angle", "class2").def_type(
        "two",
        a,
        a,
        a,
        theta0=111.0,
        k2=11.0,
        k3=-1.0,
        k4=0.7,
        bb_m=1.2,
        bb_r1=1.21,
        bb_r2=1.38,
        ba_n1=0.8,
        ba_n2=-0.35,
        ba_r1=1.24,
        ba_r2=1.32,
        lammps_type_id=2,
    )
    ff.def_style("dihedral", "multi/harmonic").def_type(
        "one", a, a, a, a, a1=0.3, a2=-0.8, a3=0.25, a4=0.5, a5=-0.11, lammps_type_id=1
    )
    ff.def_style("dihedral", "charmm").def_type(
        "two", a, a, a, a, k=0.72, periodicity=3, phase=37.0, w=0.0, lammps_type_id=2
    )
    ff.def_style("improper", "harmonic").def_type("one", a, a, a, a, k=0.83, chi0=0.0, lammps_type_id=1)
    ff.def_style("improper", "cvff").def_type("two", a, a, a, a, k=0.41, sign=-1, periodicity=2, lammps_type_id=2)
    for block in ("bonds", "angles", "dihedrals", "impropers"):
        frame[block].insert("type_id", 1 + np.arange(frame[block].n_rows, dtype=np.uint64) % 2)
    system = atv.forcefield.compile(ff, frame, units="metal")
    driver = atv.Evaluate(units="metal")
    for term in system.evaluators:
        driver.set_evaluator(term)
    driver.run(system.frame)
    for key in ("energy", "stress"):
        frame.meta[key] = system.frame.meta[key]
    for key in ("fx", "fy", "fz"):
        frame["atoms"].insert(key, system.frame["atoms"][key].copy())


def _class2():
    """Every term of the class II force field, cross terms included."""
    bond = atv.potentials.bond.Class2Coeff(1, 1.53, 13.0, -20.0, 30.0)
    angle = atv.potentials.angle.Class2Coeff(1, 1.95, 2.0, -0.5, 0.3, 0.4, 1.5, 1.52, 0.5, 0.6, 1.5, 1.52)
    # fmt: off
    dihedral = atv.potentials.dihedral.Class2Coeff(
        1, [0.03, 0.02, 0.05], [0.0, 0.1, 0.2], [0.1, 0.05, 0.02], 1.52, [0.06, 0.04, 0.03], [0.05, 0.02, 0.01],
        1.5, 1.54, [0.07, 0.03, 0.02], [0.04, 0.05, 0.01], 1.95, 1.9, 0.2, 1.95, 1.9, 0.3, 1.5, 1.54,
    )
    # fmt: on
    improper = atv.potentials.improper.Class2Coeff(1, 0.5, 0.1, 0.2, 0.3, 0.1, 1.9, 2.0, 2.1)
    return bond, angle, dihedral, improper


def _moving_electrodes():
    return replace(
        three_atoms(),
        units="metal",
        types=np.array([1, 3, 2]),
        columns={"charge": np.zeros(3), "vx": [-1.0, 0.0, 1.0]},
    )


def _joint_electrodes(frame, want):
    joint = atv.md.DipoleElectrodeJoint(1.0, [0.0, 0.0, 0.0, 0.1])
    joint.add_electrode(1, -0.5)
    joint.add_electrode(2, 0.5)
    joint.set_rebuild_matrix_every_step(True)
    _start(frame, atv.potentials.pair.CoulCut(5.0), observers=(joint,), steps=1)


def _electrode_slab():
    return System(
        np.array([6, 6, 11, 17]),
        np.array([[3.3, 4.1, 1.2], [4.1, 3.8, 8.9], [3.4, 3.1, 4.4], [5.0, 4.3, 6.1]]),
        np.diag([8.0, 9.0, 12.0]),
        "metal",
        types=np.arange(1, 5),
        columns={"charge": [0.0, 0.0, 0.3, -0.2]},
    )


def _joint_slab(frame, want):
    joint = atv.md.DipoleElectrodeJoint(
        1.8, [0, 0, 0, 0.8, 0.65], 1.2, 5.0, 1e-17, boundary=atv.md.DipoleElectrodeJoint.Boundary.slab
    )
    joint.add_electrode(1, -0.35)
    joint.add_electrode(2, 0.6)
    joint.set_thole(0.65)
    _start(frame, observers=(joint,))


def _displacement_field(frame, want):
    field = atv.md.FixDfield(0.01, -0.02, 0.015, polarization_feedback=True)
    for k in "xyz":  # the dipole moment of the cell needs the unwrapped positions
        frame["atoms"].insert("i" + k, np.zeros(len(frame["atoms"]["x"]), dtype=np.int32))
    _start(frame, field)


def _electrode_finite_field(frame, want, *, screening=False):
    # Only the applied field contributes energy here, so check symmetry at fixed geometry.
    field = (0.08, -0.03, 0.12)
    frame["atoms"].insert("charge", np.zeros(len(frame["atoms"]["x"])))
    bo = atv.md.ConstPotBO(1.2)
    bo.add_electrode(0, 0.0)
    bo.set_neutrality("electrodes")
    bo.set_field(*field)
    if screening:
        bo.set_thomas_fermi(0.75, site_volume=[16.0] * len(frame["atoms"]["x"]))
    _start(frame, atv.md.FixEfield(*field), units="lj", observers=(bo,))


def _electrode_slab_field(frame, want):
    # Grounding the sites makes the Frame energy stationary in their charges.
    field = (0.0, 0.0, 0.5)
    frame["atoms"].insert("charge", np.zeros(len(frame["atoms"]["x"])))
    bo = atv.md.ConstPotBO(1.2, 0.4, 9, 1e-18)
    bo.add_electrode(0, 0.0)
    bo.set_field(*field)
    _start(frame, atv.md.FixEfield(*field), units="lj", observers=(bo,))


def _electrode_slab_hardness(frame, want):
    # At fixed voltage the differentiated energy includes the charging work once.
    types, volts = [0, 1], [-2.0, 2.0]
    bo = atv.md.ConstPotBO(1.3, 0.5, 10, 1e-20)
    for site_type, psi in zip(types, volts, strict=True):
        bo.add_electrode(site_type, psi)
    bo.set_thomas_fermi(l_tf=0.5, site_volume=[12, 16, 24])
    _start(frame, atv.md.ChargingWork(types, volts), observers=(bo,))


def _bond_harmonic_restrain(frame, want):
    # Hold the reference fixed across position and strain perturbations.
    driver = atv.Evaluate(units="metal")
    driver.set_evaluator(atv.potentials.bond.HarmonicRestrain([0.0, 2.0]))
    driver.run(chain().frame())
    driver.run(frame)


def _continuum_contact(frame, want):
    """Two atoms penetrate the flat top at z=5.1, one lies above it."""
    nodes, elements = molpy.Block(), molpy.Block()
    corners = np.array([[2, 1, 5.1], [6, 11, 5.1], [12, 1, 5.1], [6, 5, 1]])
    for axis, column in zip("xyz", corners.T, strict=True):
        nodes[axis] = column.copy()
        nodes["u" + axis] = np.zeros(4)
        nodes["u" + axis + "_load"] = np.zeros(4)
        nodes["u" + axis + "_held"] = np.ones(4, dtype=np.int32)
    elements["nodes"] = np.array([[0, 1, 2, 3]], dtype=np.uint64)
    frame["nodes"], frame["elements"] = nodes, elements
    _start(
        frame, atv.potentials.pair.LJCut(0.0, 1.0, 5.0), units="lj", observers=(atv.multiscale.ContinuumContact(8.0),)
    )


def _tied_atoms(frame, want):
    segment = _attach_bar(frame)
    solid = atv.multiscale.ElasticSolid(1.5)
    solid.set_element(segment)
    solid.set_weak_form(atv.finite_element.AxialBar(8.0))
    _start(
        frame, atv.potentials.pair.LJCut(0.0, 1.0, 5.0), units="lj", observers=(solid, atv.multiscale.ContinuumTie(5.0))
    )


def _rpmd(frame, want):
    """Moving both beads together differentiates the mean physical energy."""
    other = frame.copy()
    other["atoms"]["x"][:] += 0.05
    ring = atv.path.Rpmd(2, 120, 0.001, units="metal")
    ring.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 8.5))
    ring.set_neighbor(atv.neighbor.NeighborList(8.5, 0.3))
    ring.initialize([frame.copy(), other])
    ring.run(frame, 0)


def typed_argon():
    """The 4.35 Å cutoff lies between shells ending at 4.01 Å and starting at 4.72 Å."""
    cell = argon()
    return System(cell.numbers, cell.xyz, cell.cell, cell.units, types=np.arange(len(cell.numbers)) % 2)


def switching_work(frame, _want):
    """At fixed geometry U(0) = 0, so work and the final potential share all derivatives."""
    window = atv.perturbation.SoftCorePerturbation(
        atv.potentials.pair.LJSoft(0.0104, 3.4, _SOFT_CUT, p=1),
        atv.neighbor.NeighborList(_SOFT_CUT, 0.3),
        units="metal",
    )
    frames = (frame.copy(), frame.copy(), frame)
    for step, snapshot in enumerate(frames):
        snapshot.meta["trajectory_id"] = "frozen"
        snapshot.meta["step"] = step
    result = window.switching_work(frames, (0, 0.125, 0.125, 0.5))
    frame.meta["energy"] = result.total_work


def _lj_salt():
    system = salt()
    return replace(system, types=np.where(system.numbers == 11, 1, 2))


def _lj_mixture(rule, fused):
    def pair():
        row = atv.potentials.pair.LJTypeCoeff
        # Keep both mixed cutoffs between the second and third salt shells.
        rows = [row(1, 1, 0.012, 2.4, 4.35), row(2, 2, 0.021, 2.9, 4.6)]
        if fused:
            return atv.potentials.pair.LJCutCoulLong(rows, 0.7, 5.25, mix=rule)
        return atv.potentials.pair.LJCut(rows, 5.0, mix=rule)

    if fused:
        return classical(5.25, pair, lambda: atv.longrange.KSpaceEwald(0.7, 1e-12))
    return classical(4.6, pair)


def _sdk_mixture():
    system = argon()
    return replace(system, types=np.arange(len(system.numbers)) % 3)


# The minimum of the pair energy at half coupling: a pair that crosses the cutoff there feels no force.
_SOFT_CUT = 1.75 ** (1 / 6) * 3.4


# J. Tersoff, Phys. Rev. B 38, 9902 (1988), the set Si(C).
_TERSOFF = "Si Si Si 3.0 1.0 1.3258 4.8381 2.0417 0.0 22.956 0.33675 1.3258 95.373 3.0 0.2 3.2394 3264.7"


# Kumagai et al., Comput. Mater. Sci. 39, 457 (2007).
_TERSOFF_MOD = (
    "Si Si Si 1 2.3890327 -.365 1 1 1.345797 121.00047 3.0 0.3 3.2300135 "
    "3281.5905 .93810551 0.20173476 730418.72 1000000 1 26"
)


# Illustrative elemental predictor, with no energy or momentum constraint.
_AGNI = """n_elements 1
element Si
interaction Si
generation 2
eta 2 3
gwidth 0.45
Rc 5
n_train 2
sigma 1
b 0.17
endVar
0.2 -0.3 0 1.25
-0.45 0.1 0 -0.8
"""


# Linear channels keep the derivative stencil smooth across knots. The
# cutoff lies between the third and fourth shells of the distorted salt.
_CD_EAM = """Synthetic
UNITS: metal
One-site alloy
2 A B
5 5 6 1.2 5.25
11 23 5.64 fcc
0 -1 -2 -3 -4
.6 .48 .36 .24 .12 0
17 35 5.64 fcc
0 -1.5 -3 -4.5 -6
.75 .6 .45 .3 .15 0
3 2.4 1.8 1.2 .6 0
4 3.2 2.4 1.6 .8 0
5 4 3 2 1 0
# h
3 1.2 -.7 .4 .3
"""


# Smooth synthetic ADP channels for the two labels of the salt lattice.
_ADP = """Synthetic
UNITS: metal
F, density, r*phi, u, w
2 A B
6 1 7 1 5
11 23 5.64 fcc
0 -.4 -.7 -.9 -1 -1.05
.5 .4 .3 .12 0 0 0
17 35 5.64 fcc
0 -.5 -.8 -1 -1.1 -1.15
.6 .5 .4 .16 0 0 0
0 3 1 .3 0 0 0
0 4 2 .5 0 0 0
0 5 3 .7 0 0 0
.3 .2 .1 .05 0 0 0
.4 .3 .2 .08 0 0 0
.5 .4 .3 .11 0 0 0
.08 .06 .04 .02 0 0 0
.06 .05 .03 .01 0 0 0
.09 .07 .05 .03 0 0 0
"""


# Single-span clamped cubics, with one nonzero basis product per body order.
_UF3 = (
    """#UF3 POT UNITS: metal
2B Si Si 0 3 uk
4 8
0 0 0 0 4 4 4 4
4
8 0 0 0
#
#UF3 POT UNITS: metal
3B Si Si Si 0 3 uk
8 4 4 8 8 8
0 0 0 0 8 8 8 8
0 0 0 0 4 4 4 4
0 0 0 0 4 4 4 4
4 4 4
120 0 0 0
"""
    + "0 0 0 0\n" * 15
    + "#\n"
)


# fmt: off
METHODS = [
    # force fields
    Method("aim", oxygen_cage, classical(
        2.2,
        lambda: atv.potentials.pair.AsphericalIon(
            2.2, 0, atv.potentials.pair.DipolarShape(1, 1, 1),
            atv.potentials.pair.IonRadial(0, 1, 0, 0, 1, 1),
            {1: atv.potentials.pair.IonLigand(1, 1, 1, 2,
                atv.potentials.pair.IonRadial(0, 1, 0, 0, 1, 1))}, eta=2,
        ),
    ), _CRYSTAL, _PAIRS),
    Method("daim", oxygen_cage, classical(
        2.2,
        lambda: atv.potentials.pair.AsphericalIon(
            2.2, 0, atv.potentials.pair.DipolarShape(0.5287, 1.5723, 1.6838),
            atv.potentials.pair.IonRadial(970.7, 2.674, 68.2, 783, 1, 1),
            {1: atv.potentials.pair.IonLigand(37.15, 1.499, 47863, 9.921,
                atv.potentials.pair.IonRadial(2930.9, 3.906, 2, 25, 2.2, 2.2))},
        ),
    ), _CRYSTAL, _PAIRS),
    Method("lj", argon, classical(8.5, lambda: atv.potentials.pair.LJCut(0.0104, 3.4, 8.5)), _CRYSTAL, _PAIRS),
    Method("lj-cut-soft", typed_argon, classical(4.35, lambda: atv.potentials.pair.LJCutSoft(
        {(0, 0): [0.009, 3.2, 0.31], (0, 1): [0.012, 3.3, 0.62], (1, 1): [0.0104, 3.4, 1.0]},
        4.35, n=2, shift=True,
    )), _CRYSTAL, _PAIRS),
    Method("pair-born-gauss", argon, classical(4.35, lambda: atv.potentials.pair.BornGauss(85, 1.8, 0.8, 3.4, 3.6, 4.35)), _CRYSTAL, _PAIRS),
    Method("pair-morse-smooth-linear", typed_argon, classical(4.5, lambda: atv.potentials.pair.MorseSmoothLinear(
        {(0, 0): [0.0104, 1.4, 3.8, 4.2], (1, 0): [0.0124, 1.3, 3.9, 4.35], (1, 1): [0.009, 1.5, 3.7]}, 4.5,
    )), _CRYSTAL, _PAIRS),
    # E = 0.01 (r² - c²), G = -0.02. Place c between the first two shells so displacements never cross it.
    Method("pair-table-spline", argon, classical(4.35, lambda: atv.potentials.pair.Table(
        [1, 4.35], [-0.179225, 0], [-0.02, -0.087], 17, fprime=(-0.02, -0.02), interpolation="spline",
    )), _CRYSTAL, _PAIRS),
    Method("rebo", lambda: System(
        np.array([6, 6, 6, 6, 1, 1, 1]),
        np.array([[19.35, 9.8, 10.2], [.70, 9.93, 10.15], [18.60, 11.02, 10.37], [1.42, 8.71, 10.58],
                  [18.66, 8.61, 9.74], [1.21, 10.77, 9.68], [17.58, 10.82, 10.55]]),
        np.diag([20., 21., 22.]), units="metal",
    ), classical(2.0, lambda: atv.potentials.REBO()), _CRYSTAL, _PAIRS),
    Method("rpmd-triclinic", lambda: argon().strained([[0, 0.05, 0], [0, 0, 0], [0, 0, 0]]),
           _rpmd, frozenset({FORCE}), (*_PAIRS, "ATV_BUILD_MD", "ATV_BUILD_PATH")),
    Method("dispersion-d3", lambda: replace(water_box(), units="metal"), classical(5.4, lambda: atv.potentials.DispersionD3("zerom", cutoff=5.4, cn_cutoff=3.6)), frozenset({FORCE, STRESS, SYMMETRY}), _PAIRS),
    Method("reaxff-bonds", lambda: replace(water_box(), units="metal"), classical(5.0, lambda: atv.potentials.ReaxFFBonds((Path(__file__).resolve().parents[2] / "tests/data/reaxff_cho.txt").read_text(), {1: "H", 8: "O"})), _CRYSTAL, _PAIRS),
    Method("sw", silicon, classical(3.8, lambda: atv.potentials.StillingerWeber("Si")), _CRYSTAL, _PAIRS),
    Method("bond-fene-wca", lambda: replace(chain(), cell=np.diag([12., 13., 14.])),
           classical(2.5, lambda: atv.potentials.bond.Fene([2., 3.], [2., 2.5], [0., 0.1], [1., 1.5])),
           frozenset({FORCE, STRESS, SYMMETRY}), _PAIRS),
    Method("bond-fene-nm", chain, classical(None, lambda: atv.potentials.bond.FeneNM([30, 18], [2.5, 2.5], [1, 0.7], [1.55, 1.55], [14, 9.5], [7, 4.25])), _ISOLATED, (_FF,)),
    Method("bond-gaussian", chain, classical(None, lambda: atv.potentials.bond.Gaussian([
        (300., [(1., 0.4, 1.5)]), (350., [(0.75, 0.375, 1.0), (0.3125, 0.5, 1.625)]),
    ])), _ISOLATED, (_FF,)),
    Method("sw-angle-table", silicon, classical(3.8, lambda: atv.potentials.StillingerWeber(
        "Si", angle_tables={("Si",) * 3: ([0, 90, 180], [10, 0.1, 6.4], [0.2, 0.02, -0.16], 129, "spline", (-0.002, -0.002))},
    )), _CRYSTAL, _PAIRS),
    Method("bond-harmonic-restrain", lambda: replace(
        chain(), cell=np.diag([12., 13., 14.]), xyz=chain().xyz * [1.1, 0.9, 1.2] + 2,
    ), _bond_harmonic_restrain, frozenset({FORCE, STRESS}), (_FF,)),
    *(Method("bond-harmonic-shift" + ("-cut" if cut else ""), lambda: replace(
        chain().moved([2, 2, 2]), cell=np.diag([12., 13., 14.]),
    ), classical(None, lambda cut=cut: atv.potentials.bond.HarmonicShift(
        [0., 2.], [0., 1.3], [1., 1.55], truncate=cut,
    )), frozenset({FORCE, STRESS}), (_FF,)) for cut in (False, True)),
    Method("angle-dipole", lambda: replace(point_dipoles(), topology={"angles": np.array([[0, 1, 2]])}),
           classical(None, lambda: atv.potentials.angle.Dipole([0.0, 2.1], [0.0, np.deg2rad(63)])), frozenset({FORCE}), (_FF,)),
    Method("angle-mm3", chain, classical(None, lambda: atv.potentials.angle.MM3([0.0, 2.5], [0.0, 1.95])), frozenset({SYMMETRY, SIZE}), (_FF,)),
    Method("dihedral-table-cut", lambda: replace(chain().moved([2, 2, 2]), cell=np.diag([12., 13., 14.])), classical(
        None, lambda: atv.potentials.dihedral.TableCut([[0., 1.4, 3., 5.]] * 2, [[.12, .05, .16, .21]] * 2,
        [[], []], 128, [.8, .73], [1.2, 1.4], [2.7, 2.9], spline=True),
    ), frozenset({FORCE, STRESS}), (_FF,)),
    Method("bond-mm3", chain, classical(None, lambda: atv.potentials.bond.MM3([2.0, 3.5], [1.5, 1.6])), _ISOLATED, (_FF,)),
    Method("bond-nonlinear", chain, classical(None, lambda: atv.potentials.bond.Nonlinear([2.0, 3.5], [1.5, 1.6], [1.5, 1.75])), _ISOLATED, (_FF,)),
    Method("bond-squared-distance", chain, classical(None, lambda: atv.potentials.bond.SquaredDistance([0.0, 2.0], [0.0, 1.53])), _ISOLATED, (_FF,)),
    Method("bond-table-spline", lambda: replace(
        chain(), cell=np.diag([12., 13., 14.]), xyz=chain().xyz + 2,
    ), classical(None, lambda: atv.potentials.bond.Table(
        [[1., 2., 3.]] * 2, [[0., 1., 8.]] * 2, [[0., -3., -12.]] * 2, 7,
        fp=[(0., -12.)] * 2, interpolation="spline",
    )), frozenset({FORCE, STRESS}), (_FF,)),
    Method("rrho-springs", chain, classical(None, lambda: atv.potentials.bond.Harmonic([0.0, 2.0], [0.0, 0.0])), _ISOLATED, (_FF,)),
    Method("bonded", chain, classical(
        4.0,
        lambda: atv.potentials.bond.Harmonic([0.0, 15.0], [0.0, 1.53]),
        lambda: atv.potentials.angle.Harmonic([0.0, 2.5], [0.0, 1.95]),
        lambda: atv.potentials.dihedral.Fourier([[], [atv.potentials.dihedral.TorsionTerm(0.06, 3, 0.0), atv.potentials.dihedral.TorsionTerm(0.02, 1, 0.0)]]),
    ), _ISOLATED, _PAIRS),
    Method("nanotube-stretch", lambda: System(
        np.full(3, 6), np.array([[3., 5., 6.], [16.5, 7., 9.], [30., 8., 10.]]),
        cell=np.diag([72., 80., 96.]), units="metal", topology={"bonds": np.array([[0, 1], [1, 2]])},
    ), classical(18., lambda: atv.potentials.bond.NanotubeStretch([(32., 14.), (10, 10, 14.)])), _CRYSTAL, _PAIRS),
    Method("martini3", _martini3_beads, _martini3, frozenset({FORCE, SYMMETRY}), _PAIRS),
    Method("molecule", charged_chain, classical(
        12.0,
        lambda: atv.potentials.pair.LJCut(0.005, 3.3, 12.0, s12=0, s13=0, s14=0.5),
        lambda: atv.potentials.pair.CoulCut(12.0, s12=0, s13=0, s14=0.8),
    ), _ISOLATED, _PAIRS),
    Method("agni", silicon, classical(5, lambda: atv.potentials.AGNI(_AGNI, {14: "Si"})), frozenset({FORCE_SYMMETRY}), _PAIRS),
    Method("adp", salt, classical(5.0, lambda: atv.potentials.ADP(_ADP, {11: "A", 17: "B"})), _CRYSTAL, _PAIRS),
    Method("eam-cd", salt, classical(5.25, lambda: atv.potentials.EAM(_CD_EAM, {11: "A", 17: "B"}, "cdeam")), _CRYSTAL, _PAIRS),
    Method("tersoff", silicon, classical(3.2, lambda: atv.potentials.Tersoff(_TERSOFF, {14: "Si"})), _CRYSTAL, _PAIRS),
    Method("tersoff-mod", silicon, classical(3.3, lambda: atv.potentials.TersoffModified(_TERSOFF_MOD, {14: "Si"})), _CRYSTAL, _PAIRS),
    Method("tersoff-mod-c", silicon, classical(3.3, lambda: atv.potentials.TersoffModified(_TERSOFF_MOD + " -0.35", {14: "Si"})), _CRYSTAL, _PAIRS),
    Method("three-body-table", silicon, classical(3.2, lambda: atv.potentials.pair.ThreeBodyTable(
        {0: "Si"}, {("Si", "Si", "Si"): (3.2, 2, 2., 3., [
            (0.1, 0.1, -0.1, h * 0.01, -0.1, -h * 0.01, 0.05 * (h + 1)) for h in range(12)
        ])},
    )), frozenset({SYMMETRY, SIZE}), _PAIRS),
    Method("alchemical-cross-pairs", alchemical_argon, classical(
        4.35,
        lambda: atv.potentials.pair.LJSoft(0.0104, 3.4, 4.35, p=2, lambda_=0.375, cross_only=True),
        lambda: atv.potentials.pair.CoulSoft(4.35, 3.0, p=2, lambda_=0.375, cross_only=True),
    ), _CRYSTAL, _PAIRS),
    Method("uf3", silicon, classical(4.0, lambda: atv.potentials.UF3(_UF3, {14: "Si"})), _CRYSTAL, _PAIRS),
    Method("soft-core", argon, classical(_SOFT_CUT, lambda: atv.potentials.pair.LJSoft(0.0104, 3.4, _SOFT_CUT, lambda_=0.5)), _CRYSTAL, _PAIRS),
    Method("lj-class2-soft", argon, classical(8.5, lambda: atv.potentials.pair.LJClass2Soft(0.0104, 3.82, 8.5, lambda_=0.75, shift=True)), _CRYSTAL, (*_PAIRS, "ATV_BUILD_CLASS2")),
    Method("switching-work", argon, switching_work, _CRYSTAL, _PAIRS),
    *(
        Method(name, argon, classical(8.5, term), _CRYSTAL, _PAIRS)
        for name, term in {
            "ufm": lambda: atv.potentials.pair.UhlenbeckFord(0.1, 3.4, 8.5, shift=True),
            "wca": lambda: atv.potentials.pair.WCA(0.0104, 3.4),
            "yukawa": lambda: atv.potentials.pair.Yukawa(2000.0, 3.0, 8.5),
            "lj-pirani": lambda: atv.potentials.pair.LJPirani(4, 8, 6, 3.8, 0.0104, 8.5, shift=True),
            "lj-smooth": lambda: atv.potentials.pair.LJSmooth(0.0104, 3.4, 6.0, 8.5, energy_shift=True),
            "morse": lambda: atv.potentials.pair.Morse(0.0124, 1.4, 3.9, 8.5),
            "sdk": lambda: atv.potentials.pair.SDK(0.0104, 3.4, 8.5, shift=True),
            "zbl": lambda: atv.potentials.pair.ZBL(3.0, 6.0),
            "dpd": lambda: atv.potentials.pair.Dpd(0.2, 1e-30, 1e-30, 5.0, 0.001),  # without its friction and noise
        }.items()
    ),
    Method("lj-mixing-geometric", _lj_salt, _lj_mixture("geometric", False), _CRYSTAL, _PAIRS),
    Method("lj-mixing-sixthpower", _lj_salt, _lj_mixture("sixthpower", False), _CRYSTAL, _PAIRS),
    Method("lj-mixing-long-geometric", _lj_salt, _lj_mixture("geometric", True), _CRYSTAL, _PAIRS),
    Method("lj-mixing-long-sixthpower", _lj_salt, _lj_mixture("sixthpower", True), _CRYSTAL, _PAIRS),
    Method("lj-cubic", _sdk_mixture, classical(6.1, lambda: atv.potentials.pair.LJCubic([
        atv.potentials.pair.LJTypeCoeff(i, j, eps, sigma)
        for i, j, eps, sigma in [(0, 0, 0.0104, 3.4), (1, 1, 0.012, 3.3), (2, 2, 0.010, 3.2), (0, 2, 0.009, 3.5)]
    ])), _CRYSTAL, _PAIRS),
    Method("pair-local-density", typed_argon, classical(4.35, lambda: atv.potentials.pair.LocalDensity([
        (2.8, 4.35, [0], [1], 0, 8, [0.03, -0.08, 0.12, 0.24, 0.19]),
        (3.1, 4.35, [1], [0, 1], 0, 12, [0.01, -0.09, 0.18, 0.14, 0.21]),
    ])), _CRYSTAL, _PAIRS),
    Method("gauss", _sdk_mixture, classical(4.4, lambda: atv.potentials.pair.Gauss({
        (0, 0): (0.03, 0.08), (1, 1): (-0.02, 0.11), (2, 2): (0.04, 0.06), (1, 2): (0.01, 0.07, 4.35),
    }, 4.4, mix="sixthpower", shift=True)), _CRYSTAL, _PAIRS),
    Method("colloid", _sdk_mixture, classical(8.5, lambda: atv.potentials.pair.Colloid({
        (0, 0): (1.4976, 3.4, 0, 0), (0, 1): (0.78, 1.8, 0, 1.6), (0, 2): (0.78, 1.8, 0, 2.2),
        (1, 1): (0.4108, 1.2, 1.6, 1.6), (1, 2): (0.4108, 1.2, 1.6, 2.2), (2, 2): (0.4108, 1.2, 2.2, 2.2),
    }, 8.5, shift=True)), _CRYSTAL, _PAIRS),
    Method("sdk-mixed", _sdk_mixture, classical(8.5, lambda: atv.potentials.pair.SDK({
        (0, 0): (0.0104, 3.4), (0, 1): ("lj12_4", 0.011, 3.3), (0, 2): ("lj12_5", 0.009, 3.5),
        (1, 1): ("lj12_6", 0.012, 3.4), (1, 2): ("lj12_6", 0.008, 3.2), (2, 2): ("lj12_4", 0.010, 3.3),
    }, 8.5, shift=True)), _CRYSTAL, _PAIRS),
    *(
        Method(name, branched_chain, classical(4.0, term), _ISOLATED, _PAIRS)
        for name, term in {
            "angle-cosine": lambda: atv.potentials.angle.Cosine([0.0, 1.5]),
            "angle-cross": lambda: atv.potentials.angle.Cross([0., 3.25], [0., -1.75], [0., 2.625], [0., 1.05], [0., 1.37], [0., 1.87]),
            "angle-fourier-simple": lambda: atv.potentials.angle.FourierSimple([0, 2], [0, -0.375], [0, 3]),
            "angle-gaussian": lambda: atv.potentials.angle.Gaussian([300., 310.], [[(1., .6, 1.5)], [(.43, .51, 1.54), (.78, .74, 2.08)]]),
            "angle-mwlc": lambda: atv.potentials.angle.WormLikeChain([0., 0.12], [0., 0.02], [0., 0.1], [300., 300.]),
            "angle-cosine-buck6d": lambda: atv.potentials.angle.CosineBuck6D([0.0, 1.5], [1, 3], [0.0, 0.4], {(0, 0): (10.0, 3.0, 1.0, 4.5, 4.0)}),
            "angle-nanotube-bend": lambda: atv.potentials.angle.NanotubeBend([1.0, (1.5, 0.5, 0.6)]),
            "angle-cosine-delta": lambda: atv.potentials.angle.CosineShift([0.0, 0.75], [0.0, 1.8], "delta"),
            "angle-cosine-periodic": lambda: atv.potentials.angle.CosinePeriodic([0.0, 1.5], [1, -1], [1, 3]),
            "angle-cosine-shift": lambda: atv.potentials.angle.CosineShift([0.0, 1.5], [0.0, 1.8]),
            "angle-cosine-squared-restricted": lambda: atv.potentials.angle.CosineSquaredRestricted([0.0, 1.5], [0.0, 1.8]),
            "angle-cosine-shift-exp": lambda: atv.potentials.angle.CosineShiftExp([0.0, 1.5], [0.0, 1.8], [0.0, 8.0]),
            "dihedral-charmm": lambda: atv.potentials.dihedral.Charmm([0.0, 0.06], [1, 3], [0.0, 0.4]),
            "dihedral-cosine-shift-exp": lambda: atv.potentials.dihedral.CosineShiftExp([0., 0.06], [0., 0.4], [0., 2.]),
            "dihedral-helix": lambda: atv.potentials.dihedral.Helix([0, 0.73], [0, -0.28], [0, 0.41]),
            "dihedral-cosine-squared-restricted": lambda: atv.potentials.dihedral.CosineSquaredRestricted([0.0, 0.06], [0.0, 0.4]),
            "dihedral-multi-harmonic": lambda: atv.potentials.dihedral.MultiHarmonic([[], [0.05, 0.04, -0.03, 0.06]]),
            "improper-cosine-squared": lambda: atv.potentials.improper.CosineSquared([0., 0.8], [0., 0.]),
            "dihedral-quadratic": lambda: atv.potentials.dihedral.Quadratic([0.0, 0.8], [0.0, 0.4]),
            "dihedral-spherical": lambda: atv.potentials.dihedral.Spherical([[], [atv.potentials.dihedral.SphericalTerm(0.06, 2, 0.4, 1.2, 1, 0.3, 0.6, 3, -0.2, 1.1)]]),
            "improper-harmonic": lambda: atv.potentials.improper.Harmonic([0.0, 0.8], [0.0, 0.2]),
            "improper-inversion-harmonic": lambda: atv.potentials.improper.InversionHarmonic([0.0, 0.8], [0.0, 0.2]),
            "improper-cvff": lambda: atv.potentials.improper.Cvff([0.0, 0.3], [1, -1], [1, 2]),
            "improper-distance": lambda: atv.potentials.improper.Distance([0.0, 2.75], [0.0, 1.125]),
            "improper-distance-harmonic": lambda: atv.potentials.improper.DistanceHarmonic([1.75, 2.25], [0.375, -0.25]),
            "improper-squared-distance-harmonic": lambda: atv.potentials.improper.DistanceHarmonic(
                [1.75, 2.25], [0.140625, 0.0625], "squared_distance"
            ),
            "improper-umbrella": lambda: atv.potentials.improper.Umbrella([1.5, 2.25], [0.0, 0.6]),
        }.items()
    ),
    Method("hybrid-bonded", lambda: replace(branched_chain(), cell=np.eye(3)*20), _hybrid_bonded, frozenset({FORCE, STRESS}), (_FF, "ATV_BUILD_CLASS2")),
    Method("angle-class2-p6", branched_chain, classical(
        None,
        lambda: atv.potentials.angle.Class2([atv.potentials.angle.Class2Coeff(
            1, np.deg2rad(125), 2.1, -0.8, 1.4, -3.9, 1.2, 1.8, 2.7, -1.3, 0.95, 1.55, k5=-2.3, k6=3.7,
        )]),
    ), _ISOLATED, (_FF, "ATV_BUILD_CLASS2")),
    Method("class2", branched_chain, classical(
        4.0,
        lambda: atv.potentials.bond.Class2([_class2()[0]]),
        lambda: atv.potentials.angle.Class2([_class2()[1]]),
        lambda: atv.potentials.dihedral.Class2([_class2()[2]]),
        lambda: atv.potentials.improper.Class2([_class2()[3]]),
    ), _ISOLATED, (*_PAIRS, "ATV_BUILD_CLASS2")),
    Method("coul-slater-cut", salt, classical(4.5, lambda: atv.potentials.pair.CoulSlaterCut(1.2, 4.5)), _CRYSTAL, _PAIRS),
    Method("born", salt, ionic(lambda: atv.longrange.KSpaceEwald(0.7), lambda: atv.potentials.pair.Born([0], [0], [0.2], [0.317], [2.7], [7.0], [8.7], 5.0)), _CRYSTAL, (*_PAIRS, "ATV_BUILD_KSPACE")),
    Method("gaussian-charges", polar_water, classical(12.0, lambda: atv.potentials.pair.GaussianCoul(12.0, [0.8, 1.2])), _ISOLATED, _PAIRS),
    Method("buffered-147", lambda: replace(chain(), cell=np.diag([24., 25., 26.]), types=np.array([2, 1, 1, 1, 2])), classical(
        9.8, lambda: atv.potentials.pair.Buffered147({1: (3.405, .11), 2: (2.655, .0135, .82)}, 9., bond_bound=2., special=(0, .2, .45, .65)),
    ), frozenset({FORCE, STRESS, SYMMETRY}), _PAIRS),
    Method("lj-sf-dipole-sf", point_dipoles, classical(3.4, lambda: atv.potentials.pair.LJSFDipoleSF(
        [atv.potentials.pair.LJTypeCoeff(0, 0, 0.36, 1.05)], 2.5, 3.4, 0.81)), frozenset({FORCE, STRESS}), _PAIRS, strain="axes"),
    Method("lj-dipole-cut", point_dipoles, classical(3.4, lambda: atv.potentials.pair.LJDipoleCut(
        [atv.potentials.pair.LJTypeCoeff(0, 0, 0.36, 1.05)], 2.5, 3.4)), frozenset({FORCE}), _PAIRS),
    Method("pim-scf", salt, classical(5.3, lambda: atv.potentials.pair.PimInducedDipole(5.3, [0.5])), _CRYSTAL, _PAIRS),
    Method("e3b", water_trimer, classical(
        6.166772,
        lambda: atv.potentials.pair.E3B(0, 1, *(e / 96.48533212331002 for e in (150, -1005, 1880, 453000)), 1.907, 4.872, 5.0, 5.2, 5.2, 0.966772),
    ), frozenset({FORCE, STRESS, SYMMETRY}), _PAIRS),
    Method("solvation-windows", _solvation_pair, _solvation_windows, frozenset({FORCE, SYMMETRY}), (*_PAIRS, "ATV_BUILD_EVALUATE")),
    Method("mbar-reduced", chain, _mbar_reduced, frozenset({FORCE, SIZE}), (_FF,)),
    Method("ti-window-records", polar_water, _ti_window, frozenset({SIZE}), _PAIRS),
    Method("tip4p", tip4p_pair, classical(12.3, lambda: atv.potentials.pair.LJCutTip4pCut(0, 1, 0.15, 0.9572, 1.8242, 0.0067, 3.154, 12.0)), frozenset({FORCE, SYMMETRY}), _PAIRS),
    Method("born-solvent-hct", polar_water, classical(12.0, lambda: atv.potentials.GbHct([1.5, 1.2], [0.85, 0.85])), frozenset({FORCE, SYMMETRY}), _PAIRS),
    Method("born-solvent-gbn2", polar_water, classical(12.0, lambda: atv.potentials.GbN2([1.5, 1.2], [1.061039, 1.425952], [0.867814, 0.788440], [0.876635, 0.798699], [0.387882, 0.437334], atv.potentials.GbN2.Mode.CutoffNonPeriodic, 12.0)), _ISOLATED, _PAIRS),
    Method("born-solvent-gbn", polar_water, classical(12.0, lambda: atv.potentials.GbN([1.5, 1.2], [0.85, 0.85])), frozenset({FORCE, SYMMETRY}), _PAIRS),
    Method("born-solvent-obc1", polar_water, _obc(lambda: atv.potentials.GbObc1([1.5, 1.2], [0.85, 0.85])), _ISOLATED, _PAIRS),
    Method("born-solvent-obc1-salt", polar_water, _obc(lambda: atv.potentials.GbObc1([1.5, 1.2], [0.85, 0.85], kappa=0.125)), _ISOLATED, _PAIRS),
    Method("ewald-direct-slab", salt_film, _ewald_direct_slab, frozenset({FORCE, SYMMETRY}), _PAIRS),
    Method("ewald-slab", salt_film, classical(5.0, lambda: atv.potentials.pair.Buck(1000.0, 0.3, 0.0, 5.0), lambda: atv.longrange.Ewald2D(0.7, 5.0)), frozenset({FORCE, SYMMETRY, SIZE}), _PAIRS),
    Method("electrode-joint-slab", _electrode_slab, _joint_slab, frozenset({FORCE, SYMMETRY}), (*_PAIRS, "ATV_BUILD_MD")),
    Method("displacement-field", salt, _displacement_field, frozenset({FORCE, SYMMETRY}), (_FF, "ATV_BUILD_MD")),
    Method("moving-electrodes", _moving_electrodes, _joint_electrodes, frozenset({SYMMETRY}), (*_PAIRS, "ATV_BUILD_MD")),
    Method("electrode-finite-field", three_atoms, _electrode_finite_field, frozenset({SYMMETRY}), (_FF, "ATV_BUILD_MD")),
    Method("electrode-slab-field", three_atoms, _electrode_slab_field, frozenset({FORCE, SYMMETRY}), (_FF, "ATV_BUILD_MD")),
    Method("electrode-thomas-fermi", three_atoms, lambda frame, want: _electrode_finite_field(frame, want, screening=True), frozenset({SYMMETRY}), (_FF, "ATV_BUILD_MD")),
    Method("electrode-slab-hardness", polar_water, _electrode_slab_hardness, frozenset({FORCE}), (_FF, "ATV_BUILD_MD")),
    Method("continuum-contact", three_atoms, _continuum_contact, frozenset({FORCE}), (_FF, "ATV_BUILD_MD", "ATV_BUILD_FEM")),
    Method("atoms-on-a-solid", three_atoms, _tied_atoms, frozenset({FORCE}), (_FF, "ATV_BUILD_MD", "ATV_BUILD_FEM")),
    Method("born-solvent", polar_water, _obc(lambda: atv.potentials.GbObc2([1.5, 1.2], [0.85, 0.85])), _ISOLATED, _PAIRS),
    Method("born-solvent-obc2-salt", polar_water, _obc(lambda: atv.potentials.GbObc2([1.5, 1.2], [0.85, 0.85], kappa=0.125)), _ISOLATED, _PAIRS),
    Method("ewald-per-atom", salt, _ewald_per_atom, _CRYSTAL, _PAIRS),
    Method("ewald-group-group", salt, _ewald_group_group, frozenset({FORCE, SYMMETRY}), _PAIRS),
    Method("ewald", salt, ionic(lambda: atv.longrange.KSpaceEwald(0.7)), _CRYSTAL, (*_PAIRS, "ATV_BUILD_KSPACE")),
    Method("pme", salt, ionic(lambda: atv.longrange.KSpacePME(0.7, 0.35, 6)), _CRYSTAL, (*_PAIRS, "ATV_BUILD_KSPACE"), grid=1e-4),
    # The unshifted cutoff lies between neighbors at 9.69092 and 9.69689 Å
    # so the force and strain displacements leave the pair set unchanged.
    Method("lj-pme", lambda: replace(
        argon(6).strained([[0, .12, -.08], [0, 0, .06], [0, 0, 0]]), types=np.arange(6**3) % 2,
    ), classical(9.694, lambda: atv.longrange.PairLJPME(
        [atv.potentials.pair.LJTypeCoeff(0, 0, .01, 3.2), atv.potentials.pair.LJTypeCoeff(1, 1, .0144, 3.6125)],
        9.694, .32, (64, 64, 64), order=7, mix=atv.longrange.LJMix.arithmetic,
    )), frozenset({FORCE, STRESS, SYMMETRY}), (*_PAIRS, "ATV_BUILD_KSPACE")),
    Method("pppm", salt, ionic(lambda: atv.longrange.KSpacePPPM(0.7, 0.35, 7)), _CRYSTAL, (*_PAIRS, "ATV_BUILD_KSPACE"), grid=1e-5),
    Method("multilevel-summation", lambda: replace(salt().moved([4.3, 4.1, 4.2]), cell=20.0 * np.eye(3)), _open_salt, frozenset({FORCE, STRESS}), (*_PAIRS, "ATV_BUILD_KSPACE"), strain="axes"),
    Method("pppm-stagger", salt, ionic(lambda: atv.longrange.KSpacePPPM(0.7, 0.35, 7, staggered=True)), _CRYSTAL, (*_PAIRS, "ATV_BUILD_KSPACE"), strain="axes", grid=1e-5),
    Method("pppm-absolute", salt, _pppm_absolute, frozenset({FORCE, SYMMETRY}), (*_PAIRS, "ATV_BUILD_KSPACE"), grid=1e-5),
    Method("pppm-charge-subset", sparse_salt, ionic(lambda: atv.longrange.KSpacePPPM(0.7, 0.35, 7, charge_threshold=0.125)), _CRYSTAL, (*_PAIRS, "ATV_BUILD_KSPACE"), grid=1e-5),
    Method("pppm-tip4p-slab", _tip4p_film, _pppm_tip4p_slab, frozenset({FORCE, SYMMETRY}), (*_PAIRS, "ATV_BUILD_KSPACE"), grid=1e-5),
]
# fmt: on
