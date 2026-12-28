"""Gas-phase (vacuum) GAFF by composition: ``lj/cut`` + ``coul/cut`` long cutoffs.

There is no vacuum mode in Atomiverse. molpy's GAFF force field states its
nonbonded part as two styles, ``pair lj/cut`` and ``pair coul/cut``; setting
both styles' ``cutoff`` beyond the molecule, in a box where no periodic image
comes within it, and translating them style by style must reproduce the Amber
``ntb=0, cut=999`` model exactly: every pair, Lorentz-Berthelot LJ, bare
Coulomb with the force field's own constant, its 1-2/1-3/1-4 scales and no
energy shift. The reference is a LAMMPS run of ``lj/cut/coul/cut`` on the same
coordinates and charges with ``special_bonds``; its version, input and data
file are in ``tests/data/reference/gaff2_benzyl_alcohol_vacuum_lammps.json``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD", "ATV_BUILD_MINIMIZER", "ATV_BUILD_POTENTIALS")

import molpy  # noqa: E402

from atomiverse import forcefield as avff  # noqa: E402
from atomiverse.md import MD  # noqa: E402
from atomiverse.md.integrator import VelocityVerlet  # noqa: E402
from atomiverse.minimizer import LBFGS, ForceConverged, Minimize  # noqa: E402
from atomiverse.neighbor import NeighborList  # noqa: E402
from atomiverse.potentials.pair import CoulCut, LJCut  # noqa: E402

#: Longer than the molecule (benzyl alcohol spans < 7 Å).
CUTOFF = 30.0
SKIN = 1.0
#: Every periodic image is >= BOX - extent > CUTOFF + SKIN away.
BOX = 80.0
LAMMPS = json.loads(
    (Path(__file__).resolve().parents[2]
     / "tests/data/reference/gaff2_benzyl_alcohol_vacuum_lammps.json").read_text()
)


@pytest.fixture(scope="module")
def typed():
    """Benzyl alcohol typed by molpy's GAFF2 typifiers; the coordinates and the
    Gasteiger charges are the ones LAMMPS was given.

    The ring makes some pairs reachable at two bond distances, which the
    nearest-tier rule of the special-bond list has to resolve.
    """
    mol = molpy.io.smiles.read_smiles("OCc1ccccc1").to_atomistic()
    mol, _ = molpy.conformer.Conformer(seed=1).generate(mol)
    labelled = molpy.ff.typifier.AtdTypifier(parameter_set="gaff2").typify(mol)
    typifier = molpy.ff.typifier.Gaff2Typifier(missing=molpy.ff.typifier.Parmchk())
    typed = typifier.typify(labelled)
    frame = typed.to_frame()
    frame.meta["units_style"] = "real"
    assert list(frame["atoms"]["type"]) == LAMMPS["types"]
    frame["atoms"].insert("charge", np.array(LAMMPS["charge"]))
    for key, column in zip("xyz", np.array(LAMMPS["positions"]).T):
        frame["atoms"][key] = column.copy()
    frame.box = molpy.Box.cube(BOX)
    forcefield = typifier.forcefield()
    for name in ("lj/cut", "coul/cut"):
        forcefield.get_style("pair", name).set(cutoff=CUTOFF)
    return frame, forcefield


def _evaluate(system: avff.Compiled, *, pair_only: bool):
    """Energy and forces of the vacuum model (force-field units)."""
    frame = system.frame.copy()
    sim = MD(units=system.units)
    sim.set_integrator(VelocityVerlet(0.5))
    sim.set_neighbor(NeighborList(system.cutoff, SKIN))
    for term in system.evaluators:
        if not pair_only or isinstance(term, (LJCut, CoulCut)):
            sim.set_evaluator(term)
    sim.run(frame, 0)
    return frame.meta["energy"], np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")])


def test_gaff_nonbonded_is_two_cutoff_styles_at_the_style_cutoff(typed):
    frame, forcefield = typed
    system = avff.compile(forcefield, frame, units=forcefield.units)
    assert [type(t) for t in system.evaluators[:2]] == [LJCut, CoulCut]
    assert system.cutoff == CUTOFF


def test_vacuum_energy_and_forces_match_lammps(typed):
    frame, forcefield = typed
    system = avff.compile(forcefield, frame, units=forcefield.units)
    energy, forces = _evaluate(system, pair_only=True)
    expected = LAMMPS["energy_vdwl"] + LAMMPS["energy_coul"]
    assert energy == pytest.approx(expected, rel=1e-10, abs=1e-12)
    scale = np.abs(LAMMPS["forces"]).max()
    np.testing.assert_allclose(forces, LAMMPS["forces"], rtol=0.0, atol=1e-10 * scale)


def test_minimize_and_md_run_without_a_kspace(typed):
    frame, forcefield = typed
    system = avff.compile(forcefield, frame, units=forcefield.units)

    def install(driver):
        driver.set_neighbor(NeighborList(system.cutoff, SKIN))
        for term in system.evaluators:
            driver.set_evaluator(term)

    e0, _ = _evaluate(system, pair_only=False)
    opt = Minimize(units=system.units)
    opt.set_optimizer(LBFGS())
    opt.add_criterion(ForceConverged(ftol=1e-4))
    install(opt)
    relaxed = system.frame.copy()
    opt.run(relaxed, 500)
    e1 = float(relaxed.meta["energy"])
    assert math.isfinite(e1) and e1 < e0

    sim = MD(units=system.units)
    sim.set_integrator(VelocityVerlet(0.5))
    install(sim)
    sim.run(relaxed, 20)
    assert math.isfinite(float(relaxed.meta["energy"]))
