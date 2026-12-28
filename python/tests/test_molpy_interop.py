"""molpy is the only user-facing Frame type.

A molpy-built Atomistic system exports via ``to_frame()`` to the
``molpy.Frame`` an atomiverse driver borrows and writes back into.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import pytest

from _domains import needs, skip_module_unless

if TYPE_CHECKING:
    import molpy

skip_module_unless("ATV_BUILD_MD")


def _molpy_argon_frame() -> "molpy.Frame":
    import molpy

    scale = 3.4
    system = molpy.Atomistic()
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                system.add_atom(
                    atomic_number=18,
                    x=ix * scale,
                    y=iy * scale,
                    z=iz * scale,
                    mass=39.948,
                )
    frame = system.to_frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(2 * scale)
    return frame


class TestMolpyInterop:
    def test_atomistic_exports_molpy_frame(self) -> None:
        import molpy

        frame = _molpy_argon_frame()
        assert isinstance(frame, molpy.Frame)
        assert np.asarray(frame["atoms"]["x"]).shape == (8,)

    def test_molpy_frame_runs_atv_lj_md(self) -> None:
        from atomiverse.md import MD, InitVelocity
        from atomiverse.md.integrator import VelocityVerlet
        from atomiverse.neighbor import NeighborList
        from atomiverse.potentials.pair import LJCut

        frame = _molpy_argon_frame()
        cutoff = 8.5
        sim = MD()
        sim.set_integrator(VelocityVerlet(0.001))
        sim.set_observer(InitVelocity(10.0, 42))
        sim.set_neighbor(NeighborList(cutoff))
        sim.set_evaluator(LJCut(0.0104, 3.4, cutoff))
        sim.run(frame, 10)
        energy = frame.meta["energy"]
        assert isinstance(energy, float)
        assert np.isfinite(energy)


FORCES = {"fx", "fy", "fz"}
STATE = {"vx", "vy", "vz", "ix", "iy", "iz", "tag"} | FORCES


def _bare_frame(z, x, box=20.0, units="lj") -> "molpy.Frame":
    """Atoms on the x axis with nothing but species and positions."""
    import molpy

    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(z, dtype=np.uint32))
    atoms.insert("x", np.array(x, dtype=np.float64))
    for key in "yz":
        atoms.insert(key, np.ones(len(x)))
    frame = molpy.Frame()
    frame["atoms"] = atoms
    frame.meta["units_style"] = units
    frame.box = molpy.Box.cube(box)
    return frame


class TestReturnedColumns:
    """A run adds the columns it computed and no others."""

    def _pair(self):
        from atomiverse.potentials.pair import LJCut

        return LJCut(1.0, 1.0, 3.0)

    @needs("ATV_BUILD_HF")
    def test_energy_only_run_adds_no_column(self) -> None:
        from atomiverse import Evaluate
        from atomiverse.neighbor import NeighborList
        from atomiverse.potentials.pair import CoulCut
        from atomiverse.scf import RHF

        frame = _bare_frame([1, 1], [1.0, 1.74], units="metal")
        before = set(frame["atoms"].keys())
        RHF("STO-3G").calc_energy(frame)
        assert frame.meta["energy"] < -30
        assert set(frame["atoms"].keys()) == before

        # The missing charge is still a missing charge.
        coulomb = Evaluate(units="metal").set_neighbor(NeighborList(3.0, 0.5))
        coulomb.set_evaluator(CoulCut(3.0))
        with pytest.raises(RuntimeError, match="charge"):
            coulomb.run(frame)

    def test_evaluate_adds_forces_only(self) -> None:
        from atomiverse import Evaluate
        from atomiverse.neighbor import NeighborList

        frame = _bare_frame([18, 18], [1.0, 2.2])
        before = set(frame["atoms"].keys())
        driver = Evaluate(units="lj").set_neighbor(NeighborList(3.0, 0.5))
        driver.set_evaluator(self._pair())
        driver.run(frame)
        assert set(frame["atoms"].keys()) == before | FORCES
        assert np.abs(frame["atoms"]["fx"]).min() > 0.1

    @needs("ATV_BUILD_MINIMIZER")
    def test_minimize_adds_no_charge_or_velocity(self) -> None:
        from atomiverse.minimizer import LBFGS, ForceConverged, Minimize
        from atomiverse.neighbor import NeighborList

        frame = _bare_frame([18, 18], [1.0, 2.2])
        before = set(frame["atoms"].keys())
        opt = Minimize(units="lj").set_neighbor(NeighborList(3.0, 0.5))
        opt.set_evaluator(self._pair())
        opt.set_optimizer(LBFGS())
        opt.add_criterion(ForceConverged(1e-6, 1e-6, 1e-3, 1e-3, 1e-6))
        opt.run(frame, 200)
        added = set(frame["atoms"].keys()) - before
        assert FORCES <= added
        assert not added & {"charge", "vx", "vy", "vz", "mass"}
        distance = np.ptp(frame["atoms"]["x"])
        assert distance == pytest.approx(2 ** (1 / 6), abs=1e-4)

    def _md(self):
        from atomiverse.md import MD
        from atomiverse.neighbor import NeighborList

        sim = MD(dt=0.002, units="lj").set_neighbor(NeighborList(3.0, 0.5))
        sim.set_evaluator(self._pair())
        return sim

    def test_md_adds_its_state_and_continues(self) -> None:
        def start():
            frame = _bare_frame([18, 18], [1.0, 2.2])
            frame["atoms"].insert("mass", np.ones(2))
            return frame

        whole, split = start(), start()
        before = set(split["atoms"].keys())
        self._md().run(whole, 100)
        sim = self._md()
        sim.run(split, 60)
        assert set(split["atoms"].keys()) == before | STATE
        # A second run on the returned Frame extends the trajectory.
        sim.run(split, 40)
        for key in STATE | {"x"}:
            np.testing.assert_array_equal(split["atoms"][key], whole["atoms"][key])
        assert np.abs(whole["atoms"]["vx"]).min() > 0.01

        # So does another driver: everything it needs is on the Frame.
        third = start()
        self._md().run(third, 60)
        self._md().run(third, 40)
        for key in ("x", "vx", "fx"):
            np.testing.assert_allclose(third["atoms"][key], whole["atoms"][key], rtol=1e-12)

    def test_md_without_mass_is_refused(self) -> None:
        frame = _bare_frame([18, 18], [1.0, 2.2])
        with pytest.raises(ValueError, match="no 'mass' column"):
            self._md().run(frame, 10)
        np.testing.assert_array_equal(frame["atoms"]["x"], [1.0, 2.2])
