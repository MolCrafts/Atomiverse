"""Python integration tests for the MD driver running on a molpy.Frame.

Covers rust-frame-lowering-03 ac-002: a Python MD run starts from a
molpy.Frame end to end — the driver borrows the molpy.Frame, advances it,
and writes positions / velocities / energy back into that same frame.

Also asserts ac-001's structural deliverable from the Python side: no
legacy C++ frame type is exposed and atomiverse._convert no longer exists.

Imports use the deep canonical namespaces (spec python-api-namespaces-am1);
``TestTopLevelConvenience`` keeps ONE full run on the top-level re-exports
to prove the two spellings drive the same objects.

``TestCoulombPme`` (spec py-coulomb-pme) covers charged systems: the
``CoulCut`` pair style and the matched ``CoulLong`` + ``KSpacePME`` pair.
Those names are imported INSIDE the test bodies so that this module keeps
collecting on a build whose extension does not bind them yet.

``TestXyzRecorder`` (spec py-recorder-xyz) covers trajectory output: an
``XYZ`` recorder installed through ``MD.set_record``, parsed back off
disk. Same in-body import discipline.

``TestAm1Bomd`` (spec py-am1-forces) covers semiempirical Born-Oppenheimer
MD: ``MD.set_evaluator(AM1(...))``, i.e. an electronic-structure
method in the force slot instead of a classical pair style.

``TestPairStyleCatalogue`` (spec py-pair-styles) covers the nine styles
that widen the bound force-field catalogue — Morse, Buck, Born, Yukawa,
WCA, Dpd, BondFene, DihedralCharmm, ImproperHarmonic — each against a
closed-form energy written out in the test. Same in-body import
discipline.
"""

import importlib
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import molpy

from atomiverse._binding import _cpp, extension_available
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_MD")

import atomiverse as av
from atomiverse.md import MD, InitVelocity
from atomiverse.md.barostat import BerendsenBarostat
from atomiverse.md.integrator import NoseHooverNH, ParrinelloRahmanNPT, VelocityVerlet
from atomiverse.md.thermostat import CSVR, Langevin, NoseHoover
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut
from atomiverse.recorder import Thermo

#: The reciprocal-space solver is compile-optional (``ATV_BUILD_KSPACE``),
#: exactly like PW: the binding is present iff the extension carries it.
#: ``CoulCut`` / ``CoulLong`` are unconditional and are never gated here.
_HAS_KSPACE: bool = extension_available() and hasattr(_cpp, "KSpacePME")


# ── Component construction (deep canonical paths) ───────────────────


class TestComponentConstruction:
    def test_velocity_verlet(self):
        assert VelocityVerlet(0.001) is not None

    def test_init_velocity(self):
        assert InitVelocity(300.0, 42) is not None

    def test_nose_hoover(self):
        assert NoseHoover(300.0, 100.0, 0.001) is not None

    def test_pair_lj_cut(self):
        assert LJCut(0.0104, 3.4, 8.5) is not None

    def test_neighbor_list(self):
        assert NeighborList(8.5) is not None

    def test_neighbor_list_with_skin(self):
        assert NeighborList(8.5, 0.5) is not None

    def test_thermo(self):
        assert Thermo(100) is not None


# ── Driver build ────────────────────────────────────────────────────


class TestMDDriverBuild:
    def test_set_evaluator_lists_supported_types(self):
        with pytest.raises(TypeError, match="PairLJCut") as exc:
            MD(units="lj").set_evaluator(object())
        supported = str(exc.value).split("Supported: ")[1].split(", ")
        assert {"PairLJSoft", "PairCoulSoft", "ChargingWork", "FixOscillatingEfield"} <= set(supported)
        assert supported.count("PairLJPME") == int(_HAS_KSPACE)

    def test_dt_shorthand_builds(self, full_lj_md):
        full_lj_md.build()

    def test_categorical_setters(self):
        sim = MD()
        sim.set_integrator(VelocityVerlet(0.001))
        sim.set_neighbor(NeighborList(8.5))
        sim.set_evaluator(LJCut(0.0104, 3.4, 8.5))
        sim.set_thermo(100)
        sim.build()

    def test_set_thermo_rejects_unknown_cpu_columns(self):
        sim = MD(device="cpu")
        with pytest.raises(ValueError, match="unknown keyword 'invalid'"):
            sim.set_thermo(1, keywords=["invalid"])
        assert sim.set_thermo(1, keywords=[]) is sim

    def test_set_thermo_cpu_pressure(self, full_lj_md, argon_frame, capfd):
        assert full_lj_md.set_thermo(1, keywords=["press"]) is full_lj_md
        full_lj_md.run(argon_frame, 1)
        out = capfd.readouterr()
        assert "Press" in out.out + out.err

    def test_phase_escape_hatch(self):
        sim = MD(dt=0.001)
        sim.on("force").add(NeighborList(8.5), order=-10).add(LJCut(0.0104, 3.4, 8.5))
        sim.build()

    def test_invalid_phase_raises(self):
        sim = MD()
        with pytest.raises(ValueError, match="Unknown phase"):
            sim.on("nonexistent")

    def test_repr(self):
        sim = MD(dt=0.001)
        assert "not built" in repr(sim)
        sim.set_neighbor(NeighborList(8.5))
        sim.set_evaluator(LJCut(0.0104, 3.4, 8.5))
        sim.build()
        assert "built" in repr(sim)


# ── ac-002: MD on a molpy.Frame, end to end ─────────────────────────


class TestMDRunOnMolpyFrame:
    def test_positions_written_back(self, argon_frame, full_lj_md):
        """Positions update in the SAME molpy.Frame after run()."""
        x_before = np.asarray(argon_frame["atoms"]["x"]).copy()
        full_lj_md.run(argon_frame, 10)
        x_after = np.asarray(argon_frame["atoms"]["x"])
        assert not np.allclose(x_before, x_after), (
            "positions should move and be written back into the molpy.Frame"
        )

    def test_velocities_written_back(self, argon_frame, full_lj_md):
        """InitVelocity-seeded velocities land back in the molpy.Frame."""
        full_lj_md.run(argon_frame, 1)
        vx = np.asarray(argon_frame["atoms"]["vx"])
        assert np.any(vx != 0.0), "velocities should be initialized and written back"

    def test_energy_finite(self, argon_frame, full_lj_md):
        """Run yields exact typed metadata, never synthetic result blocks."""
        full_lj_md.run(argon_frame, 5)
        assert "scalars" not in argon_frame.keys()
        assert "stress" not in argon_frame.keys()
        energy = argon_frame.meta["energy"]
        kinetic = argon_frame.meta["kinetic"]
        stress = argon_frame.meta["stress"]
        stress_kinetic = argon_frame.meta["stress_kinetic"]
        assert isinstance(energy, float)
        assert isinstance(kinetic, float)
        assert len(stress) == 6
        assert len(stress_kinetic) == 6
        assert np.isfinite(energy)
        assert np.isfinite(kinetic)
        assert kinetic > 0.0

    def test_forces_finite(self, argon_frame, full_lj_md):
        """Forces written back are finite."""
        full_lj_md.run(argon_frame, 1)
        fx = np.asarray(argon_frame["atoms"]["fx"])
        assert np.all(np.isfinite(fx))

    def test_auto_build(self, argon_frame, full_lj_md):
        """run() compiles the plan automatically."""
        # full_lj_md is not explicitly built; run() must build it.
        full_lj_md.run(argon_frame, 1)

    def test_run_zero_steps(self, argon_frame, full_lj_md):
        atoms = argon_frame["atoms"]
        x = atoms["x"].copy()
        atoms.insert("fx", np.full(len(x), 1e6))
        argon_frame["atoms"] = atoms
        argon_frame.meta["energy"] = 1e6
        full_lj_md.run(argon_frame, 0)
        np.testing.assert_array_equal(argon_frame["atoms"]["x"], x)
        assert np.all(np.abs(argon_frame["atoms"]["fx"]) < 1e6)
        assert argon_frame.meta["energy"] < 0

    def test_missing_required_field_raises(self):
        """A molpy.Frame without atom positions fails loud."""
        frame = molpy.Frame()
        frame.meta["units_style"] = "lj"
        sim = MD(dt=0.001)
        sim.set_neighbor(NeighborList(8.5))
        sim.set_evaluator(LJCut(0.0104, 3.4, 8.5))
        with pytest.raises(RuntimeError, match="atoms"):
            sim.run(frame, 1)

    def test_non_frame_argument_raises(self, full_lj_md):
        """Passing a non-molpy.Frame object fails with a clear message."""
        with pytest.raises(RuntimeError, match="molpy.Frame"):
            full_lj_md.run(object(), 1)


# ── LJ setters: set_type_coeff / set_tail_correction ────────────────


class TestPairLJSetters:
    @staticmethod
    def _energy(frame, lj) -> float:
        sim = MD()
        sim.set_integrator(VelocityVerlet(0.001))
        sim.set_neighbor(NeighborList(8.5))
        sim.set_evaluator(lj)
        sim.run(frame, 0)
        return frame.meta["energy"]

    def test_setters_chain_and_refuse_the_single_type_form(self):
        lj = LJCut([av.LJTypeCoeff(1, 1, 0.0104, 3.4)], 8.5)
        assert lj.set_type_coeff(av.LJTypeCoeff(1, 1, 0.011, 3.4)) is lj
        assert lj.set_tail_correction(True) is lj
        with pytest.raises(Exception, match="single epsilon/sigma"):
            LJCut(0.0104, 3.4, 8.5).set_type_coeff(
                av.LJTypeCoeff(1, 1, 0.011, 3.4))
        fused = av.PairLJCutCoulLong([av.LJTypeCoeff(1, 1, 0.0104, 3.4)],
                                     0.3, 8.5)
        assert fused.set_type_coeff(av.LJTypeCoeff(1, 1, 0.011, 3.4)) is fused
        assert fused.set_tail_correction(True) is fused
        assert fused.set_force_switch(7.0) is fused
        with pytest.raises(ValueError, match="force-switch"):
            fused.set_force_switch(-1.0)

    def test_set_type_coeff_overrides_the_row(self, argon_frame):
        e_ref = self._energy(argon_frame, LJCut(0.011, 3.4, 8.5))
        typed = LJCut([av.LJTypeCoeff(1, 1, 0.0104, 3.4)], 8.5)
        typed.set_type_coeff(av.LJTypeCoeff(1, 1, 0.011, 3.4))
        assert self._energy(argon_frame, typed) == pytest.approx(e_ref,
                                                                 rel=1e-12)

    def test_typed_table_needs_the_type_id_column(self):
        """A per-type table keys on ``atoms.type_id``. A frame that carries
        only the species (``atomic_number``) is refused with the how-to —
        the table is never keyed on Z, and absent types are not zeros."""
        atoms = molpy.Block()
        atoms.insert("x", np.array([0.0, 3.8], dtype=np.float64))
        atoms.insert("y", np.zeros(2, dtype=np.float64))
        atoms.insert("z", np.zeros(2, dtype=np.float64))
        atoms.insert("mass", np.full(2, 39.948, dtype=np.float64))
        atoms.insert("atomic_number", np.full(2, 18, dtype=np.uint32))
        frame = molpy.Frame()
        frame.meta["units_style"] = "lj"
        frame["atoms"] = atoms
        frame.box = molpy.Box.cube(20.0)
        typed = LJCut([av.LJTypeCoeff(18, 18, 0.0104, 3.4)], 8.5)
        with pytest.raises(RuntimeError, match="type_id"):
            self._energy(frame, typed)
        # The single-pair form reads no type and runs on the same frame.
        assert np.isfinite(self._energy(frame, LJCut(0.0104, 3.4, 8.5)))

    def test_tail_adds_the_lammps_tail_over_volume(self, argon_frame):
        eps, sig, rc = 0.0104, 3.4, 8.5
        e_off = self._energy(argon_frame, LJCut(eps, sig, rc))
        e_on = self._energy(argon_frame,
                            LJCut(eps, sig, rc).set_tail_correction(True))
        n, volume = 8, 6.8 ** 3  # conftest argon_frame: 2^3 lattice, 3.4 A
        s6 = sig ** 6
        etail = (8.0 * math.pi * n * n * eps * s6 * (s6 - 3.0 * rc ** 6)
                 / (9.0 * rc ** 9))
        assert e_on - e_off == pytest.approx(etail / volume, rel=1e-10)


# ── Late reconfiguration is refused (the MC late-setter contract) ───
#
# `Driver::build()` consumes its pending registrations, so a re-build is
# not a repeatable operation: everything registered before the first
# `run()` is gone from the driver's pending list afterwards. A setter
# called after `run()` therefore cannot reach the compiled plan, and the
# facade's "re-build because a setter ran" path (md/__init__.py: every
# `set_*` clears `_built`) recompiles from whatever happens to be left.
#
# MC already ships the contract this pins for MD — bind_mc.cpp
# `require_configurable_`: a setter after the first `run()` raises
# std::runtime_error naming the setter and telling the caller to build a
# new object. MD must refuse the same way, and the facade's
# re-build-after-run path goes away with it.
#
# Whether the guard lands in the Python facade or in bind_md.cpp is the
# implementer's call: nanobind maps std::runtime_error to RuntimeError,
# so these cases read the same either way.

#: Contract substring pinned for the implementer. The refusal message
#: must contain this phrase; cases 1-3 additionally require it to name
#: the refused setter, exactly as `require_configurable_` does
#: (bind_mc.cpp:269 — `std::string(setter) + ": ..."`). Everything else
#: in the message (the "construct a new MD" how-to) is free text.
_LATE_SETTER_MATCH: str = r"already run"


class TestMdLateSetters:
    """Reconfiguring an MD after its first ``run()`` fails loud.

    Measured on dev before the fix (none of 1-4 refuses):

    * ``set_evaluator`` — the setter itself is accepted and silently
      dropped; the *next* ``run()`` dies in the re-build with
      ``"MD::build(): component 'lj' is a NeighborConsumer but no
      neighbor list was registered"`` — loud, but blaming a neighbor
      list the caller did register.
    * ``set_integrator`` / ``set_thermo`` / ``set_observer`` /
      ``set_neighbor`` — same shape, and the next ``run()`` dies with
      ``"driver build: missing required Integrator"``. Re-calling
      ``set_integrator`` does not repair it: the categorical slot is
      consumed too, so the message names the one component the caller
      just installed.
    * ``on(phase)`` and ``on(phase).add(...)`` are accepted with no
      error at all.

    So today the observable is a misleading component-validation error
    (or silence), never the configuration contract.
    """

    _STEPS: int = 2

    def test_late_set_evaluator_raises(
        self, argon_frame: "molpy.Frame", full_lj_md: MD
    ) -> None:
        """A force term added after the run cannot reach the plan."""
        full_lj_md.run(argon_frame, self._STEPS)
        with pytest.raises(RuntimeError, match=_LATE_SETTER_MATCH) as excinfo:
            full_lj_md.set_evaluator(LJCut(0.0104, 3.4, 8.5))
        assert "set_evaluator" in str(excinfo.value), (
            "the refusal must name the setter it refused, like bind_mc.cpp's "
            "require_configurable_"
        )

    def test_late_set_integrator_raises(
        self, argon_frame: "molpy.Frame", full_lj_md: MD
    ) -> None:
        """Swapping the integrator mid-chain is a new configuration.

        This is the mirror of the evaluator case and the reason the
        refusal cannot be left to build-time validation: a re-build that
        happens to satisfy its component checks would run *something*,
        just not the Hamiltonian the caller configured.
        """
        full_lj_md.run(argon_frame, self._STEPS)
        with pytest.raises(RuntimeError, match=_LATE_SETTER_MATCH) as excinfo:
            full_lj_md.set_integrator(VelocityVerlet(0.001))
        assert "set_integrator" in str(excinfo.value)

    def test_late_set_thermo_raises(
        self, argon_frame: "molpy.Frame", full_lj_md: MD
    ) -> None:
        """Even a harmless-looking cadence change is a reconfiguration.

        ``set_thermo`` changes no physics, which is exactly why it must
        refuse: today it is the cheapest way to detonate the next
        ``run()`` with an error about a missing integrator.
        """
        full_lj_md.run(argon_frame, self._STEPS)
        with pytest.raises(RuntimeError, match=_LATE_SETTER_MATCH) as excinfo:
            full_lj_md.set_thermo(100)
        assert "set_thermo" in str(excinfo.value)

    def test_late_on_phase_raises(
        self, argon_frame: "molpy.Frame", full_lj_md: MD
    ) -> None:
        """The escape hatch refuses at ``on()``, not at ``add()``.

        PINNED FOR THE IMPLEMENTER: ``on(phase)`` is the registration
        entry point and today it is also what clears ``_built``, so it is
        the earliest and cleanest observable — a caller who has already
        run gets the contract before touching a component, and
        ``PhaseBuilder`` needs no guard of its own. Naming the entry
        point in the message is expected but not asserted here.
        """
        full_lj_md.run(argon_frame, self._STEPS)
        with pytest.raises(RuntimeError, match=_LATE_SETTER_MATCH):
            full_lj_md.on("force")

    def test_two_runs_same_config_still_work(
        self, argon_frame: "molpy.Frame", full_lj_md: MD
    ) -> None:
        """Chunked runs stay legal: the refusal is about *changing* the
        configuration, never about running again.

        The second leg must also still advance the frame — a guard that
        turned ``run()`` itself into a one-shot would pass the four cases
        above and break this one.
        """
        full_lj_md.run(argon_frame, self._STEPS)
        x_mid = np.asarray(argon_frame["atoms"]["x"], dtype=np.float64).copy()

        full_lj_md.run(argon_frame, self._STEPS)
        x_after = np.asarray(argon_frame["atoms"]["x"], dtype=np.float64)

        assert np.any(x_after != x_mid), (
            "the second run() of an unchanged configuration must keep "
            "advancing the same compiled plan"
        )
        assert np.isfinite(float(argon_frame.meta["energy"]))


# ── Top-level convenience spelling: same objects, same physics ──────


class TestTopLevelConvenience:
    def test_full_run_via_top_level_names(self, argon_frame):
        """One complete LJ run built entirely from the top-level
        re-exports (av.MD, av.PairLJCut, ...) — proving the convenience
        spelling drives the same identity-re-exported classes as the
        deep canonical paths used everywhere else in this file."""
        assert av.MD is MD
        assert av.PairLJCut is LJCut
        cutoff = 8.5
        sim = av.MD()
        sim.set_integrator(av.VelocityVerlet(0.001))
        sim.set_observer(av.InitVelocity(10.0, 42))
        sim.set_neighbor(av.NeighborList(cutoff))
        sim.set_evaluator(av.PairLJCut(0.0104, 3.4, cutoff))
        x_before = np.asarray(argon_frame["atoms"]["x"]).copy()
        sim.run(argon_frame, 10)
        x_after = np.asarray(argon_frame["atoms"]["x"])
        assert not np.allclose(x_before, x_after)
        energy = float(argon_frame.meta["energy"])
        assert np.isfinite(energy)


# ── ac-001: no legacy frame binding / no _convert on the surface ────


class TestFrameBindingRemoved:
    def test_no_cpuframe_on_extension(self):
        from atomiverse._binding import _cpp

        assert not hasattr(_cpp, "Cpu" + "Frame")  # token split: ac-002 grep gate

    def test_no_frame_attr_on_package(self):
        # Frame and Block have one owner: molpy.
        assert not hasattr(av, "Frame")
        assert not hasattr(av, "Block")

    @pytest.mark.parametrize("name", ("Frame", "Block"))
    def test_no_frame_or_block_import(self, name):
        with pytest.raises(ImportError):
            exec(f"from atomiverse import {name}", {})

    def test_convert_module_gone(self):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("atomiverse._convert")

    def test_device_compatibility_module_gone(self):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("atomiverse._device")


# ── NPT helpers (module level: shared by the barostat/ramp cases) ───


def _independent_argon_frame(reference: "molpy.Frame") -> "molpy.Frame":
    """Build a fresh molpy.Frame from *reference*'s atoms and cubic cell.

    ``molpy.Frame.copy()`` hands out column storage that is still shared
    with its source, so a two-leg comparison rebuilds the columns instead
    — the two frames must be advanced completely independently.
    """
    src = reference["atoms"]
    atoms = molpy.Block()
    for key in ("x", "y", "z", "mass"):
        atoms.insert(key, np.array(src[key], dtype=np.float64))
    atoms.insert("atomic_number", np.array(src["atomic_number"], dtype=np.uint32))
    frame = molpy.Frame()
    frame.meta["units_style"] = reference.meta["units_style"]
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(float(np.asarray(reference.box.lengths)[0]))
    return frame


def _kinetic_from_columns(frame: "molpy.Frame") -> float:
    """Kinetic energy from the frame's own mass/velocity columns.

    Units are amu·Å²/fs² (the eV factor is deliberately not applied): the
    value is only ever compared against another value from this same
    function, and reading it off the columns keeps the assertion
    independent of the ``kinetic`` meta plumbing.
    """
    atoms = frame["atoms"]
    mass = np.asarray(atoms["mass"], dtype=np.float64)
    v_sq = sum(
        np.asarray(atoms[component], dtype=np.float64) ** 2
        for component in ("vx", "vy", "vz")
    )
    return float(0.5 * np.sum(mass * v_sq))


#: These cases run in LAMMPS ``units metal`` (eV, Å, g/mol, ps, K, bar):
#: one fs is 1e-3 ps.
_FS: float = 1.0e-3


class TestThermostatsAndNpt:
    @pytest.fixture(autouse=True)
    def physical_units(self, argon_frame):
        argon_frame.meta["units_style"] = "metal"

    """NVT via Langevin/CSVR and NPT via NoseHooverNH (LAMMPS `fix npt`).

    The argon recipe is in LAMMPS ``units metal``: temperatures in K,
    pressures in bar, times in ps (``_FS`` per fs).
    """


    #: Barostat cases need a real timestep: the 0.001 fs of the NVE smokes
    #: advances 5 as of physical time, which no cell can respond to. The Ar
    #: step of regressions/md/npt/pr_npt_lj.cpp is 1.0 fs; 4.0 fs
    #: is still ~1/450 of the Ar LJ oscillation period (~1.8 ps) and buys
    #: the same physical time in a quarter of the steps, which is what
    #: keeps these cases inside the suite's seconds-scale budget.
    _DT = 4.0 * _FS
    _CUTOFF = 8.5

    def _lj_no_integrator(self) -> MD:
        """Ar LJ recipe + seeded velocities; the caller installs the
        integrator (plain, NPT, or plain-plus-barostat)."""
        sim = MD(units="metal")
        sim.set_observer(InitVelocity(10.0, 42))
        sim.set_neighbor(NeighborList(self._CUTOFF))
        sim.set_evaluator(LJCut(0.0104, 3.4, self._CUTOFF))
        return sim

    def _lj_nvt(self, thermostat) -> MD:
        cutoff = 8.5
        sim = MD(units="metal")
        sim.set_integrator(VelocityVerlet(0.001 * _FS))
        sim.set_observer(InitVelocity(10.0, 42))
        sim.set_thermostat(thermostat)
        sim.set_neighbor(NeighborList(cutoff))
        sim.set_evaluator(LJCut(0.0104, 3.4, cutoff))
        return sim

    def test_langevin_continues_noise_with_integrator_timestep(self, argon_frame):
        def trajectory(chunks, thermostat_dt):
            frame = _independent_argon_frame(argon_frame)
            sim = MD(device="cpu", units="metal")
            sim.set_integrator(VelocityVerlet(_FS))
            sim.set_thermostat(Langevin(80, 80, 0.1, thermostat_dt, 42))
            for steps in chunks:
                sim.run(frame, steps)
            return np.stack([frame["atoms"][k] for k in ("vx", "vy", "vz", "fx", "fy", "fz")])

        expected = trajectory([7], _FS)
        assert np.any(expected)
        np.testing.assert_allclose(
            trajectory([0, 3, 4], 2 * _FS), expected, rtol=1e-9, atol=0, equal_nan=False
        )

    def test_langevin_nvt_smoke(self, argon_frame):
        sim = self._lj_nvt(Langevin(10.0, 10.0, 100.0 * _FS, 0.001 * _FS, 7))
        sim.run(argon_frame, 5)
        assert np.isfinite(argon_frame.meta["energy"])
        assert argon_frame.meta["kinetic"] > 0.0

    def test_csvr_nvt_smoke(self, argon_frame):
        sim = self._lj_nvt(CSVR(10.0, 50.0 * _FS, 0.001 * _FS, 7))
        sim.run(argon_frame, 5)
        assert np.isfinite(argon_frame.meta["energy"])
        assert argon_frame.meta["kinetic"] > 0.0

    def test_npt_smoke(self, argon_frame):
        cutoff = 8.5
        sim = MD(units="metal")
        sim.set_integrator(NoseHooverNH(10.0, 100.0 * _FS, 0.0, 1000.0 * _FS, 0.001 * _FS))
        sim.set_observer(InitVelocity(10.0, 42))
        sim.set_neighbor(NeighborList(cutoff))
        sim.set_evaluator(LJCut(0.0104, 3.4, cutoff))
        sim.run(argon_frame, 5)
        assert np.isfinite(argon_frame.meta["energy"])

    def test_zero_momentum_observer_removes_drift(self, argon_frame):
        from atomiverse.md import ZeroMomentum

        sim = self._lj_nvt(CSVR(10.0, 50.0 * _FS, 0.001 * _FS, 7))
        sim.set_observer(ZeroMomentum(1))
        sim.run(argon_frame, 3)
        atoms = argon_frame["atoms"]
        mass = np.asarray(atoms["mass"])
        for axis in ("vx", "vy", "vz"):
            assert abs(np.sum(mass * np.asarray(atoms[axis]))) < 1e-10
        with pytest.raises(ValueError, match="interval must be positive"):
            MD(units="metal").set_observer(ZeroMomentum(0))

    def test_set_thermostat_rejects_unknown_type(self, argon_frame):
        sim = MD(units="metal")
        with pytest.raises(TypeError, match="NoseHoover, Langevin, or CSVR"):
            sim.set_thermostat(VelocityVerlet(0.001 * _FS))

    def test_set_integrator_accepts_npt(self):
        sim = MD(units="metal")
        sim.set_integrator(NoseHooverNH(300.0, 100.0 * _FS, 0.0, 1000.0 * _FS, 0.5 * _FS))

    # ── py-md-npt: PR-NPT, Berendsen, and the NoseHooverNH knob tail ──

    def test_pr_npt_smoke(self, argon_frame):
        """Parrinello-Rahman NPT: finite energy and a cell that responds.

        The fixture lattice sits at r = sigma, compressed relative to the
        LJ minimum at 2^(1/6) sigma, so a P_target = 0 barostat has to
        expand it — the setup of regressions/md/pr_npt_lj.
        """
        volume_before = argon_frame.box.volume()
        sim = self._lj_no_integrator()
        # ctor order is T, P_target, tau_T, tau_P, dt — NOT NoseHooverNH's
        # T, tau_T, P_target, tau_P, dt.
        sim.set_integrator(ParrinelloRahmanNPT(
                10.0, 0.0, 100.0 * _FS, 1000.0 * _FS, self._DT
            ))
        sim.run(argon_frame, 10)
        assert np.isfinite(argon_frame.meta["energy"])
        volume_after = argon_frame.box.volume()
        assert np.isfinite(volume_after)
        assert volume_after > 0.0
        assert abs(volume_after - volume_before) > 1e-9 * volume_before, (
            "NPT ran but frame.box is unchanged — the barostatted cell must "
            "be written back into the molpy.Frame"
        )

    def test_berendsen_smoke(self, argon_frame):
        """Berendsen barostat rides alongside VelocityVerlet via
        set_barostat and relaxes the compressed cell toward P_target."""
        volume_before = argon_frame.box.volume()
        sim = self._lj_no_integrator()
        sim.set_integrator(VelocityVerlet(self._DT))
        # The modulus is in the run's pressure unit like the target: an
        # argon-like 1e4 bar (the old 1.0 meant 1 eV/A^3 in lj).
        sim.set_barostat(BerendsenBarostat(0.0, 1000.0 * _FS, self._DT, 1.0e4))
        sim.run(argon_frame, 10)
        assert np.isfinite(argon_frame.meta["energy"])
        volume_after = argon_frame.box.volume()
        assert np.isfinite(volume_after)
        assert volume_after > 0.0
        assert abs(volume_after - volume_before) > 1e-9 * volume_before, (
            "Berendsen barostat ran but frame.box is unchanged"
        )

    def test_berendsen_stationary_continuation(self):
        frame = molpy.Frame()
        frame.meta["units_style"] = "lj"
        frame.box = molpy.Box.cube(10)
        atoms = molpy.Block()
        atoms.insert("type_id", np.ones(2, dtype=np.uint32))
        atoms.insert("mass", np.ones(2))
        for axis in "xyz":
            atoms.insert(axis, np.array([1.0, 6.0]))
            atoms.insert("v" + axis, np.zeros(2))
        frame["atoms"] = atoms
        sim = MD(device="cpu", units="lj")
        sim.set_integrator(VelocityVerlet(0.002))
        sim.set_neighbor(NeighborList(2.5, 0.3))
        sim.set_evaluator(LJCut(1.0, 1.0, 2.5))
        sim.set_barostat(BerendsenBarostat(0.0, 1.0, 0.002))
        for steps in (1, 2):
            sim.run(frame, steps)
            np.testing.assert_array_equal(frame.box.lengths, [10.0] * 3)
            for axis in "xyz":
                np.testing.assert_array_equal(frame["atoms"][axis], [1.0, 6.0])
                for prefix in ("v", "f"):
                    np.testing.assert_array_equal(frame["atoms"][prefix + axis], 0.0)

    def test_set_barostat_rejects_unknown_type(self):
        sim = MD(units="metal")
        with pytest.raises(TypeError, match="BerendsenBarostat"):
            sim.set_barostat(VelocityVerlet(self._DT))

    def test_set_integrator_accepts_pr_npt(self):
        sim = MD(units="metal")
        sim.set_integrator(ParrinelloRahmanNPT(300.0, 0.0, 100.0 * _FS, 1000.0 * _FS, 0.5 * _FS))

    def test_npt_couple_axis_freezes_axis(self, argon_frame):
        """couple_axis[2] = False freezes the z edge exactly while the
        barostatted x edge still breathes under the pressure offset."""
        lengths_before = np.asarray(argon_frame.box.lengths, dtype=np.float64).copy()
        sim = self._lj_no_integrator()
        sim.set_integrator(
            NoseHooverNH(
                10.0,
                100.0 * _FS,
                0.0,
                1000.0 * _FS,
                self._DT,
                couple_axis=(True, True, False),
            )
        )
        sim.run(argon_frame, 10)
        lengths_after = np.asarray(argon_frame.box.lengths, dtype=np.float64)
        assert lengths_after[2] == lengths_before[2], (
            "couple_axis z is off: Lz must be bitwise unchanged"
        )
        assert lengths_after[0] != lengths_before[0], (
            "couple_axis x is on: Lx must respond to the pressure offset"
        )

    def test_npt_t_stop_ramp_heats(self, argon_frame):
        """A live T_stop ramp injects heat; T_stop == T_target does not.

        Both legs start from the same fixture state with seed 42 and a
        near-rigid cell (tau_P = 1e5 fs), so the thermostat setpoint is the
        only difference between them.

        Margin: the ramp spans the whole run, so the setpoint reaches
        T_stop by the last step whatever the step count. With the Nose-
        Hoover mismatch term saturating at ~1/tau_T^2 the velocity scale
        grows like exp(t^2 / 2 tau_T^2); 25 steps of 4 fs against
        tau_T = 60 fs is t = 1.67 tau_T, i.e. of order 10x in kinetic
        energy — and 100x the base temperature is available as headroom,
        so the strict inequality has a wide margin without any long run.
        tau_T = 15 dt also keeps the chain far from its stability limit.
        """
        frame_flat = _independent_argon_frame(argon_frame)
        frame_ramped = _independent_argon_frame(argon_frame)

        flat = self._lj_no_integrator()
        flat.set_integrator(
            NoseHooverNH(
                10.0, 60.0 * _FS, 0.0, 1.0e5 * _FS, self._DT, T_stop=10.0
            )
        )
        flat.run(frame_flat, 25)

        ramped = self._lj_no_integrator()
        ramped.set_integrator(
            NoseHooverNH(
                10.0, 60.0 * _FS, 0.0, 1.0e5 * _FS, self._DT, T_stop=1000.0
            )
        )
        ramped.run(frame_ramped, 25)

        kinetic_flat = _kinetic_from_columns(frame_flat)
        kinetic_ramped = _kinetic_from_columns(frame_ramped)
        assert np.isfinite(kinetic_flat)
        assert np.isfinite(kinetic_ramped)
        assert kinetic_ramped > kinetic_flat, (
            f"T_stop ramp did not heat the system: "
            f"ramped={kinetic_ramped!r} vs flat={kinetic_flat!r}"
        )

    def test_npt_chain_lengths_and_continuation(self, argon_frame):
        def volume(mt, mp, chunks):
            frame = _independent_argon_frame(argon_frame)
            sim = self._lj_no_integrator()
            sim.set_integrator(
                NoseHooverNH(
                    20.0, 60 * _FS, 0.0, 500 * _FS, self._DT, mtchain=mt, mpchain=mp
                )
            )
            for steps in chunks:
                sim.run(frame, steps)
            return frame.box.volume()

        both = volume(3, 3, [20])
        assert volume(3, 3, [0, 1, 19]) == pytest.approx(both, rel=1e-12)
        for mt, mp in [(1, 3), (3, 1)]:
            assert abs(volume(mt, mp, [20]) - both) > 1e-8 * both

    def test_npt_knobs_accepted(self, argon_frame):
        """drag / mtchain / mpchain reach the C++ ctor and still integrate."""
        sim = self._lj_no_integrator()
        sim.set_integrator(
            NoseHooverNH(
                10.0,
                100.0 * _FS,
                0.0,
                1000.0 * _FS,
                self._DT,
                drag=0.5,
                mtchain=4,
                mpchain=4,
            )
        )
        sim.run(argon_frame, 5)
        assert np.isfinite(argon_frame.meta["energy"])


# ── py-coulomb-pme: charged systems ─────────────────────────────────
#
# Geometry and Ewald settings mirror regressions/md/npt exactly
# (reg_npt_pme_nacl.cpp `nacl()` / `electrostatic_energy()`): 4³ = 64 ions
# on a rock-salt lattice with alternating (-1)^(i+j+k) site charges, so the
# cell is neutral; nearest-neighbour spacing d = a₀/2 at the experimental
# a₀ = 5.6402 Å; real-space cutoff 5.0 Å, deliberately below L/2 = 5.64 Å
# for the minimum-image convention; α = 3.5/r_c (erfc(3.5) ≈ 7e-7); PME
# grid spacing 0.5 Å at B-spline order 6.

_NACL_SIDE: int = 4
_NACL_D: float = 2.8201  # nearest-neighbour spacing [Å]
_NACL_CUTOFF: float = 5.0  # real-space cutoff [Å]
_NACL_ALPHA: float = 3.5 / _NACL_CUTOFF  # Ewald splitting [1/Å]
_PME_SPACING: float = 0.5  # [Å]
_PME_ORDER: int = 6

#: [1/Å], Ewald rule-of-thumb for the 3.0 Å Ar cutoff — the chargeless-frame
#: cases reuse the α = 3.5/r_c rule on the Ar fixture's smaller cell.
_ARGON_ALPHA: float = 3.5 / 3.0

#: HARD-CODED GOLDEN — Madelung constant of the rock-salt lattice, from
#: regressions/md/npt/REFERENCE.md §1 (Ziman, *Principles of the
#: Theory of Solids*, 2nd ed., Cambridge 1972, §2.3). Not measured here.
_MADELUNG: float = 1.747564594633182

#: HARD-CODED GOLDEN — LAMMPS `units metal` `qqr2e` (src/update.cpp), the
#: Coulomb constant of the run: E = k_e q_i q_j / r [eV].
_COULOMB_EV_A: float = 14.399645


def _nacl_frame(d: float = _NACL_D) -> "molpy.Frame":
    """Rock-salt NaCl mini cell with a per-atom ``charge`` column.

    @param d: Nearest-neighbour spacing [Å]; the cubic cell edge is 4·d.
    @return A neutral 64-ion molpy.Frame (Na⁺ = +1 e, Cl⁻ = −1 e).
    """
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    charges: list[float] = []
    masses: list[float] = []
    numbers: list[int] = []
    for i in range(_NACL_SIDE):
        for j in range(_NACL_SIDE):
            for k in range(_NACL_SIDE):
                sodium = (i + j + k) % 2 == 0
                xs.append(i * d)
                ys.append(j * d)
                zs.append(k * d)
                charges.append(1.0 if sodium else -1.0)
                masses.append(22.9898 if sodium else 35.453)
                numbers.append(11 if sodium else 17)
    atoms = molpy.Block()
    atoms.insert("x", np.array(xs, dtype=np.float64))
    atoms.insert("y", np.array(ys, dtype=np.float64))
    atoms.insert("z", np.array(zs, dtype=np.float64))
    atoms.insert("charge", np.array(charges, dtype=np.float64))
    atoms.insert("mass", np.array(masses, dtype=np.float64))
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(_NACL_SIDE * d)
    return frame


@pytest.fixture
def nacl_frame() -> "molpy.Frame":
    """Neutral rock-salt NaCl mini cell at the experimental spacing."""
    return _nacl_frame()


class TestCoulombPme:
    """Charged periodic MD from Python (spec py-coulomb-pme).

    The new names are imported inside each test body: until the bindings
    land the import IS the failure, and the rest of this module still
    collects. ``KSpacePME`` cases are capability-gated on the extension
    like PW; ``CoulCut`` / ``CoulLong`` are unconditional.
    """

    @staticmethod
    def _md_with(*evaluators: object, cutoff: float = _NACL_CUTOFF) -> MD:
        """MD carrying *evaluators* plus the regression's neighbor list.

        Units metal (eV, Å, e). The integrator is a 1e-6 ps VelocityVerlet
        with no InitVelocity: perfect rock salt has zero net force on every
        ion by symmetry, so one step is a static single point on stationary
        atoms.
        """
        sim = MD(units="metal")
        sim.set_integrator(VelocityVerlet(1.0e-6))
        sim.set_neighbor(NeighborList(cutoff, 0.3))
        for evaluator in evaluators:
            sim.set_evaluator(evaluator)
        return sim

    @pytest.mark.skipif(
        not _HAS_KSPACE, reason="extension built without ATV_BUILD_KSPACE"
    )
    def test_nacl_pme_matches_madelung(self, nacl_frame: "molpy.Frame") -> None:
        """CoulLong + KSpacePME reproduce the Madelung lattice energy.

        E = −½ N M k_e / d with the hard-coded constants above; tolerance
        5e-4 relative is the PME discretization budget pinned by
        regressions/md/npt/REFERENCE.md §1 (measured there: 3.8e-8).
        """
        from atomiverse.longrange import CoulLong, KSpacePME

        sim = self._md_with(
            CoulLong(_NACL_ALPHA, _NACL_CUTOFF),
            KSpacePME(_NACL_ALPHA, _PME_SPACING, _PME_ORDER),
        )
        sim.run(nacl_frame, 1)
        energy = float(nacl_frame.meta["energy"])
        n_ions = _NACL_SIDE**3
        e_ref = -0.5 * n_ions * _MADELUNG * _COULOMB_EV_A / _NACL_D
        assert abs(energy / e_ref - 1.0) <= 5e-4, (
            f"electrostatic energy {energy!r} eV is more than 5e-4 from the "
            f"Madelung reference {e_ref!r} eV"
        )

    def test_coul_cut_smoke(self, nacl_frame: "molpy.Frame") -> None:
        """The truncated Coulomb pair style needs no reciprocal partner and
        returns a finite, attractive lattice energy."""
        from atomiverse.potentials.pair import CoulCut

        sim = self._md_with(CoulCut(_NACL_CUTOFF))
        sim.run(nacl_frame, 1)
        energy = float(nacl_frame.meta["energy"])
        assert np.isfinite(energy)
        assert energy < 0.0, f"a neutral rock-salt lattice binds; got E = {energy!r} eV"

    def test_coul_cut_missing_charge_raises(self, argon_frame: "molpy.Frame") -> None:
        """A Coulomb evaluator on a frame with no ``charge`` column fails
        loud instead of silently zero-filling the charges.

        The Ar fixture carries no charge column; the cutoff is 3.0 Å so the
        6.8 Å cell still satisfies the minimum-image convention and the
        missing column is the only defect in the setup.
        """
        from atomiverse.potentials.pair import CoulCut

        assert "charge" not in argon_frame["atoms"].keys(), (
            "fixture drift: this case needs a frame WITHOUT a charge column"
        )
        sim = self._md_with(CoulCut(3.0), cutoff=3.0)
        with pytest.raises(RuntimeError, match="charge"):
            sim.run(argon_frame, 1)

    @pytest.mark.skipif(
        not _HAS_KSPACE, reason="extension built without ATV_BUILD_KSPACE"
    )
    def test_pme_missing_charge_raises(self, argon_frame: "molpy.Frame") -> None:
        """The Ewald pair fails the same way on a chargeless frame."""
        from atomiverse.longrange import CoulLong, KSpacePME

        assert "charge" not in argon_frame["atoms"].keys(), (
            "fixture drift: this case needs a frame WITHOUT a charge column"
        )
        sim = self._md_with(
            CoulLong(_ARGON_ALPHA, 3.0),
            KSpacePME(_ARGON_ALPHA, _PME_SPACING, _PME_ORDER),
            cutoff=3.0,
        )
        with pytest.raises(RuntimeError, match="charge"):
            sim.run(argon_frame, 1)

    @pytest.mark.skipif(
        not _HAS_KSPACE, reason="extension built without ATV_BUILD_KSPACE"
    )
    def test_pppm_from_accuracy_matches_lammps_init(self) -> None:
        """``KSpacePPPM.from_accuracy`` picks LAMMPS's alpha and mesh.

        40 alternating ±1 charges in a 12 × 13 × 14 cell,
        ``pair_style coul/long 6.0``, ``kspace_style pppm 1e-4``,
        ``kspace_modify order 6``, ``units metal`` (the oracle's: 12³,
        G = 0.46340394; tests/core/test_pppm_accuracy.cpp, case ortho_o6).
        The parameters then run as an explicit-mesh solver.
        """
        from atomiverse.longrange import CoulLong, KSpacePPPM

        n = 40
        i = np.arange(n, dtype=np.float64)
        lengths = np.array([12.0, 13.0, 14.0])
        frac = np.stack(
            [
                np.fmod(0.137 + 0.618034 * i, 1.0),
                np.fmod(0.291 + 0.414214 * i, 1.0),
                np.fmod(0.533 + 0.732051 * i, 1.0),
            ],
            axis=1,
        )
        pos = frac * lengths
        atoms = molpy.Block()
        atoms.insert("x", pos[:, 0].copy())
        atoms.insert("y", pos[:, 1].copy())
        atoms.insert("z", pos[:, 2].copy())
        atoms.insert("charge", np.where(np.arange(n) % 2 == 0, 1.0, -1.0))
        atoms.insert("mass", np.full(n, 1.0))
        atoms.insert("atomic_number", np.full(n, 3, dtype=np.uint32))
        frame = molpy.Frame()
        frame.meta["units_style"] = "metal"
        frame["atoms"] = atoms
        frame.box = molpy.Box.ortho(lengths)

        p = KSpacePPPM.from_accuracy(frame, 1e-4, 6.0, order=6, units="metal")
        assert tuple(p.mesh) == (12, 12, 12)
        assert p.order == 6
        assert abs(p.alpha - 0.46340394) <= 6e-8 * 0.46340394
        fixed = KSpacePPPM.from_accuracy(
            frame, 1e-4, 6.0, order=6, alpha=0.3, units="metal"
        )
        assert fixed.alpha == 0.3
        with pytest.raises(ValueError):
            KSpacePPPM(0.3, mesh=(12, 0, 12))

        # Same alpha for the real-space half; a 5 Å real-space cutoff keeps
        # the minimum-image bound of the 12 Å edge.
        sim = self._md_with(CoulLong(p.alpha, 5.0), p, cutoff=5.0)
        sim.run(frame, 1)
        energy = float(frame.meta["energy"])
        assert np.isfinite(energy)

    @pytest.mark.skipif(
        not _HAS_KSPACE, reason="extension built without ATV_BUILD_KSPACE"
    )
    def test_pme_without_real_partner_raises(self) -> None:
        """Reciprocal space alone is not a Hamiltonian: the driver requires
        exactly one matched real-space partner."""
        from atomiverse.longrange import KSpacePME

        sim = self._md_with(KSpacePME(_NACL_ALPHA, _PME_SPACING, _PME_ORDER))
        with pytest.raises(RuntimeError, match="requires exactly one"):
            sim.build()

    def test_coul_long_without_reciprocal_raises(self) -> None:
        """Real space alone is not a Hamiltonian either: the damped
        short-range Ewald term requires its reciprocal partner."""
        from atomiverse.longrange import CoulLong

        sim = self._md_with(CoulLong(_NACL_ALPHA, _NACL_CUTOFF))
        with pytest.raises(RuntimeError, match="requires exactly one"):
            sim.build()


# ── py-pair-styles: the wider pair / bonded catalogue ───────────────
#
# Nine styles widen the bound catalogue: the pair styles Morse, Buck,
# Born, Yukawa, WCA and Dpd, and the bonded styles BondFene,
# DihedralCharmm and ImproperHarmonic. Every case here is a STATIC
# single point against a closed form written out in the test — the
# spec's ac-002 — never a value read back off ATV.
#
# Two structural facts these cases rely on:
#
# * None of the six pair styles is a ``NeighborConsumer`` (each header
#   withdraws the consumer view: pair_morse.h:43, pair_buck.h:39,
#   pair_born.h:83, pair_yukawa.h:25, pair_wca.h:23, pair_dpd.h:42), so
#   no ``NeighborList`` is installed anywhere below. A style that started
#   demanding one would fail these tests at build, loudly.
# * ``atoms.type_id`` is what becomes the CPU frame's per-atom force-field
#   type; ``atoms.atomic_number`` is the species and is never a table key.
#   Type keys handed to ``Born`` from Python are therefore type ids: the Ar
#   dimer below is type 1 and keys {1, 1}.
#
# The new names are imported inside the test bodies, like TestCoulombPme:
# until the bindings land the import IS the failure and this module keeps
# collecting.

#: Cubic cell edge [Å] for the two-atom pair fixture. Every cutoff used
#: below is ≤ L/2 = 10 Å, so the single pair is counted exactly once
#: under the minimum-image convention.
_PAIR_BOX: float = 20.0

#: Argon: the fixture's element (species only; no table keys on it).
_PAIR_Z: int = 18
#: The fixture's force-field type — the value a per-type table keys on.
_PAIR_TYPE: int = 1
_PAIR_MASS: float = 39.948  # [amu]

#: Timestep (lj time) the static single point installs. ``MD.run(frame, 0)``
#: only evaluates the setup forces, so no step is taken and the value never
#: moves an atom; MD still needs an integrator to build.
_STATIC_DT: float = 1.0e-6

#: Absolute energy tolerance [eV] for the closed forms. The kernels and
#: the tests evaluate the same double-precision expression in a slightly
#: different association order, which is a ~1e-13 eV effect on the
#: largest value here (509 eV); the C++ twins of these cases assert 1e-12
#: on their own frames.
_ENERGY_TOL: float = 1.0e-9


def _pair_frame(r: float) -> "molpy.Frame":
    """Two argon atoms separated by *r* along +x in a 20 Å cubic cell.

    No velocity, force or charge column: the driver materializes what it
    needs, and leaving them out is what makes the run a static single
    point at the geometry written here.

    @param r: Separation [Å] of the two atoms.
    @return A 2-atom molpy.Frame (atomic_number 18, type_id 1,
            mass 39.948 amu).
    """
    atoms = molpy.Block()
    atoms.insert("x", np.array([0.0, r], dtype=np.float64))
    atoms.insert("y", np.zeros(2, dtype=np.float64))
    atoms.insert("z", np.zeros(2, dtype=np.float64))
    atoms.insert("mass", np.full(2, _PAIR_MASS, dtype=np.float64))
    atoms.insert("atomic_number", np.full(2, _PAIR_Z, dtype=np.uint32))
    atoms.insert("type_id", np.full(2, _PAIR_TYPE, dtype=np.uint32))
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(_PAIR_BOX)
    return frame


#: The nine styles of this spec, by top-level Python name. Used by the
#: accept-level Minimize case; the energy cases construct their own
#: instance with the parameters their closed form needs.
_CATALOGUE_NAMES: tuple[str, ...] = (
    "PairMorse",
    "PairBuck",
    "PairBorn",
    "PairYukawa",
    "PairWCA",
    "PairDpd",
    "BondFene",
    "DihedralCharmm",
    "ImproperHarmonic",
)


def _build_style(name: str) -> object:
    """Construct one catalogue style with throwaway-but-valid parameters.

    Deep canonical spellings only (the single source of truth); the
    top-level ``av.PairMorse`` re-exports are pinned in test_namespaces.

    @param name: Top-level Python name of the style.
    @return A freshly constructed component instance.
    """
    from atomiverse.potentials import bond, dihedral, improper, pair

    builders: dict[str, Callable[[], object]] = {
        "PairMorse": lambda: pair.Morse(D=0.5, alpha=1.5, r0=2.0, cutoff=6.0),
        "PairBuck": lambda: pair.Buck(A=1000.0, rho=0.3, C=50.0, cutoff=8.0),
        "PairBorn": lambda: pair.Born(
            type_i=[_PAIR_TYPE],
            type_j=[_PAIR_TYPE],
            A=[1000.0],
            rho=[3.0],
            sigma=[1.0],
            C=[50.0],
            D=[20.0],
            cutoff=8.0,
        ),
        "PairYukawa": lambda: pair.Yukawa(A=2.0, kappa=0.5, cutoff=10.0),
        "PairWCA": lambda: pair.WCA(epsilon=1.0, sigma=1.0),
        "PairDpd": lambda: pair.Dpd(
            a=25.0, gamma=0.0, temperature=1.0, cutoff=2.5, dt=0.01, seed=1
        ),
        "BondFene": lambda: bond.Fene(K=[30.0], R0=[1.5]),
        "DihedralCharmm": lambda: dihedral.Charmm(K=[0.25], n=[1], delta=[0.0]),
        "ImproperHarmonic": lambda: improper.Harmonic(K=[0.4], chi0=[0.0]),
    }
    return builders[name]()


class TestPairStyleCatalogue:
    """Closed-form energies for the nine newly bound styles.

    Every constant below is the C++ unit test's own parameter set, cited
    per case, so a Python number that disagrees with its C++ twin is a
    binding defect and nothing else.
    """

    @staticmethod
    def _energy(frame: "molpy.Frame", evaluator: object) -> float:
        """Total potential energy [eV] of one static single point.

        A zero-step run: setup evaluates the force phase on the frame's own
        geometry and nothing integrates, so ``frame.meta["energy"]`` is that
        geometry's energy. (One VelocityVerlet step would first move the
        atoms by ½·F/m·dt² — negligible in fs, but ~10⁻⁹ eV on the 509 eV
        Born dimer once dt is in lj time.)

        @param frame: molpy.Frame to evaluate (advanced in place).
        @param evaluator: The single force source to install.
        @return ``frame.meta["energy"]`` after the step [eV].
        """
        sim = MD()
        sim.set_integrator(VelocityVerlet(_STATIC_DT))
        sim.set_evaluator(evaluator)
        sim.run(frame, 0)
        return float(frame.meta["energy"])

    # ── pair styles ────────────────────────────────────────────────

    def test_buck_energy(self) -> None:
        """Buckingham U = A e^{-r/ρ} − C/r⁶, shifted to zero at the cutoff.

        Parameters and separation are PairBuck.AnalyticEnergyAndForce
        (tests/cpu/potentials/test_pair_buck.cpp): A = 1000 eV,
        ρ = 0.3 Å, C = 50 eV·Å⁶, r_c = 8 Å, r = 2.5 Å.
        Closed form → 0.035760208659701… eV.
        """
        from atomiverse.potentials.pair import Buck

        a, rho, c, cutoff, r = 1000.0, 0.3, 50.0, 8.0, 2.5

        def u(distance: float) -> float:
            return a * math.exp(-distance / rho) - c / distance**6

        expected = u(r) - u(cutoff)
        energy = self._energy(_pair_frame(r), Buck(A=a, rho=rho, C=c, cutoff=cutoff))
        assert energy == pytest.approx(expected, abs=_ENERGY_TOL)

    def test_yukawa_energy(self) -> None:
        """Screened Coulomb U = A e^{−κr}/r, shifted at the cutoff
        (cpu/potentials/pair_yukawa.cpp:20-21).

        A = 2 eV·Å, κ = 0.5 Å⁻¹, r_c = 10 Å, r = 3 Å →
        0.147405850699136… eV. The cutoff is exactly L/2 of the fixture
        cell, which is the largest value the minimum-image convention
        allows there.
        """
        from atomiverse.potentials.pair import Yukawa

        amplitude, kappa, cutoff, r = 2.0, 0.5, 10.0, 3.0

        def u(distance: float) -> float:
            return amplitude * math.exp(-kappa * distance) / distance

        expected = u(r) - u(cutoff)
        energy = self._energy(
            _pair_frame(r), Yukawa(A=amplitude, kappa=kappa, cutoff=cutoff)
        )
        assert energy == pytest.approx(expected, abs=_ENERGY_TOL)

    def test_wca_energy(self) -> None:
        """WCA is LJ 12-6 cut and shifted at r_c = 2^{1/6} σ, so the shift
        is exactly +ε (cpu/potentials/pair_wca.cpp:19-20).

        ε = 1 eV, σ = 1 Å, r = 0.95 Å → 4(0.95⁻¹² − 0.95⁻⁶) + 1 =
        2.960974656887… eV. The cutoff is internal: WCA takes no cutoff
        argument, which is the whole point of the style.
        """
        from atomiverse.potentials.pair import WCA

        epsilon, sigma, r = 1.0, 1.0, 0.95
        expected = 4.0 * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6) + epsilon
        energy = self._energy(_pair_frame(r), WCA(epsilon=epsilon, sigma=sigma))
        assert energy == pytest.approx(expected, abs=_ENERGY_TOL)

    def test_wca_zero_beyond_internal_cutoff(self) -> None:
        """Beyond r_c = 2^{1/6} σ ≈ 1.1225 Å the style contributes exactly
        nothing — the purely repulsive contract. r = 1.5 Å, ε = σ = 1."""
        from atomiverse.potentials.pair import WCA

        energy = self._energy(_pair_frame(1.5), WCA(epsilon=1.0, sigma=1.0))
        assert energy == 0.0, (
            "WCA must vanish identically outside 2^(1/6)·sigma, not merely "
            f"become small; got {energy!r} eV"
        )

    def test_morse_energy(self) -> None:
        """Morse U = D(1 − e^{−α(r−r₀)})², shifted to zero at the cutoff
        (cpu/potentials/pair_morse.cpp:17-19).

        D = 0.5 eV, α = 1.5 Å⁻¹, r₀ = 2 Å, r_c = 6 Å, r = 2.5 Å →
        −0.358325792596… eV (the shift is larger than the well term at
        this separation, so the shifted value is negative).

        Morse is the tree's "one new pair style = two files"
        demonstration and walks all pairs O(N²) by design
        (cpu/potentials/pair_morse.h:1-15) — a two-atom energy is
        exactly the scale that claim is honest at, and the binding's own
        docstring is expected to carry the same caveat.
        """
        from atomiverse.potentials.pair import Morse

        depth, alpha, r0, cutoff, r = 0.5, 1.5, 2.0, 6.0, 2.5

        def u(distance: float) -> float:
            return depth * (1.0 - math.exp(-alpha * (distance - r0))) ** 2

        expected = u(r) - u(cutoff)
        energy = self._energy(
            _pair_frame(r), Morse(D=depth, alpha=alpha, r0=r0, cutoff=cutoff)
        )
        assert energy == pytest.approx(expected, abs=_ENERGY_TOL)

    def test_born_single_pair_energy(self) -> None:
        """Born–Mayer–Huggins U = A e^{(σ−r)/ρ} − C/r⁶ + D/r⁸, shifted.

        The LAMMPS dimer coefficients of
        PairBorn.AnalyticEnergyAndForceLammpsDimer
        (tests/cpu/potentials/test_pair_born.cpp): A = 1000 eV,
        ρ = 3 Å, σ = 1 Å, C = 50 eV·Å⁶, D = 20 eV·Å⁸, r_c = 8 Å,
        r = 2.5 Å → 509.367188590998… eV.

        The one-row table keys {1, 1}: the fixture's ``type_id``, which is
        what the type column carries (``atomic_number`` is the species).
        """
        from atomiverse.potentials.pair import Born

        a, rho, sigma, c, d = 1000.0, 3.0, 1.0, 50.0, 20.0
        cutoff, r = 8.0, 2.5

        def u(distance: float) -> float:
            return (
                a * math.exp((sigma - distance) / rho)
                - c / distance**6
                + d / distance**8
            )

        expected = u(r) - u(cutoff)
        energy = self._energy(
            _pair_frame(r),
            Born(
                type_i=[_PAIR_TYPE],
                type_j=[_PAIR_TYPE],
                A=[a],
                rho=[rho],
                sigma=[sigma],
                C=[c],
                D=[d],
                cutoff=cutoff,
            ),
        )
        assert energy == pytest.approx(expected, abs=_ENERGY_TOL)

    def test_born_unlisted_pair_no_interaction(self) -> None:
        """A type pair absent from the table does not interact.

        "Every interacting type pair must be listed. Unlisted pairs do
        not interact (no silent mixing — Fumi–Tosi parameters are not
        Lorentz–Berthelot)" — cpu/potentials/pair_born.h:68-71.

        The table keys the type pair {11, 17} while the frame is a type-1
        argon dimer, so the correct answer is exactly zero: a
        binding that mixed, folded or clamped the type key would instead
        produce the huge repulsive number of the case above.
        """
        from atomiverse.potentials.pair import Born

        energy = self._energy(
            _pair_frame(2.5),
            Born(
                type_i=[11],
                type_j=[17],
                A=[1000.0],
                rho=[3.0],
                sigma=[1.0],
                C=[50.0],
                D=[20.0],
                cutoff=8.0,
            ),
        )
        assert energy == 0.0, (
            "an Ar-Ar pair absent from a Na/Cl Born table must contribute "
            f"exactly zero, not {energy!r} eV"
        )

    def test_dpd_conservative_energy(self) -> None:
        """Groot–Warren conservative term U = ½ a r_c (1 − r/r_c)².

        PairDpd.SoftConservativeEnergy
        (tests/cpu/potentials/test_pair_dpd.cpp): a = 25 eV/Å,
        γ = 0, T = 1 K, r_c = 2.5 Å, dt = 0.01 fs, r = 1.25 Å →
        w = ½ and U = 0.5·25·2.5·0.25 = 7.8125 eV exactly.

        γ = 0 removes the dissipative and random terms, which is what
        makes a DPD single point reproducible at all: the random force
        draws a fresh pairwise stream every step and only the
        conservative half is tallied into the virial (pair_dpd.h:22-26).
        r_c ≠ 1 deliberately — the missing r_c factor the C++ case exists
        to catch is invisible at r_c = 1.
        """
        from atomiverse.potentials.pair import Dpd

        amplitude, cutoff, r = 25.0, 2.5, 1.25
        weight = 1.0 - r / cutoff
        expected = 0.5 * amplitude * cutoff * weight**2
        energy = self._energy(
            _pair_frame(r),
            Dpd(
                a=amplitude,
                gamma=0.0,
                temperature=1.0,
                cutoff=cutoff,
                dt=0.01,
                seed=1,
            ),
        )
        assert energy == pytest.approx(expected, abs=_ENERGY_TOL)
        assert expected == 7.8125

    # ── bonded styles (the four-atom bonded_frame) ─────────────────

    def test_bond_fene_energy(self, bonded_frame: "molpy.Frame") -> None:
        """FENE U = −½ K R₀² ln(1 − (r/R₀)²) on the fixture's 1 Å bond.

        BondFene.AnalyticEnergy (tests/cpu/potentials/test_bond_fene.cpp):
        K = 30 eV/Å², R₀ = 1.5 Å, r = 1 Å → 19.837799940446… eV.

        Asserted on the TOTAL ``energy``: with a bond as the only force
        source the total is the bond term, and ``energy_bond`` (the
        serializable ``kEnergyBond``, core/frame_schema.h:228) carries the
        same number — pinned here too, since a style that forgot its own
        per-term channel would still pass the total.
        """
        from atomiverse.potentials.bond import Fene

        k, r0, r = 30.0, 1.5, 1.0
        expected = -0.5 * k * r0**2 * math.log(1.0 - (r / r0) ** 2)
        energy = self._energy(bonded_frame, Fene(K=[k], R0=[r0]))
        assert energy == pytest.approx(expected, abs=_ENERGY_TOL)
        assert float(bonded_frame.meta["energy_bond"]) == pytest.approx(
            expected, abs=_ENERGY_TOL
        )

    def test_fene_overstretch_raises(self, bonded_frame: "molpy.Frame") -> None:
        """r ≥ R₀ is past the finite extension and must fail loud.

        BondFene.ThrowsAtOrBeyondR0 (test_bond_fene.cpp): the C++
        ``launch`` throws ``std::runtime_error("BondFene: bond length ≥
        R0")`` (src/cpu/potentials/bond_fene.cpp:143), which nanobind
        surfaces as ``RuntimeError``. R₀ = 0.9 Å against the fixture's
        1 Å bond. The message is pinned on ``R0`` so this case cannot be
        satisfied by the style's *other* throw ("bond type out of
        range").
        """
        from atomiverse.potentials.bond import Fene

        with pytest.raises(RuntimeError, match="R0"):
            self._energy(bonded_frame, Fene(K=[30.0], R0=[0.9]))

    def test_dihedral_charmm_energy(self, bonded_frame: "molpy.Frame") -> None:
        """CHARMM torsion V = K(1 + cos(nφ − δ)) at φ = π/2.

        DihedralCharmm.RightAngleEnergy
        (tests/cpu/potentials/test_dihedral_charmm.cpp): K = 0.25 eV,
        n = 1, δ = 0 → V = K(1 + cos(π/2)) = K = 0.25 eV exactly.
        """
        from atomiverse.potentials.dihedral import Charmm

        k = 0.25
        expected = k * (1.0 + math.cos(1 * (math.pi / 2.0) - 0.0))
        energy = self._energy(bonded_frame, Charmm(K=[k], n=[1], delta=[0.0]))
        assert energy == pytest.approx(expected, abs=_ENERGY_TOL)
        assert expected == pytest.approx(k, abs=_ENERGY_TOL)

    def test_dihedral_charmm_multiplicity_two_cancels(
        self, bonded_frame: "molpy.Frame"
    ) -> None:
        """The same geometry with n = 2 sits at the cosine's zero.

        V = K(1 + cos(2·π/2)) = K(1 + cos π) = 0
        (test_dihedral_charmm.cpp, the n = 2 leg), which is what proves
        the multiplicity reaches the C++ ctor rather than being dropped
        to a default of 1.
        """
        from atomiverse.potentials.dihedral import Charmm

        energy = self._energy(bonded_frame, Charmm(K=[0.25], n=[2], delta=[0.0]))
        assert energy == pytest.approx(0.0, abs=_ENERGY_TOL)

    def test_improper_harmonic_at_equilibrium(
        self, bonded_frame: "molpy.Frame"
    ) -> None:
        """V = K(χ − χ₀)² vanishes when χ₀ is the fixture's own χ = π/2.

        ImproperHarmonic.RightAngleEnergy
        (tests/cpu/potentials/test_improper_harmonic.cpp): K = 0.4
        eV/rad², χ₀ = π/2 → 0.
        """
        from atomiverse.potentials.improper import Harmonic

        energy = self._energy(bonded_frame, Harmonic(K=[0.4], chi0=[math.pi / 2.0]))
        assert energy == pytest.approx(0.0, abs=_ENERGY_TOL)

    def test_improper_harmonic_offset_energy(self, bonded_frame: "molpy.Frame") -> None:
        """χ₀ = 0 against χ = π/2 gives K(π/2)².

        test_improper_harmonic.cpp (the chi0 = 0 leg) with K = 0.4 eV/rad² →
        0.986960440108… eV, and the same number lands in the
        ``energy_improper`` channel (core/frame_schema.h:231).
        """
        from atomiverse.potentials.improper import Harmonic

        k = 0.4
        expected = k * (math.pi / 2.0) ** 2
        energy = self._energy(bonded_frame, Harmonic(K=[k], chi0=[0.0]))
        assert energy == pytest.approx(expected, abs=_ENERGY_TOL)
        assert float(bonded_frame.meta["energy_improper"]) == pytest.approx(
            expected, abs=_ENERGY_TOL
        )

    # ── the shared evaluator slot ──────────────────────────────────

    @needs("ATV_BUILD_MINIMIZER")
    @pytest.mark.parametrize("name", _CATALOGUE_NAMES)
    def test_style_accepted_by_minimize(self, name: str) -> None:
        """Every new style is legal in ``Minimize.set_evaluator`` too.

        MD and Minimize share ONE dispatch table
        (``atomiverse._dispatch.EVALUATOR_DISPATCH``), and a force source
        is a force source: registering nine styles for dynamics and eight
        for optimization is exactly the drift that table exists to
        prevent. Accept-level on purpose — no ``build()``, so a missing
        optimizer cannot mask a missing dispatch entry.
        """
        from atomiverse.minimizer import Minimize

        Minimize().set_evaluator(_build_style(name))


# ── py-recorder-xyz: trajectory output ──────────────────────────────
#
# The XYZ recorder is the first Python-visible trajectory writer. The name
# is STATIC, not capability-gated: the wheel forces ATV_BUILD_IO=ON through
# the CMake module DAG, so a wheel without it is not a supported build.
# ``XYZ`` is still imported inside each test body (the module-level import
# list is the pre-existing surface): until the binding lands the import IS
# the failure and the rest of this file keeps collecting.

_XYZ_STEPS: int = 10
_XYZ_FREQ: int = 5  # [steps]

#: Frames a ``_XYZ_STEPS``-step run at ``_XYZ_FREQ`` leaves in the file.
#: LAMMPS ``dump`` convention: the initial state and the ends of steps 5
#: and 10 (a frame's step counts completed steps) — 3 frames, pinned by the
#: C++ unit test (tests/cpu/record/test_xyz_recorder.cpp), which owns the
#: authoritative cadence.
_EXPECTED_FRAMES: int = 3


def _lj_md_with_record(recorder: object) -> MD:
    """The conftest ``full_lj_md`` Ar recipe plus *recorder*.

    Spelled out here rather than taken from the fixture because the
    truncate case needs two independent drivers writing the same path
    inside one test.

    @param recorder: Recorder component handed to ``MD.set_record``.
    @return An unbuilt MD ready to ``run`` on the Ar fixture frame.
    """
    cutoff = 8.5  # [Å]
    sim = MD()
    sim.set_integrator(VelocityVerlet(0.001))
    sim.set_observer(InitVelocity(10.0, 42))
    sim.set_neighbor(NeighborList(cutoff))
    sim.set_evaluator(LJCut(0.0104, 3.4, cutoff))
    sim.set_record(recorder)
    return sim


def _xyz_frame_atom_counts(path: Path) -> list[int]:
    """Per-frame atom counts parsed out of an XYZ trajectory file.

    Standard XYZ: every frame block is an atom-count line, a comment line,
    then exactly that many ``element x y z`` lines. A short or malformed
    block raises instead of being silently reported as a frame, so a
    truncated write can never pass as a correct frame count.

    @param path: Trajectory file written by the recorder.
    @return One atom count per frame block, in file order.
    """
    lines: list[str] = path.read_text(encoding="utf-8").splitlines()
    counts: list[int] = []
    index = 0
    while index < len(lines):
        if not lines[index].strip():
            index += 1
            continue
        count = int(lines[index].strip())
        body = lines[index + 2 : index + 2 + count]
        if len(body) != count:
            raise AssertionError(
                f"{path.name}: frame {len(counts)} declares {count} atoms but "
                f"the file holds only {len(body)} coordinate lines"
            )
        for offset, line in enumerate(body):
            fields = line.split()
            if len(fields) < 4:
                raise AssertionError(
                    f"{path.name}: frame {len(counts)} atom line {offset} is "
                    f"not 'element x y z': {line!r}"
                )
            for value in fields[1:4]:
                float(value)
        counts.append(count)
        index += 2 + count
    return counts


class TestXyzRecorder:
    """XYZ trajectory output from Python (spec py-recorder-xyz)."""

    def test_xyz_writes_trajectory(
        self, argon_frame: "molpy.Frame", n_atoms: int, tmp_path: Path
    ) -> None:
        """An MD run with ``XYZ(path, freq)`` leaves a parseable trajectory
        whose every frame carries the whole system."""
        from atomiverse.recorder import XYZ

        path = tmp_path / "traj.xyz"
        sim = _lj_md_with_record(XYZ(str(path), _XYZ_FREQ))
        sim.run(argon_frame, _XYZ_STEPS)

        assert path.exists(), f"no trajectory written to {path}"
        counts = _xyz_frame_atom_counts(path)
        assert counts, f"{path.name} holds no frame blocks"
        assert set(counts) == {n_atoms}, (
            f"every frame must hold all {n_atoms} atoms; got counts {counts!r}"
        )
        assert len(counts) == _EXPECTED_FRAMES, (
            f"{_XYZ_STEPS} steps at freq {_XYZ_FREQ} must write "
            f"{_EXPECTED_FRAMES} frames; got {len(counts)}"
        )

    def test_xyz_second_run_truncates(
        self, argon_frame: "molpy.Frame", tmp_path: Path
    ) -> None:
        """A fresh recorder on an existing path starts the file over.

        Cadence appends *within* one run; a new run truncates. Without that
        the second run would double the frame count.
        """
        from atomiverse.recorder import XYZ

        path = tmp_path / "traj.xyz"
        first = _lj_md_with_record(XYZ(str(path), _XYZ_FREQ))
        first.run(argon_frame, _XYZ_STEPS)
        frames_first = len(_xyz_frame_atom_counts(path))

        second = _lj_md_with_record(XYZ(str(path), _XYZ_FREQ))
        second.run(argon_frame, _XYZ_STEPS)
        frames_second = len(_xyz_frame_atom_counts(path))

        assert frames_first == _EXPECTED_FRAMES
        assert frames_second == frames_first, (
            f"a second run must truncate, not append: {frames_first} frames "
            f"after run 1 but {frames_second} after run 2"
        )

    def test_xyz_refuses_a_frame_without_species(self, tmp_path: Path) -> None:
        """XYZ names elements from ``atomic_number``. A coarse-grained frame
        carries force-field ``type_id`` only; the recorder refuses it with the
        how-to instead of writing a bead type as an element."""
        from atomiverse.recorder import XYZ

        atoms = molpy.Block()
        atoms.insert("x", np.array([0.0, 3.8], dtype=np.float64))
        atoms.insert("y", np.zeros(2, dtype=np.float64))
        atoms.insert("z", np.zeros(2, dtype=np.float64))
        atoms.insert("mass", np.full(2, 1.0, dtype=np.float64))
        atoms.insert("type_id", np.array([1, 2], dtype=np.uint32))
        frame = molpy.Frame()
        frame.meta["units_style"] = "lj"
        frame["atoms"] = atoms
        frame.box = molpy.Box.cube(20.0)
        sim = _lj_md_with_record(XYZ(str(tmp_path / "cg.xyz"), _XYZ_FREQ))
        with pytest.raises(RuntimeError, match="atomic_number"):
            sim.run(frame, _XYZ_STEPS)

    def test_set_record_rejects_unknown_type(self) -> None:
        """``set_record`` names its supported recorders on refusal."""
        sim = MD()
        with pytest.raises(TypeError, match="XYZ"):
            sim.set_record(object())


# ── py-am1-forces: semiempirical Born-Oppenheimer MD ────────────────
#
# The C++ twin is regressions/semiempirical/am1_water_bomd
# (reg_am1_water_bomd.cpp): MD + VelocityVerlet{0.25 fs} + InitVelocity{10 K,
# seed 7} + an AM1 method carrying max_iter = 300,
# density_tol = 1e-7, energy_tol = 1e-9 — tighter than the AM1 defaults
# because BOMD needs the force to be consistent from step to step. Those
# five numbers are reused verbatim here; only the molecule differs.
#
# H2 instead of the C++ case's water: two atoms and two electrons is the
# cheapest closed-shell AM1 system, and 5 steps is a smoke, not a
# conservation test. The bond is the experimental 0.741 Å, which is NOT
# AM1's own H2 minimum, so there is a real force to integrate from step 0.

_H2_BOND_ANGSTROM: float = 0.741
_H2_BOX_ANGSTROM: float = 20.0  # isolation only; AM1 here is non-periodic
_AM1_BOMD_DT: float = 0.25  # [fs]
_AM1_BOMD_T0: float = 10.0  # [K]
_AM1_BOMD_SEED: int = 7
_AM1_BOMD_STEPS: int = 5


def _h2_frame() -> "molpy.Frame":
    """H2 along z at the experimental bond length.

    Columns match the Ar fixture's set (x/y/z/mass/atomic_number): the
    driver materializes velocities itself and ``InitVelocity`` seeds them,
    so no vx/vy/vz column is required on the way in.

    @return A two-atom molpy.Frame in a 20 Å cubic cell.
    """
    half = 0.5 * _H2_BOND_ANGSTROM
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    atoms.insert("x", np.zeros(2, dtype=np.float64))
    atoms.insert("y", np.zeros(2, dtype=np.float64))
    atoms.insert("z", np.array([-half, half], dtype=np.float64))
    atoms.insert("mass", np.full(2, 1.008, dtype=np.float64))
    atoms.insert("atomic_number", np.full(2, 1, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(_H2_BOX_ANGSTROM)
    return frame


@needs("ATV_BUILD_SEMIEMPIRICAL")
class TestAm1Bomd:
    """AM1 forces driving the MD loop (spec py-am1-forces).

    ``AM1`` is imported inside the test bodies for the same
    build-capability reason as ``TestCoulombPme`` / ``TestXyzRecorder`` —
    the name is absent on an extension built with
    ``ATV_BUILD_SEMIEMPIRICAL=OFF``.

    No neighbor list is installed — AM1 is not a ``NeighborConsumer`` and the
    C++ BOMD regression does not install one either.
    """

    @pytest.fixture(scope="class")
    @staticmethod
    def bomd_h2() -> tuple["molpy.Frame", "np.ndarray"]:
        """One 5-step AM1 NVE run on H2; returns the frame and its starting
        z column (the frame itself is advanced in place)."""
        from atomiverse.semiempirical import AM1

        frame = _h2_frame()
        z_before = np.asarray(frame["atoms"]["z"], dtype=np.float64).copy()
        sim = MD(units="metal")
        sim.set_integrator(VelocityVerlet(_AM1_BOMD_DT))
        sim.set_observer(InitVelocity(_AM1_BOMD_T0, _AM1_BOMD_SEED))
        sim.set_evaluator(
            AM1(
                charge=0,
                multiplicity=1,
                max_iter=300,
                density_tol=1.0e-7,
                energy_tol=1.0e-9,
            )
        )
        sim.run(frame, _AM1_BOMD_STEPS)
        return frame, z_before

    def test_set_evaluator_accepts_am1(self) -> None:
        """The dispatch keyed on the live component type must accept the
        semiempirical evaluator — this is the whole point of the spec, and
        it is checked without running so the failure is unambiguous."""
        from atomiverse.semiempirical import AM1

        sim = MD(units="metal")
        sim.set_integrator(VelocityVerlet(_AM1_BOMD_DT))
        sim.set_evaluator(AM1())

    def test_potential_energy_finite_and_bound(
        self, bomd_h2: tuple["molpy.Frame", "np.ndarray"]
    ) -> None:
        """PE is finite and negative after the run — the same gate as
        reg_am1_water_bomd.cpp:80-87 (a bound molecule, not a blow-up)."""
        frame, _ = bomd_h2
        energy = frame.meta["energy"]
        assert isinstance(energy, float)
        assert np.isfinite(energy)
        assert energy < 0.0

    def test_kinetic_energy_finite_and_positive(
        self, bomd_h2: tuple["molpy.Frame", "np.ndarray"]
    ) -> None:
        """KE is finite and non-negative (reg_am1_water_bomd.cpp:88-91):
        InitVelocity seeded it, so it is strictly positive here."""
        frame, _ = bomd_h2
        kinetic = frame.meta["kinetic"]
        assert isinstance(kinetic, float)
        assert np.isfinite(kinetic)
        assert kinetic > 0.0

    def test_positions_advanced(
        self, bomd_h2: tuple["molpy.Frame", "np.ndarray"]
    ) -> None:
        """The atoms actually moved and the new positions came back into the
        SAME molpy.Frame — AM1 forces reached the integrator."""
        frame, z_before = bomd_h2
        z_after = np.asarray(frame["atoms"]["z"], dtype=np.float64)
        assert not np.allclose(z_before, z_after)

    def test_velocities_finite(
        self, bomd_h2: tuple["molpy.Frame", "np.ndarray"]
    ) -> None:
        """No NaN/inf leaked into the velocity columns."""
        frame, _ = bomd_h2
        atoms = frame["atoms"]
        for component in ("vx", "vy", "vz"):
            values = np.asarray(atoms[component], dtype=np.float64)
            assert np.all(np.isfinite(values)), f"{component} is not finite"

    def test_forces_finite(self, bomd_h2: tuple["molpy.Frame", "np.ndarray"]) -> None:
        """The AM1 forces written back on the last step are finite and, at
        the non-equilibrium bond length, not identically zero."""
        frame, _ = bomd_h2
        fz = np.asarray(frame["atoms"]["fz"], dtype=np.float64)
        assert np.all(np.isfinite(fz))
        assert np.any(fz != 0.0)

    def test_set_evaluator_still_rejects_unknown_type(self) -> None:
        """Growing the dispatch table must not turn it into an accept-all:
        an unsupported object still raises, and the message names the
        supported types (which now include AM1)."""
        sim = MD(units="metal")
        with pytest.raises(TypeError, match="AM1"):
            sim.set_evaluator(object())


class TestMolpyFrameBoundary:
    def test_box_is_the_only_cell_property(self, argon_frame):
        assert argon_frame.box is not None
        assert not hasattr(argon_frame, "simbox")

    def test_untyped_metadata_is_rejected(self, argon_frame):
        """Non-primitive meta values fail loud at the molpy boundary."""
        with pytest.raises(TypeError, match="metadata value"):
            argon_frame.meta["bad"] = object()

    @pytest.mark.parametrize("legacy_block_name", ("scalars", "stress"))
    def test_synthetic_result_block_is_rejected(
        self, argon_frame, full_lj_md, legacy_block_name
    ):
        legacy = molpy.Block()
        legacy.insert("energy", np.array([0.0], dtype=np.float64))
        argon_frame[legacy_block_name] = legacy
        with pytest.raises(RuntimeError, match=legacy_block_name):
            full_lj_md.run(argon_frame, 1)


class TestImageFlagsCrossTheBoundary:
    """``ix/iy/iz`` cross the molpy boundary exactly as int32.

    Atomiverse keeps one int32 counter per component (``ImageInt``), the
    molpy dtype of ``ix/iy/iz``: values past the old int8 range (±127
    crossings) come back unchanged, and a 64-bit column is refused rather
    than silently truncated.
    """

    @staticmethod
    def _with_images(frame: "molpy.Frame", dtype: type) -> "molpy.Frame":
        atoms = frame["atoms"]
        n = len(atoms["x"])
        atoms.insert("ix", np.full(n, 300, dtype=dtype))
        atoms.insert("iy", np.arange(n, dtype=dtype) - 200_000)
        atoms.insert("iz", np.full(n, -128, dtype=dtype))
        frame["atoms"] = atoms
        return frame

    def test_wide_images_round_trip_through_a_run(
        self, argon_frame: "molpy.Frame", full_lj_md: MD
    ) -> None:
        frame = self._with_images(argon_frame, np.int32)
        full_lj_md.run(frame, 0)  # forces only: no atom moves or wraps
        n = len(frame["atoms"]["x"])
        np.testing.assert_array_equal(frame["atoms"]["ix"], np.full(n, 300))
        np.testing.assert_array_equal(
            frame["atoms"]["iy"], np.arange(n) - 200_000
        )
        np.testing.assert_array_equal(frame["atoms"]["iz"], np.full(n, -128))
        assert frame["atoms"]["ix"].dtype == np.int32

    def test_int64_images_are_refused_not_truncated(
        self, argon_frame: "molpy.Frame", full_lj_md: MD
    ) -> None:
        frame = self._with_images(argon_frame, np.int64)
        with pytest.raises(RuntimeError, match="ix"):
            full_lj_md.run(frame, 0)


_HAS_CUDA_MD: bool = extension_available() and hasattr(_cpp, "_CudaMD")


@pytest.mark.skipif(not _HAS_CUDA_MD, reason="needs ATV_BUILD_CUDA")
class TestCudaThermo:
    """``MD(device="cuda").set_thermo`` has the CPU handle's surface."""

    @staticmethod
    def _cuda_lj() -> MD:
        sim = MD(device="cuda")
        sim.set_integrator(VelocityVerlet(1.0))
        sim.set_neighbor(NeighborList(8.5, 0.5))
        sim.set_evaluator(LJCut(0.0104, 3.4, 8.5))
        return sim

    def test_set_thermo_runs_and_prints(
        self, capfd: pytest.CaptureFixture[str]
    ) -> None:
        frame = _cuda_argon_frame()
        sim = self._cuda_lj()
        assert sim.set_thermo(2) is sim
        sim.run(frame, 4)
        out = capfd.readouterr()
        text = out.out + out.err
        assert "Step" in text or "step" in text, text

    def test_set_thermo_pressure(self, capfd: pytest.CaptureFixture[str]) -> None:
        sim = self._cuda_lj()
        assert sim.set_thermo(1, keywords=["pe", "press"]) is sim
        sim.run(_cuda_argon_frame(), 1)
        out = capfd.readouterr()
        assert "Press" in out.out + out.err

    def test_late_set_thermo_raises(self) -> None:
        sim = self._cuda_lj()
        sim.run(_cuda_argon_frame(), 1)
        with pytest.raises(RuntimeError, match=_LATE_SETTER_MATCH) as excinfo:
            sim.set_thermo(100)
        assert "set_thermo" in str(excinfo.value)


def _cuda_argon_frame() -> "molpy.Frame":
    """Simple-cubic Ar, 64 atoms in a 20 Å cell (> 2 × (cutoff + skin))."""
    side, a = 4, 20.0 / 4
    grid = np.arange(side) * a + 0.5 * a
    x, y, z = (c.ravel() for c in np.meshgrid(grid, grid, grid, indexing="ij"))
    n = x.size
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    atoms.insert("x", x.astype(np.float64))
    atoms.insert("y", y.astype(np.float64))
    atoms.insert("z", z.astype(np.float64))
    atoms.insert("mass", np.full(n, 39.948, dtype=np.float64))
    atoms.insert("atomic_number", np.full(n, 18, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    return frame
