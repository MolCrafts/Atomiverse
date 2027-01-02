"""OOP Molecular Dynamics driver — operates directly on a ``molpy.Frame``.

Mirrors the C++ categorical API on ``cpu::md::MD`` (headers under
``cpu/dynamics/``)::

    sim = MD()
    sim.set_evaluator(PairLJCut(...))
    sim.set_neighbor(NeighborList(...))
    sim.set_integrator(VelocityVerlet(dt))
    sim.set_thermo(200)
    sim.build()
    sim.run(frame, 1000)

The driver borrows the ``molpy.Frame`` for the duration of :meth:`MD.run`:
the C++ side materializes a transient execution frame, advances it, and
writes positions / velocities / forces / energy back into the *same*
``molpy.Frame``. Global results are exact-dtype typed metadata entries in
``frame.meta``, read back as plain Python values.
"""

from __future__ import annotations

import json
from typing import Any

from atomiverse._binding import _cpp, backend_type, has_domain, require_domain

require_domain(__name__, "md")
from atomiverse._dispatch import EVALUATOR_DISPATCH as _EVALUATOR_DISPATCH  # noqa: F401  (tests compare the facades)
from atomiverse._dispatch import bind_evaluator as _bind_evaluator
from atomiverse._units import resolve as _resolve_units
from atomiverse._units import set_units as set_units
from atomiverse._units import units_style as units_style
from atomiverse.md import barostat as barostat
from atomiverse.md import integrator as integrator
from atomiverse.md import thermostat as thermostat

# ---------------------------------------------------------------------------
# Phase name → C++ enum (escape hatch for on(phase).add)
# ---------------------------------------------------------------------------
_PHASE_MAP: dict[str, object] = {
    "initial_integrate": _cpp.Phase.initial_integrate,
    "pre_force": _cpp.Phase.pre_force,
    "force": _cpp.Phase.force,
    "post_force": _cpp.Phase.post_force,
    "final_integrate": _cpp.Phase.final_integrate,
    "end_of_step": _cpp.Phase.end_of_step,
}

# Evaluator types → typed C++ setter (plural set_evaluator). Imported, not
# built here: `atomiverse._dispatch` owns THE table and `atomiverse.minimizer`
# imports the same object, so a force source bound for one driver is bound for
# both. A second copy would be free to drift, accepting a component here and
# refusing it there.

# Recorder types accepted by MD.set_record. All three are unconditional:
# the wheel forces ATV_BUILD_IO=ON through the CMake module DAG, so the
# trajectory writers are never capability-probed (unlike KSpacePME above).
_RECORDER_TYPES: tuple[type, ...] = (_cpp.Thermo, _cpp.XYZ, _cpp.MrecRecorder)
# The CUDA driver records `*.mrec` only (its Thermo is `set_thermo`).
_CUDA_RECORDER_TYPES: tuple[type, ...] = (_cpp.MrecRecorder,)


def _device_types(cpu_name: str, cuda_name: str) -> dict[type, str]:
    """Bound class -> device of a component that exists once per device.

    The CUDA class is absent from a CPU-only extension; ``backend_type``
    reports that when the component is constructed for ``device="cuda"``.
    """
    types = {getattr(_cpp, cpu_name): "cpu"}
    cuda = getattr(_cpp, cuda_name, None)
    if cuda is not None:
        types[cuda] = "cuda"
    return types


_TRAJECTORY_TYPES = (_cpp.RDF, _cpp.MSD, _cpp.VACF) if has_domain("analysis") else ()

#: Components that couple the atoms to a solid; absent from a build without FEM.
_SOLID_TYPES = tuple(
    getattr(_cpp, name) for name in ("ContinuumContact", "ContinuumTie", "ElasticSolid") if hasattr(_cpp, name)
)

#: The live (borrowed) components of thermostatted NEMD, by device.
_GEAR_PC_TYPES = _device_types("GearPC", "_CudaGearPC")
_CONFIGURATIONAL_TEMPERATURE_TYPES = _device_types("ConfigurationalTemperature", "_CudaConfigurationalTemperature")

_SITE_AND_WALL_TYPES = {
    **_device_types("VirtualSites", "_CudaVirtualSites"),
    **_device_types("FixWallLJ93", "_CudaFixWallLJ93"),
    **_device_types("FixWallLJ126", "_CudaFixWallLJ126"),
}

_POLARIZATION_TYPES = _device_types("ClassicalPolarization", "_CudaClassicalPolarization")
_ELECTRODE_TYPES = _device_types("ElectrodeChargeObserver", "_CudaElectrodeChargeObserver")

# Escape-hatch phase builder dispatch
_PHASE_DISPATCH: dict[type, str] = {
    _cpp.PairLJCut: "add_pair_lj_cut",
    _cpp.NeighborList: "add_neighbor_list",
    _cpp.BondHarmonic: "add_bond_harmonic",
    _cpp.AngleHarmonic: "add_angle_harmonic",
    _cpp.DihedralMultiHarmonic: "add_dihedral_multi_harmonic",
    _cpp.Thermo: "add_thermo",
    _cpp.FixEfield: "add_efield",
}


class PhaseBuilder:
    """Fluent builder returned by :meth:`MD.on` (escape hatch).

    Prefer the categorical setters (``set_evaluator``, ``set_neighbor``, …).
    Use ``on(phase).add`` only when you need an explicit phase or order.
    """

    def __init__(self, cpp_builder: object) -> None:
        self._cpp = cpp_builder

    def add(self, component: object, order: int | None = None) -> PhaseBuilder:
        """Add *component* at this phase with *order* (100 for FixEfield, otherwise 0)."""
        method_name = _PHASE_DISPATCH.get(type(component))
        if method_name is None:
            supported = ", ".join(t.__name__ for t in _PHASE_DISPATCH)
            raise TypeError(f"Cannot add {type(component).__name__} to a phase. Supported: {supported}")
        add = getattr(self._cpp, method_name, None)
        if add is None:
            raise TypeError("CUDA MD.on supports only FixEfield at post_force")
        if order is None:
            add(component)
        else:
            add(component, order)
        return self


class MD:
    """Molecular dynamics driver with native backend selection.

    Parameters
    ----------
    dt : float, optional
        Timestep in the run's time unit. If provided, calls ``set_integrator(VelocityVerlet(dt))``.
    device : str, optional
        Execution backend: ``"cpu"`` or ``"cuda"``. CUDA binds the same
        pair, FENE and harmonic bond, harmonic, CHARMM, cosine and Fourier angle,
        multi-harmonic, CHARMM and Fourier dihedral, CVFF and harmonic
        improper, Coulomb/PME/PPPM, uniform
        electric field (``FixEfield``), neighbor list, Langevin,
        NoseHoover, BerendsenBarostat and NoseHooverNH (orthorhombic cells)
        parameter objects as the CPU driver, plus AM1/RM1/MNDO/PM3. One
        angle style per CUDA run (singular slot). Continuation stays on one
        molpy.Frame; another frame starts an independent simulation (both
        devices).
    units : str, optional
        Unit style of the run (``"lj"``, ``"real"``,
        ``"metal"``, ``"si"``, ``"cgs"``, ``"electron"``, ``"micro"``,
        ``"nano"``). Every parameter, ``dt``, temperature, pressure and the
        numeric parameters use that style. Annotated Frame data is adapted
        at import and results are written back in its source units. Default: :func:`atomiverse.units.units_style`
        (``"lj"`` unless :func:`atomiverse.units.set_units` chose another).
    capture_buffer_bytes : int, optional
        Byte budget [bytes, >= 1] of the driver's ONE shared asynchronous
        capture buffer. Every asynchronous recorder (on CUDA:
        ``MrecRecorder``, thermo, the pressure series) reads its steps from
        it: a step any of them needs is captured once, as an independent
        copy, and freed when the last of them has consumed it. The budget
        bounds every frame in flight across all of them, is allocated once
        when the first run starts, and when it is full the run waits for
        the consumers — nothing is ever dropped. Default: the build's
        ``ATV_CAPTURE_BUFFER_BYTES`` (256 MiB). A budget smaller than one
        captured frame raises ``ValueError`` naming both sizes when the run
        starts. Accounting: :meth:`capture_stats`.

    Example (mirrors ``examples/cpp/08_md_lj.cpp``)::

        import atomiverse as atv

        sim = atv.md.MD(units="real")  # kcal/mol, Å, fs, K, atm
        sim.set_evaluator(atv.potentials.pair.LJCut(0.2381, 3.4, 8.5))  # argon
        sim.set_neighbor(atv.neighbor.NeighborList(8.5, 0.5))
        sim.set_integrator(atv.md.integrator.VelocityVerlet(1.0))
        sim.set_thermo(200)
        sim.build()
        sim.run(frame, 1000)

    Driver registration is one-shot. After the first completed :meth:`run`,
    driver setters and :meth:`on` raise ``RuntimeError``. Borrowed components
    may support parameter edits between runs.
    """

    def __init__(
        self,
        dt: float | None = None,
        device: str = "cpu",
        capture_buffer_bytes: int | None = None,
        units: str | None = None,
    ) -> None:
        self._device = device
        self._deforming = False
        self._cpp = backend_type(device, "MD", "_CudaMD")()
        self._cpp.set_units(_resolve_units(units))
        self._built = False
        if capture_buffer_bytes is not None:
            if int(capture_buffer_bytes) < 1:
                raise ValueError(f"capture_buffer_bytes must be >= 1 byte, got {capture_buffer_bytes}")
            self._cpp.set_capture_buffer_bytes(int(capture_buffer_bytes))
        if dt is not None:
            self.set_integrator(_cpp.VelocityVerlet(dt))

    # ------------------------------------------------------------------
    # Categorical setters (match cpu::md::MD / Driver)
    # ------------------------------------------------------------------

    @property
    def device(self) -> str:
        """Backend of this driver, ``"cpu"`` or ``"cuda"``."""
        return self._device

    def set_units(self, style: str) -> MD:
        """Set the unit style of this run (before the first :meth:`run`)."""
        self._cpp.set_units(style)
        # The style's defaults (neighbor skin, …) are applied at build.
        self._built = False
        return self

    @property
    def units_style(self) -> str:
        """Unit style of this run."""
        return self._cpp.units_style

    def set_integrator(self, component: object) -> MD:
        """Install the time integrator (``cpu::md::MD::set_integrator``).

        Exactly one integrator advances positions and velocities.
        For initial relaxation, ``NVELimit(dt, xmax)`` caps speed at
        ``xmax / dt`` after both half-kicks. Clipping changes kinetic
        energy. The MPI launcher cannot carry this integrator.
        ``VelocityVerlet`` covers NVE (fixed particle number, volume and
        energy) and, with a thermostat added, NVT (fixed temperature
        instead of energy). For NPT (fixed pressure instead of volume),
        ``NoseHooverNH`` and ``ParrinelloRahmanNPT``
        (the same scheme with a full, shearable cell matrix) *replace* the
        plain integrator — they integrate, thermostat and barostat in one
        step. With ``NoseHooverNH(tau_T=0)`` the particle thermostat is off.
        An optional Berendsen bath then acts after the isotropic pressure step.
        ``RigidNVT`` integrates all sites as rigid bodies in a fixed cell.
        It has its own thermostat and uses the Frame's ``atoms.body_id``.
        ``NvtSllod`` likewise replaces the plain integrator and already
        thermostats peculiar velocities. Do not add a thermostat beside it.
        It runs on CPU and CUDA. The MPI launcher cannot carry it.
        ``Brownian(dt, D, temperature=300, seed=1)`` moves positions with
        Gaussian noise of variance ``2 D dt`` per coordinate and drift
        ``D F dt / (k_B T)``. Velocities stay unchanged. Supply positive
        masses, distinct tags and no thermostat. Under the MPI launcher,
        submit all steps in one call to preserve the noise sequence.

        ``GearPC`` (fifth-order Gear predictor-corrector) replaces it too,
        with its thermostat — none, ``GaussThermostat`` or
        ``ConfigurationalThermostat`` — inside the step, so no thermostat is
        added beside it either. The driver borrows the ``GearPC`` object, so
        its diagnostics (``constraint_drift``, ``xi``,
        ``configurational_temperature``) stay readable on it. It is built
        for one device (``GearPC(dt, thermostat, device=...)``), which must
        be this driver's. The MPI launcher cannot carry it.

        On ``device="cuda"`` the integrators are ``VelocityVerlet``,
        ``NvtSllod``, ``NoseHooverNH`` (the same constructor arguments
        as on CPU; the cell must be orthorhombic, a triclinic cell is
        refused when the run is built) and ``GearPC(..., device="cuda")``.
        ``ParrinelloRahmanNPT`` is CPU only.
        Both devices refuse a thermostat beside an integrator that
        thermostats, and a barostat beside one that barostats, in either
        call order. ``NoseHooverNH`` runs NPT, NPH (``tau_T = 0``) or NVT
        (``tau_P = 0``).
        """
        gear_pc = type(component) in _GEAR_PC_TYPES
        if not gear_pc and type(component) not in (
            _cpp.VelocityVerlet,
            _cpp.Brownian,
            _cpp.NVELimit,
            _cpp.NoseHooverNH,
            _cpp.ParrinelloRahmanNPT,
            _cpp.NvtSllod,
            _cpp.RigidNVT,
        ):
            raise TypeError(
                f"set_integrator expects VelocityVerlet, Brownian, NVELimit, NoseHooverNH, "
                f"ParrinelloRahmanNPT, NvtSllod, RigidNVT, or GearPC, got "
                f"{type(component).__name__}"
            )
        if type(component) in (_cpp.Brownian, _cpp.NVELimit, _cpp.RigidNVT) and self.device != "cpu":
            raise ValueError(f"{type(component).__name__} requires MD(device='cpu')")
        if gear_pc:
            self._require_same_device("GearPC", _GEAR_PC_TYPES[type(component)])
        if self.device == "cuda" and type(component) is _cpp.ParrinelloRahmanNPT:
            raise ValueError(
                "CUDA MD has no ParrinelloRahmanNPT (full-cell MTK). Use "
                "NoseHooverNH on an orthorhombic cell with device='cuda', or "
                "run ParrinelloRahmanNPT with device='cpu'"
            )
        has_bath = getattr(self, "_thermostat_type", None) is not None
        if type(component) is _cpp.NvtSllod and has_bath:
            raise ValueError("NvtSllod already thermostats; do not also set a thermostat")
        if gear_pc and has_bath:
            raise ValueError(
                "GearPC carries its own thermostat (GaussThermostat or "
                "ConfigurationalThermostat); do not also set a thermostat"
            )
        # NPH (tau_T = 0) barostats only and takes an
        # outside thermostat; NVT (tau_P = 0) thermostats only and
        # takes an outside barostat.
        nh = type(component) is _cpp.NoseHooverNH
        pr = type(component) is _cpp.ParrinelloRahmanNPT
        rigid = type(component) is _cpp.RigidNVT
        if rigid and (self._deforming or getattr(self, "_barostatted", False)):
            raise ValueError("RigidNVT requires a fixed box")
        thermostats = rigid or type(component) is _cpp.Brownian or pr or (nh and component.tau_T > 0)
        barostats = pr or (nh and component.tau_P > 0)
        sllod = type(component) is _cpp.NvtSllod
        if self._deforming and (barostats or sllod):
            raise ValueError("set_deform already controls the box")
        clash = (
            "thermostat"
            if thermostats and has_bath
            else "barostat"
            if barostats and getattr(self, "_barostatted", False)
            else None
        )
        if clash:
            raise ValueError(
                f"{type(component).__name__} already {clash}s; do not also "
                f"set a {clash}. Use VelocityVerlet + set_thermostat + "
                "set_barostat(BerendsenBarostat) for the split recipe, "
                "NoseHooverNH with tau_T = 0 (fix nph) + set_thermostat, or "
                "NoseHooverNH with tau_P = 0 (fix nvt) + set_barostat"
            )
        # Flags change only once the native slot accepted the integrator.
        self._cpp.set_integrator(component)
        self._integrator_thermostats = thermostats
        self._integrator_barostats = barostats
        self._nvt_sllod = sllod
        self._rigid_nvt = rigid
        self._gear_pc = gear_pc
        self._built = False
        return self

    def _require_same_device(self, name: str, built_for: str) -> None:
        """Refuse a live component constructed for the other device."""
        if built_for != self.device:
            raise ValueError(
                f"this {name} was constructed for device={built_for!r} and "
                f"the MD runs on device={self.device!r}; construct it with "
                f"{name}(..., device={self.device!r})"
            )

    def set_thermostat(self, component: object) -> MD:
        """Install a thermostat (``cpu::md::MD::set_thermostat``).

        ``NoseHoover`` (single chain), ``Langevin`` and
        ``CSVR`` (Bussi) run on both devices. The
        slot is plural: several ``CSVR(..., types=[...], bias="com")``
        thermostats, each on its own type group with its own seed, may be
        set on one driver. A thermostat never
        joins ``NvtSllod`` or an NPT integrator, which already thermostat.

        ``Berendsen(T_start, tau, dt, T_stop=None)`` weakly couples the whole
        system after each completed step. Use it alone on a local CPU run.
        A ``Dpd`` evaluator can accompany it only with ``gamma=0``.
        The integrator supplies the timestep when available. The Frame's
        ``thermostat_energy`` counts heat removed from the atoms.

        ``TempRescale`` corrects the whole system every N completed steps.
        It uses no timestep and requires a local CPU run.

        On CPU and CUDA, ``NoseHoover``, ``Langevin`` and ``CSVR`` use the
        timestep published by the integrator. Langevin scales its random
        force with the full ``VelocityVerlet`` step or the outer rRESPA step.
        Its constructor ``dt`` applies only if no component publishes a timestep.
        """
        if getattr(self, "_nvt_sllod", False):
            raise ValueError("NvtSllod already thermostats; do not also set a thermostat")
        if getattr(self, "_gear_pc", False):
            raise ValueError(
                "GearPC carries its own thermostat (GaussThermostat or "
                "ConfigurationalThermostat); do not also set a thermostat"
            )
        if getattr(self, "_integrator_thermostats", False):
            raise ValueError(
                "the integrator already thermostats; do not also set a "
                "thermostat (use VelocityVerlet + set_thermostat + "
                "set_barostat(BerendsenBarostat) for the split recipe, or "
                "NoseHooverNH with tau_T = 0 for NPH)"
            )
        previous = getattr(self, "_thermostat_type", None)
        if previous is _cpp.Berendsen or (previous is not None and type(component) is _cpp.Berendsen):
            raise ValueError("Berendsen acts on all atoms and cannot share the driver with another thermostat")
        if type(component) in (_cpp.Berendsen, _cpp.TempRescale):
            if self.device != "cpu":
                raise ValueError(f"{type(component).__name__} requires MD(device='cpu')")
        elif type(component) not in (_cpp.NoseHoover, _cpp.Langevin, _cpp.CSVR):
            raise TypeError(
                "set_thermostat expects Berendsen, TempRescale, NoseHoover, Langevin, or CSVR, "
                f"got {type(component).__name__}"
            )
        self._cpp.set_thermostat(component)
        self._thermostat_type = type(component)
        self._built = False
        return self

    def set_run_span(self, nfirst: int, nlast: int) -> MD:
        """Fix the temperature ramp to ``[nfirst, nlast]`` before the first chunk.

        Applies to ``Berendsen``, ``TempRescale``, ``Langevin`` and the ``NoseHooverNH``
        ``T_stop`` ramp. Continuation keeps the step counter (both
        devices), so one cool is many ``run(chunk)`` calls on one driver and
        the span is the whole cool. For Berendsen and TempRescale, setup
        leaves the implicit span open until the first positive run sets
        ``[0, n]``. Call this after ``set_thermostat`` / ``set_integrator``
        and before ``run``.
        """
        if int(nlast) <= int(nfirst):
            raise ValueError(f"run span [{nfirst}, {nlast}] is empty")
        self._cpp.set_run_span(int(nfirst), int(nlast))
        return self

    def set_adaptive_timestep(
        self,
        xmax: float,
        *,
        every: int = 1,
        tmin: float | None = None,
        tmax: float | None = None,
        emax: float | None = None,
        group_mask: int | None = None,
    ) -> MD:
        """Select the next Verlet interval at setup and every *every* completed steps.

        Use run length for *xmax*, run time for bounds and run energy for the
        optional force-norm times speed work estimate *emax*. A positive
        *group_mask* restricts estimation to matching atoms.group_mask bits.
        The selected interval applies to all atoms. Choose before the first run.
        """
        self._require_same_device("adaptive timestep", "cpu")
        self._cpp.set_adaptive_timestep(xmax, every=every, tmin=tmin, tmax=tmax, emax=emax, group_mask=group_mask)
        self._built = False
        return self

    @property
    def adaptive_timestep(self) -> _cpp.AdaptiveTimestep | None:
        """Read-only interval limits, or None for fixed steps. Omitted limits remain None."""
        self._require_same_device("adaptive timestep", "cpu")
        return self._cpp.adaptive_timestep

    @property
    def barostat_reference_temperature(self) -> float:
        """Temperature used by the local NoseHooverNH barostat in run units.

        Read after run(frame, 0) or a positive run. NPH keeps its initial
        reference across chunks, while NPT reports the live target.
        """
        self._require_same_device("barostat_reference_temperature", "cpu")
        return self._cpp.barostat_reference_temperature

    @property
    def timestep(self) -> float:
        """Interval for the next step in run time units."""
        self._require_same_device("timestep", "cpu")
        return self._cpp.timestep

    @property
    def time(self) -> float:
        """Time of the last completed step in run time units."""
        self._require_same_device("time", "cpu")
        return self._cpp.time

    def set_respa(self, loop: list[int], levels: dict[str, int] | None = None) -> MD:
        """Integrate with the multiple-timestep rRESPA scheme.

        ``loop`` is ``[n1, ..., n(N-1)]``: level k runs ``loop[k-1]`` times
        per step of level k+1, and the outermost level steps with ``dt``.
        ``levels`` maps ``bond``, ``angle``, ``dihedral``, ``improper``,
        ``pair`` or ``kspace`` to a level counted from 1 (innermost). Unset
        terms default to: bond innermost, angle with bond, dihedral with
        angle, improper with dihedral, pair outermost, kspace with pair.
        The constant biases ``efield`` and ``addforce`` each default to the
        outermost level. Their levels are independent of interaction order.
        Levels outside 1 through N raise ValueError. Inner bias levels require CPU.
        On one rank or one GPU, Langevin acts at the outermost ``post_force``
        with the outer timestep. Use ``set_run_span`` to ramp across runs.
        The first ``run`` rejects unsupported fixes such as standalone
        ``NoseHoover``.
        """
        self._cpp.set_respa([int(n) for n in loop], {k: int(v) for k, v in (levels or {}).items()})
        self._built = False
        return self

    def set_deform(
        self,
        mode: str,
        rate: float | None = None,
        dt: float | None = None,
        axis: int = 0,
        *,
        amplitude: float | None = None,
        period: float | None = None,
        remap: str | None = None,
        elapsed_steps: int | None = None,
    ) -> MD:
        """Drive one edge or tilt of the periodic cell.

        For "wiggle", run locally without the MPI launcher.
        Omit rate and dt. Add amplitude (run length units)
        times sin(2πt/period) to entry x, y, z, yz, xz or xy (axis 0..5).
        The period uses run time units. After each final kick, remap="x"
        (default) preserves fractional positions. With remap="v", lab
        positions stay fixed and wrapping corrects velocity at exchange.
        Use a periodic upper triangular cell that needs no basis flips.
        For a fresh driver on a saved frame, supply elapsed_steps. Keep
        the same driver and frame for uninterrupted force and rate history.

        For "erate" and "trate", scale Cartesian row *axis* (0, 1, 2 for x, y, z)
        of the initial cell by 1 + rate*t or exp(rate*t) at elapsed time t.
        The remap leaves velocities unchanged. Use inverse run time units
        for *rate* and run time units for *dt*. An integrator that publishes
        its timestep overrides *dt*. Keep 1 + rate*t positive for engineering
        compression. Only one component may control the box.
        """
        if getattr(self, "_rigid_nvt", False):
            raise ValueError("RigidNVT requires a fixed box")
        if (
            self._deforming
            or getattr(self, "_barostatted", False)
            or getattr(self, "_integrator_barostats", False)
            or getattr(self, "_nvt_sllod", False)
        ):
            raise ValueError("another component already controls the box")
        if mode == "wiggle":
            if self.device != "cpu":
                raise ValueError("set_deform wiggle requires a local CPU driver")
            if rate is not None or dt is not None or amplitude is None or period is None:
                raise ValueError("set_deform wiggle requires amplitude and period and uses the integrator timestep")
            if remap not in (None, "x", "v"):
                raise ValueError("set_deform wiggle remap must be 'x' or 'v'")
            self._cpp.set_deform_wiggle(
                axis, amplitude, period, remap == "v", 0 if elapsed_steps is None else elapsed_steps
            )
        else:
            if mode not in ("erate", "trate"):
                raise ValueError("set_deform mode must be erate, trate or wiggle")
            if rate is None or dt is None or any(v is not None for v in (amplitude, period, remap, elapsed_steps)):
                raise ValueError("set_deform erate and trate take only rate, dt and axis")
            self._cpp.set_deform(mode, rate, dt, axis)
        self._deforming = True
        self._built = False
        return self

    def set_barostat(self, component: object) -> MD:
        """Install a barostat (``cpu::md::MD::set_barostat``).

        A barostat holds the system at a target pressure by rescaling the
        periodic cell. ``BerendsenBarostat`` rides *alongside* the
        integrator and a thermostat, so a Berendsen NPT run is
        ``set_integrator(VelocityVerlet(dt))`` +
        ``set_thermostat(...)`` + ``set_barostat(BerendsenBarostat(...))``.
        The NPT integrators (``NoseHooverNH``, ``ParrinelloRahmanNPT``)
        replace the integrator instead and take no separate barostat.

        Pressure targets are in the run's pressure unit (metal: bar,
        real: atm; positive means compressive).
        """
        if getattr(self, "_rigid_nvt", False):
            raise ValueError("RigidNVT requires a fixed box")
        if type(component) is not _cpp.BerendsenBarostat:
            raise TypeError(f"set_barostat expects BerendsenBarostat, got {type(component).__name__}")
        if self._deforming:
            raise ValueError("set_deform already controls the box")
        if getattr(self, "_integrator_barostats", False):
            raise ValueError(
                "the integrator already barostats; do not also set a "
                "barostat (use VelocityVerlet + set_thermostat + "
                "set_barostat(BerendsenBarostat) for the split recipe, or "
                "NoseHooverNH with tau_P = 0 for NVT)"
            )
        self._cpp.set_barostat(component)
        self._barostatted = True
        self._built = False
        return self

    def set_observer(self, component: object) -> MD:
        """Install an observer (``Driver::set_observer``).

        RDF, MSD and VACF sample the initial state and every ``freq``
        completed steps (0 means every step). Continue with the same
        unedited frame. For MSD and VACF, pass the fixed time between
        samples as ``dt`` in run units. Keep the observer and call
        :meth:`shutdown` after the last run to read its results.

        ``InitVelocity`` (Maxwell–Boltzmann seeding, net momentum removed),
        ``FixShake`` and ``FixRattle`` (distance constraints; a bond/angle
        type is the value the Frame stores — a molpy ``type_id`` as is, the
        same index the bonded tables use) run on both devices. ``FixLincs``
        (the same rules, solved by the LINCS matrix expansion) is CPU only.
        ``FixSettle`` copies rigid water tag triples for local CPU runs.
        ``ConfigurationalTemperature`` (borrowed, built for this driver's
        device with ``ConfigurationalTemperature(every, device=...)``)
        evaluates the first-order configurational temperature; after ``run``
        read the last evaluation (``temperature``, ``force_sq``,
        ``laplacian``) and the run's ``T_CONF`` (``mean_temperature``) on the
        object. Every force term must then supply its curvature.
        ``ElasticSolid``, ``ContinuumTie`` and ``ContinuumContact`` (borrowed, CPU only)
        couple a solid to atoms by ties or frictionless contact. See ``help(atomiverse.multiscale)``.

        A single ``VirtualSites`` table is copied on registration. Construct
        the table and LJ walls with the driver's device. Register fixed
        ``FixWallLJ93`` and ``FixWallLJ126`` faces here on CPU or CUDA.
        On CPU this also accepts a moving ``FixWallLJ93`` with a ``ramp``.
        MD borrows each face so you can read ``last_reaction`` after a run.
        ``FixWallLJ1043`` requires a local CPU driver.

        ``ClassicalPolarization(device=self.device)`` uses signed ``ix``, ``iy``, ``iz`` images in
        a periodic cell. Read ``dipole`` and ``polarization`` after a step.
        ``PotentialProfile(n_bins, z_min, z_max)`` reads ``atoms.charge`` at
        each step on either local device and publishes the last edge drop
        in ``frame.meta["potential_drop"]``. Read
        ``rho``, ``field`` and ``psi`` snapshots on the borrowed observer.
        ``SpeciesDensityProfile(species_types, n_bins, z_min, z_max)`` bins
        ``atoms.type_id`` in the half-open window at step end. Read
        ``binned_counts``, ``density`` and ``mean_density`` in type order.
        Register each density profile instance only once per driver.
        Species density requires a local CPU driver.
        Register ``FixMove(vx, vy, vz, type_id)`` for translation in run
        length/time units or supply a point, axis and period for rotation.
        VelocityVerlet supplies the timestep and skips driven atoms.
        FixMove tracks unwrapped positions by tag and zeros the selected
        forces even at setup. Register one motion per type and one driver
        per instance. Later force writers such as Langevin are rejected.

        Register ``FixRecenter(("INIT", None, 0.0))`` to restore the initial x
        center of mass and set its z coordinate to zero after each drift.

        Register one FixWallReflect per nonperiodic face for specular reflection after drift.

        ``DipoleElectrodeJoint(eta, alpha_by_type)`` writes electrode charges
        before force evaluation. For moving electrodes, call
        ``joint.set_rebuild_matrix_every_step(True)`` before registration.
        The periodic constructor with beta, cutoff and accuracy always
        rebuilds. Read ``joint.last_mu`` in ascending atom tag order.

        Register QEq for all-atom charge updates before the initial and
        subsequent forces. Provide type_id, charge and a covering half list.
        Only one charge solver can be attached to a driver.

        Register a single ``ConstPotBO`` before its ``ChargeChargeAutocorr``
        and ``ElastanceObserver``. Each solver belongs to one live driver.
        Register each observer instance once. Each type selected by the
        solver must occur among owned atoms and be registered once. Use
        ``add_electrode_charge(type, q_total)`` for a prescribed total [e].
        This disables neutrality projection even with mixed controls.
        After ``run(frame, 0)`` or a step, read site charges from
        ``frame["atoms"]["charge"]`` and floating potentials [V] from
        ``electrode_potential(group)`` in zero-based registration order.

        ``ElectrodeChargeObserver`` sums current charges by distinct ``type_id``
        at step end, with or without a solver. Absent types give zero.
        The observer returns totals in the driver's run units. The first
        three totals in ``frame.meta["electrode_charge"]`` use the Frame's
        source units. A zero-step run takes no sample. When several charge
        observers are registered, the last one supplies the Frame entry.
        Use the same device for the charge observer and the local MD driver.
        CUDA Python MD samples fixed charges and publishes on run return.

        ``CapacitanceChargeFluctuation`` samples the first requested type's
        total charge at each step end. Its mean and population variance
        accumulate across runs until ``reset()``. Both observers read
        ``atoms.type_id`` and ``atoms.charge`` directly.
        Capacitance, the solver and its response observers require a local
        CPU driver. All these components require a charge column.
        They cannot be serialized into an MPI task. For CUDA, use the C++
        ``ATV::cuda::md::ConstPotBO`` component.
        """
        cpu_only = isinstance(
            component,
            (
                _cpp.QEq,
                _cpp.FixMove,
                _cpp.FixWallLJ1043,
                _cpp.FixWallReflect,
                _cpp.FixRecenter,
                _cpp.SpeciesDensityProfile,
                *_TRAJECTORY_TYPES,
                _cpp.FixSettle,
            ),
        )
        if cpu_only and self.device != "cpu":
            raise ValueError(f"{type(component).__name__} requires a local CPU driver")
        local = cpu_only or isinstance(component, _cpp.PotentialProfile)
        if type(component) in _SITE_AND_WALL_TYPES:
            self._require_same_device(
                type(component).__name__.removeprefix("_Cuda"),
                _SITE_AND_WALL_TYPES[type(component)],
            )
            local = True
        configurational = type(component) in _CONFIGURATIONAL_TEMPERATURE_TYPES
        if type(component) in _POLARIZATION_TYPES:
            self._require_same_device("ClassicalPolarization", _POLARIZATION_TYPES[type(component)])
        elif type(component) in _ELECTRODE_TYPES:
            self._require_same_device("ElectrodeChargeObserver", _ELECTRODE_TYPES[type(component)])
        elif type(component) in (
            _cpp.CapacitanceChargeFluctuation,
            _cpp.ChargeChargeAutocorr,
            _cpp.ConstPotBO,
            _cpp.DipoleElectrodeJoint,
            _cpp.ElastanceObserver,
        ):
            self._require_same_device(type(component).__name__, "cpu")
        elif (
            not local
            and not configurational
            and type(component)
            not in (
                _cpp.InitVelocity,
                _cpp.ZeroMomentum,
                _cpp.FixShake,
                _cpp.FixRattle,
                _cpp.FixLincs,
                *_SOLID_TYPES,
            )
        ):
            raise TypeError(
                f"set_observer expects InitVelocity, FixShake, FixRattle, "
                "VirtualSites, ClassicalPolarization, PotentialProfile, "
                "RDF, MSD, VACF, SpeciesDensityProfile, FixWallLJ93 (fixed or moving on CPU), FixWallLJ126, FixWallLJ1043, "
                "FixMove, FixWallReflect, FixRecenter, "
                "FixLincs, FixSettle, ZeroMomentum, ConfigurationalTemperature, QEq, ConstPotBO, DipoleElectrodeJoint, "
                "CapacitanceChargeFluctuation, ChargeChargeAutocorr, "
                "ElastanceObserver, ElectrodeChargeObserver, "
                "ElasticSolid, ContinuumTie or ContinuumContact, got "
                f"{type(component).__name__}"
            )
        if self.device == "cuda" and type(component) is _cpp.FixLincs:
            raise ValueError(
                "FixLincs is implemented on device='cpu' only; use FixShake or FixRattle with device='cuda'"
            )
        if isinstance(component, _cpp.ZeroMomentum):
            self._require_same_device("ZeroMomentum", "cpu")
        if isinstance(component, _SOLID_TYPES):
            self._require_same_device(type(component).__name__, "cpu")
        if configurational:
            self._require_same_device(
                "ConfigurationalTemperature",
                _CONFIGURATIONAL_TEMPERATURE_TYPES[type(component)],
            )
        self._cpp.set_observer(component)
        self._built = False
        return self

    def set_evaluator(self, component: object) -> MD:
        """Register a force or energy contribution or a post-force transformation.

        Each call appends an evaluator. The driver sums additive terms such as
        pair, bond and electrostatic forces. On CPU, an unsupported component
        raises ``TypeError`` listing the accepted types, including both LJ
        wall styles.

        Register one ``atv.bias.ABF`` to estimate the radial mean force on an
        unconstrained pair. It reads conservative forces after the force
        phase and applies feedback before drives and Langevin noise.

        ``FixSetForce`` replaces selected axes before each Verlet kick. Use
        None to preserve a component and read original_force for the incoming sum.

        In single-rank CPU Verlet runs, ``FixLineForce`` keeps the component
        of the accumulated force along its direction. ``FixPlaneForce`` removes
        that component. Both modify forces in place after loads such as gravity
        and drag, regardless of registration order, and before virtual-site
        redistribution and constraint corrections. This also applies before
        the first half-kick. Omit ``type_id`` to project all owned atoms or
        supply a positive value to select atoms by their current ``type_id``.

        Use ``FixWallRegion`` for a fixed harmonic sphere or infinite cylinder
        on one rank. Its ``last_reaction`` is the vector force on the wall.
        Edits to ``atoms.group_mask`` between Verlet runs take effect before
        the next half-kick if all components accept identity changes.

        On CPU, register one ``FixWallHarmonic``, ``FixWallLJ93``, ``FixWallLJ126``
        or ``FixWallMorse`` per plane. For fixed LJ walls on CUDA, use
        ``set_observer``. MD keeps each face alive, applies it before the
        first kick and after each force evaluation, and updates its signed
        ``last_reaction`` in run force units. Run without the MPI launcher.
        With ``FixWallLJ93``, ``ramp=(stop, first, last)`` uses cumulative Verlet
        steps across runs on the same frame. Potential energy includes the
        instantaneous wall interaction and excludes accumulated work.

        ``ChargingWork`` reads ``type_id`` and ``charge`` [e] on each evaluation.
        Use metal units without the MPI launcher. The work [eV] contributes
        to ``energy`` and ``energy_charging_work`` and is available as ``last_work``.

        On CUDA the electronic methods with forces in a loop are ``CudaRHF``,
        ``CudaUHF``, ``GFN1``, ``AM1``, ``RM1``, ``MNDO`` and ``PM3``; any other
        raises ``TypeError``.

        Gaussian methods (``RHF``, ``UHF``, ``RKS``, ``UKS``) and ``DFTB2``
        are borrowed as live native nodes/components. This driver keeps their
        Python owners alive; their diagnostics remain on the original object.
        These registrations currently require running without the MPI launcher.

        ``AM1`` belongs here too: registering it makes the run
        Born-Oppenheimer molecular dynamics — one semiempirical SCF solve
        per step, forces from it. It needs no ``NeighborList`` (AM1 is
        molecular, not a pair style). AM1 and RM1 are borrowed and kept alive;
        their diagnostics remain on the original object. MPI launcher transport
        for borrowed methods is explicitly unsupported.

        ``PW`` is the same story on a plane-wave Hamiltonian:
        registering it makes the run plane-wave Born-Oppenheimer dynamics,
        with analytic ionic forces from the converged density. It likewise
        takes no ``NeighborList``, and it additionally needs the frame to
        carry a ``box`` — a plane-wave basis is defined by the cell. Each
        step costs one SCF solve (forces reuse its density), so size the
        cell, ``ecut_ry`` and ``max_iter`` for the number of steps you
        actually want.

        With ``potentials.pair.LJDipoleCut`` or ``potentials.pair.LJSFDipoleSF``, local MD keeps ``mux, muy, muz``
        fixed in the laboratory frame and writes ``tqx, tqy, tqz`` at each force evaluation.

        For implicit TIP4P water, register both ``potentials.pair.LJCutTip4pLong`` and
        ``longrange.KSpacePPPMTip4p`` with local CPU MD. Use the pair's
        ``neighbor_cutoff()`` to cover the displaced charge sites.

        For a neutral slab, register ``Ewald2D(device=...)`` once on the same
        device with a neighbor list covering the cutoff (half list on CPU).
        It provides the complete electrostatics for local fixed-cell
        velocity Verlet. Preserve the frame's ``iz`` column between runs.

        Three caveats, because they are the ones this dispatch cannot catch
        for you:

        * ``CoulLong`` and ``KSpacePME`` are the two halves of one Ewald
          split. Register both, with the same ``alpha`` — the driver
          rejects a lone half at :meth:`build`, not here.
        * every Coulomb style reads the per-atom ``charge`` column [e] of
          the frame, and :meth:`run` refuses a frame that has none.
        * With ``gamma > 0``, ``potentials.pair.Dpd`` supplies a pairwise
          thermostat. Omit other thermostats and use the integrator's
          ``dt``. Combining it with ``Berendsen`` raises ``ValueError`` on
          the second registration in either order. Set ``gamma=0`` for
          conservative DPD forces alone.
        """
        if isinstance(component, _cpp.FixGravity) and self.device != "cpu":
            raise ValueError("FixGravity requires local CPU MD")
        if isinstance(component, _cpp.FixOscillatingEfield) and self.device != "cpu":
            raise ValueError("FixOscillatingEfield requires local CPU MD")
        method_device = getattr(component, "device", None)
        if method_device is not None and method_device != self.device:
            raise ValueError("Evaluator and driver must use the same device")
        if self.device == "cuda":
            try:
                self._cpp.set_evaluator(component)
            except TypeError:
                raise TypeError(
                    f"CUDA MD does not support {type(component).__name__} as an evaluator. Electronic methods "
                    "with forces in a CUDA loop: CudaRHF, CudaUHF, GFN1, AM1, RM1, MNDO and PM3. "
                    'Use MD(device="cpu") for the others.'
                ) from None
        else:
            _bind_evaluator(self._cpp, component, _MD_EVALUATORS)
        self._built = False
        return self

    def set_neighbor(self, component: object) -> MD:
        """Install the neighbor list (``Driver::set_neighbor``)."""
        if type(component) is not _cpp.NeighborList:
            raise TypeError(f"set_neighbor expects NeighborList, got {type(component).__name__}")
        self._cpp.set_neighbor(component)
        self._built = False
        return self

    def set_pressure_series(self, path: str, every: int, epsilon_ev: float, direction: int) -> MD:
        """Write strain, −P* and cell at step zero and every stride thereafter.

        Use directions 0..5 for x, y, z, yz, xz, xy. Extension is relative
        to the initial edge. Shear is the current tilt divided by the initial
        perpendicular edge, including any initial tilt and jumps at flips.
        Pressure includes lab-frame kinetic stress. Step zero uses the input
        velocities before the first streaming kick. Use a positive energy
        scale in eV (σ = 1 Å) or reduced units for unscaled LJ.

        CPU files include the run unit style and any LJ reference in a
        comment below the column names. Runs on the same CPU Frame retain
        the reference cell and omit duplicate rows. On CUDA use one
        continuous deformation run.
        """
        self._cpp.set_pressure_series(str(path), int(every), float(epsilon_ev), int(direction))
        self._built = False
        return self

    def set_thermo(self, every: int, *, keywords: list[str] | None = None) -> MD:
        """Set thermo print cadence (``Driver::set_thermo(N)``).

        Local runs can select thermo columns with ``keywords``. Request
        ``["pe", "press"]`` for energy and virial evaluation. Omit the list
        or pass an empty list for the default output and MPI support.

        Both backends: CPU ``cpu::md::MD::set_thermo``, CUDA
        ``cuda::md::MD::set_thermo`` (lines printed by a worker thread from
        the driver's shared capture buffer, never a stepping-thread sync).

        The ``step`` column counts
        completed MD steps and each line is the state after that many
        steps. A run prints the header and the initial state, then the
        state after every ``every``-th step and after its last step —
        ``run(frame, 1000)`` at ``every=100`` prints steps 0, 100, …, 1000.
        ``every=0`` prints the first and last step of each run only.
        """
        self._cpp.set_thermo(int(every), [] if keywords is None else keywords)
        self._built = False
        return self

    def set_record(self, component: object) -> MD:
        """Install a recorder (``Driver::set_record``, plural).

        Recorders bind at ``end_of_step`` and own their stride gate. A
        record's
        ``step`` is the number of completed MD steps and it holds the state
        after exactly that many steps (elapsed time). A run of ``n``
        steps at cadence ``k`` records the initial state and the states
        after steps ``k, 2k, …`` up to and including ``n`` (``0, k, …, n``
        when ``k`` divides ``n``); a step is never recorded twice.

        * ``Thermo(freq)`` — maps to the driver's ``set_thermo(freq)``
          print cadence (CPU; on CUDA use :meth:`set_thermo`).
        * ``XYZ(filename, freq)`` — extended-XYZ positions (CPU).
        * ``MrecRecorder(path, every)`` — the molrec (``*.mrec``)
          trajectory, on **both** devices with the same columns:
          positions, velocities, forces, charges, int32 images, tags,
          mass, cell, energies (total and per term), ``step`` and
          ``time`` [time], plus the identity columns the frame carries
          (``type_id`` and/or ``atomic_number``). Read it with
          ``molpy.io.mrec.MrecReader``. After :meth:`run` returns the
          store holds every frame of that run; on CUDA the frames are
          written by a worker thread through the driver's shared capture
          buffer (``MD(capture_buffer_bytes=...)``) — the step loop waits
          only when that buffer is full, never drops a frame, and a writer
          failure stops the run with ``RuntimeError`` naming the store.
          ``run()`` calls on the same frame continue its trajectory on both
          devices (the boundary step is written once: ``run(f, 4);
          run(f, 4)`` at ``every=2`` records steps 0, 2, 4, 6, 8).
          Carried by the MPI launcher (rank 0 gathers and writes).

        An unsupported component raises ``TypeError`` naming the
        supported ones for this device.
        """
        supported_types = _CUDA_RECORDER_TYPES if self.device == "cuda" else _RECORDER_TYPES
        if type(component) in supported_types:
            self._cpp.set_record(component)
            self._built = False
            return self
        supported = ", ".join(t.__name__ for t in supported_types) or "none"
        raise TypeError(
            f"set_record on device {self.device!r} does not support {type(component).__name__}. Supported: {supported}"
        )

    def on(self, phase: str) -> PhaseBuilder:
        """Escape hatch: explicit phase binding.

        CUDA accepts only FixEfield at post_force. On CPU *phase* is one of:
        ``initial_integrate``, ``pre_force``, ``force``, ``post_force``,
        ``final_integrate``, ``end_of_step``.

        Raises ``RuntimeError`` once :meth:`run` has completed: ``on`` is the
        registration entry point, so the refusal lands here rather than at
        ``PhaseBuilder.add``.
        """
        cpp_phase = _PHASE_MAP.get(phase)
        if cpp_phase is None:
            valid = ", ".join(f'"{p}"' for p in _PHASE_MAP)
            raise ValueError(f"Unknown phase {phase!r}. Valid phases: {valid}")
        # The handle owns the already-run guard and is asked FIRST: a refused
        # registration must leave this object's build state untouched.
        cpp_builder = self._cpp.on(cpp_phase)
        self._built = False
        return PhaseBuilder(cpp_builder)

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def build(self) -> None:
        """Compile the execution plan (called automatically by ``run``)."""
        self._cpp.build()
        self._built = True

    def run(self, frame: object, n_steps: int) -> None:
        """Run *n_steps* of MD on *frame*.
        A local soft pair belongs to one driver at a time. Change its
        ``lambda_`` between runs without registering it again. Read
        ``dU_dlambda()`` after a successful run, before changing the
        coupling, starting another run or releasing the driver.

        *frame* is a ``molpy.Frame``. The C++ driver borrows it, materializes
        a transient execution frame, advances it, and writes
        positions / velocities / forces / energy back into *frame* in place.

        Raises ``RuntimeError`` before any compute if an electrostatic
        evaluator, ``QEq``, ``ClassicalPolarization``, ``PotentialProfile``,
        ``ElectrodeChargeObserver`` or ``CapacitanceChargeFluctuation`` is registered
        and *frame* has no per-atom ``charge`` column. Supply charges in the
        Frame's source units. After import, a missing column is
        indistinguishable from deliberate zeros.
        Insert an explicit zero column to mean zero.

        A completed run freezes driver registration. For a borrowed
        ``FixOscillatingEfield``, edit amplitudes, period or phase directly.
        The next run refreshes the boundary force before the first kick.
        The integrator's timestep takes precedence over the field's dt.

        The MPI launcher creates a new driver for each call, restarting
        the step counter. For a local run on either device, passing the
        unedited frame the previous call returned continues the trajectory. The
        integrator's history and thermostat variables (Gear history, ξ,
        Nosé–Hoover chains), the step count and the recorders' step axis
        carry over. Editing that frame between runs restarts what depends
        on the edited input (e.g. the Gear history and ξ after a position or
        velocity edit). With RDF, MSD or VACF attached, an edit or a
        different frame requires a fresh driver and new observers.
        """
        try:
            if not self._built:
                self.build()
            self._cpp.run(frame, n_steps)
        except Exception:
            if self.device == "cuda":
                self._cpp._invalidate_results()
            raise

    def shutdown(self) -> None:
        """End a local CPU trajectory and finalize its streaming observers.

        The observer retains the result. Reading a curve with too few
        samples raises RuntimeError. Use a fresh driver and observers
        for another trajectory.
        """
        if self.device != "cpu":
            raise ValueError("MD.shutdown requires a local CPU driver")
        self._cpp.shutdown()

    def capture_stats(self) -> dict[str, float]:
        """Accounting of the driver's shared capture buffer.

        Keys: ``budget_bytes``, ``frame_bytes`` (one captured frame),
        ``capacity`` (frames the budget holds), ``captures`` (frames
        captured — one per captured step, however many consumers read it),
        ``peak_bytes``, ``blocked_episodes`` and ``blocked_seconds`` (how
        often and how long the run waited for space). All zero before the
        first run or when no asynchronous consumer is mounted.
        """
        return dict(self._cpp.capture_stats())

    def enable_profiling(self, level: str = "components") -> None:
        """Select what :meth:`run` records into the driver's profile.

        *level* is ``"off"``, ``"components"`` (one site per component
        launch), ``"scopes"`` (plus regions inside components) or
        ``"trace"`` (plus a per-interval trace). The default level is
        ``"components"`` on CPU (it feeds the end-of-run summary table) and
        ``"off"`` on CUDA (profiling brackets every launch with CUDA events
        and keeps CUDA graphs off). Calling it clears the samples recorded so
        far, so a call after a warm-up run starts a fresh measurement.

        Raises ``ValueError`` for another level name.
        """
        self._cpp.enable_profiling(level)

    def profile(self) -> dict[str, Any]:
        """The profile of the runs since the last :meth:`enable_profiling`.

        Returns the parsed ``atomiverse.profile/1`` document: ``schema``,
        ``backend``, ``level``, ``clock``, ``ranks``, ``steps``,
        ``loop_seconds``, ``dropped_samples``, ``incomplete``, ``sites``
        (one entry per site: ``key`` = ``node/phase/component[/scope]``,
        ``category``, ``calls``, ``total_s``, ``min_s``, ``max_s``, ...),
        ``gauges`` and ``trace``. See docs/developer/profiling.md.
        """
        return json.loads(self._cpp.profile_json())

    def __repr__(self) -> str:
        state = "built" if self._built else "not built"
        return f"MD({state})"


# The plain re-exports are the lines of `md/_names.py`; integrators,
# thermostats and barostats live in the sibling modules `md.integrator`,
# `md.thermostat` and `md.barostat`.
from atomiverse.md import _names
from atomiverse.md._names import *  # noqa: F403

#: Constant uniform electric field —
#: ``cpu::md::FixEfield`` / ``cuda::md::FixEfield``. ``Ex, Ey, Ez`` in the
#: run's electric-field unit (V/Å for ``real`` and ``metal``); register it with
#: :meth:`MD.set_evaluator`. F = qE in the run's force unit (real:
#: 23.06055 kcal/mol/Å per e·V/Å, metal: 1 eV/Å); the energy is
#: −Σ q E·r^u on unwrapped coordinates and no virial is added.
FixEfield = _cpp.FixEfield

_MD_EVALUATORS = (
    _cpp.ChargingWork,
    _cpp.Ewald2D,
    _cpp.PeriodicFMM,
    _cpp.FixAveForce,
    _cpp.FixDfield,
    _cpp.FixGravity,
    _cpp.FixLineForce,
    _cpp.FixOscillatingEfield,
    _cpp.FixPlaneForce,
    _cpp.FixSetForce,
    _cpp.FixSMD,
    _cpp.FixSpringSelf,
    _cpp.FixSpringCouple,
    _cpp.FixSpringTether,
    _cpp.FixViscous,
    _cpp.FixWallHarmonic,
    _cpp.FixWallLJ126,
    _cpp.FixWallLJ93,
    _cpp.FixWallMorse,
    _cpp.FixWallRegion,
    _cpp.PairCoulSoft,
    _cpp.PairLJDipoleCut,
    _cpp.PairLJSFDipoleSF,
    _cpp.PairLJCutTip4pLong,
    _cpp.PairLJSoft,
    _cpp.PairLJPirani,
    _cpp.PairMieCut,
    _cpp.PairZBL,
    _cpp.PairSDK,
    _cpp.PairBuffered147,
    _cpp.REBO,
    _cpp.PimInducedDipole,
    _cpp.PairE3B,
    _cpp.StillingerWeber,
    _cpp.DispersionD3,
    _cpp.ADP,
    _cpp.EAM,
    _cpp.AGNI,
    _cpp.ReaxFFBonds,
    _cpp.Tersoff,
    _cpp.ThreeBodyTable,
    _cpp.UF3,
)
if has_domain("kspace"):
    _MD_EVALUATORS += (_cpp.KSpacePPPMTip4p, _cpp.PairLJPME)


def ClassicalPolarization(*, device: str = "cpu"):
    """Measure the itinerant dipole and polarization after each local MD step.

    Match the MD device and supply atoms.charge. Signed images unwrap positions
    in the current orthorhombic or triclinic cell. After run returns, read
    dipole (charge times length) and polarization (charge per area) in run units.
    """
    return backend_type(device, "ClassicalPolarization", "_CudaClassicalPolarization")()


def ElectrodeChargeObserver(electrode_types, *, capture_every: int = 0, device: str = "cpu"):
    """Sum charges for distinct type IDs at the end of each local MD step.

    Match the MD device. Read total_charges in run units after run returns.
    Positive capture_every retains steps 0, stride, ... in sample_steps and
    corresponding rows in sample_charges. Changing Frame resets the history.
    Zero (default) keeps only the latest totals.
    With capture enabled, attach the observer to only one live MD driver.
    """
    cls = backend_type(device, "ElectrodeChargeObserver", "_CudaElectrodeChargeObserver")
    return cls(electrode_types, capture_every=capture_every)


def ConfigurationalTemperature(every: int = 1, *, device: str = "cpu"):
    """First-order configurational temperature observer.

    ``cpu::ConfigurationalTemperature(every)`` or, with ``device="cuda"``,
    ``cuda::ConfigurationalTemperature(every)``: install it on an ``MD`` of
    the same device with :meth:`MD.set_observer`, then read the last
    evaluation (``temperature`` / ``force_sq`` / ``laplacian``) and the run
    average ``mean_temperature`` = <N>/(k_B <D>) on it. With velocity
    Verlet the observer samples completed steps 1, 1 + every, and so on.
    Continuing on the unedited frame preserves this cadence. Each call
    restarts the averages and the sample count. The CUDA observer
    keeps its sums on the device and publishes them when ``run`` returns.
    """
    return backend_type(device, "ConfigurationalTemperature", "_CudaConfigurationalTemperature")(every)


__all__ = [
    "MD",
    "ClassicalPolarization",
    "ConfigurationalTemperature",
    "ElectrodeChargeObserver",
    "FixEfield",
    "PhaseBuilder",
]
__all__ += [name for name in vars(_names) if not name.startswith("_")]

if _TRAJECTORY_TYPES:
    RDF, MSD, VACF = _TRAJECTORY_TYPES
    __all__ += ["MSD", "RDF", "VACF"]

if hasattr(_cpp, "Remd"):
    Remd = _cpp.Remd
    __all__.append("Remd")
