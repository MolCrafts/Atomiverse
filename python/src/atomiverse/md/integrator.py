"""Time integrators (mirrors ``cpu/dynamics/`` integrator components).

An *integrator* is the component that advances positions and velocities by
one timestep. Exactly one is installed per run: the two NPT integrators
below fold thermostatting and barostatting into that same step, so they
*replace* ``VelocityVerlet`` rather than joining it. (NPT is the ensemble
at constant particle number, pressure and temperature.)

Canonical deep path: ``atomiverse.md.integrator.VelocityVerlet``; the
top-level convenience name ``atomiverse.md.integrator.VelocityVerlet`` is the same class.

Install via ``MD.set_integrator(VelocityVerlet(dt))``.
"""

from atomiverse._binding import _cpp, backend_type

#: Symplectic velocity-Verlet integrator — ``cpu::md::VelocityVerlet(dt [time])``.
VelocityVerlet = _cpp.VelocityVerlet

#: Overdamped position integrator in run units.
Brownian = _cpp.Brownian

#: Displacement-limited Verlet for initial relaxation, in run-style units.
NVELimit = _cpp.NVELimit

#: Nosé–Hoover chains with a barostat: NPT (``tau_T > 0``) or NPH
#: (``tau_T = 0``, no atom thermostat) — ``cpu::md::NoseHooverNH(T_target [temperature], tau_T [time],
#: P_target [pressure], tau_P [time], dt [time], drag = 0, mtchain = 3,
#: mpchain = 3, couple_axis = [True, True, True], T_stop = None [temperature])``.
#: The five leading arguments are required; the rest are optional
#: (see the class docstring). Replaces the plain
#: integrator; the cell breathes along the enabled axes only.
NoseHooverNH = _cpp.NoseHooverNH

#: MTK integrator with full cell-matrix (Parrinello-Rahman) degrees of
#: freedom — ``cpu::md::ParrinelloRahmanNPT(T_target [temperature], P_target [pressure],
#: tau_T [time], tau_P [time], dt [time])``. All six strain-rate components
#: evolve, so the cell can shear as well as breathe. Replaces the plain
#: integrator. Mind the argument order: both setpoints first, then both
#: coupling times — the reverse pairing of ``NoseHooverNH``.
ParrinelloRahmanNPT = _cpp.ParrinelloRahmanNPT

#: NVT SLLOD at a constant engineering strain rate.
#: ``NvtSllod(temperature [temperature], tau [time], dt [time], rate [1/time], direction,
#: tchain=1, psllod=False)``. ``direction`` is 0..5 for x, y, z, yz, xz, xy.
#: ``tchain`` sets the Nosé–Hoover chain length. Supply peculiar velocities
#: on a fresh Frame. After the first step velocities are laboratory values.
#: With ``psllod=True`` the velocity gradient acts on laboratory velocities.
#: Reuse the same Frame to preserve strain, chain and pending flips across
#: blocks. A tilt beyond half its box length flips after the next drift. Replaces
#: ``VelocityVerlet`` and includes the peculiar-velocity thermostat, so do not
#: add another thermostat. The MPI launcher cannot carry this integrator.
NvtSllod = _cpp.NvtSllod

#: RigidNVT(temperature, tau, dt, tchain=10, titer=1, order=3) couples rigid
#: translation and rotation separately. Supply positive atoms.body_id values.
RigidNVT = _cpp.RigidNVT


def GearPC(dt: float, thermostat: object = None, *, device: str = "cpu"):
    """Fifth-order Gear predictor-corrector on the first-order equations of motion.

    ``cpu::md::GearPC(dt [time], thermostat)`` or, with ``device="cuda"``,
    ``cuda::md::GearPC`` with the same arguments; ``thermostat`` is ``None``
    (adiabatic), a ``GaussThermostat`` or a ``ConfigurationalThermostat``
    (``atomiverse.md.thermostat``). Replaces ``VelocityVerlet``; the
    thermostat is inside the step, so do not add another. The driver (an
    ``MD`` of the same device) borrows the object: ``constraint_drift``,
    ``gauss_multiplier``, ``xi`` and ``configurational_temperature`` read
    its state, on CUDA as of the last returned ``run``. On both devices a
    ``run`` on the frame the previous one returned, unedited, continues the
    Gear history and ``xi``; an edited frame restarts them. The MPI
    launcher cannot carry it.
    """
    native = backend_type(device, "GearPC", "_CudaGearPC")
    return native(dt) if thermostat is None else native(dt, thermostat)


__all__ = [
    "Brownian",
    "GearPC",
    "NVELimit",
    "NoseHooverNH",
    "NvtSllod",
    "ParrinelloRahmanNPT",
    "RigidNVT",
    "VelocityVerlet",
]
