"""Thermostats (mirrors ``cpu/dynamics/`` thermostat components).

Canonical deep path: ``atomiverse.md.thermostat.NoseHoover``; the top-level
convenience name ``atomiverse.md.thermostat.NoseHoover`` is the same class.

Install via ``MD.set_thermostat(NoseHoover(T, tau_T, dt))``.
"""

from atomiverse._binding import _cpp

#: Nose-Hoover thermostat —
#: ``cpu::md::NoseHoover(T_target [temperature], tau_T [time], dt [time])``.
NoseHoover = _cpp.NoseHoover

#: Langevin thermostat —
#: ``cpu::md::FixLangevin(T_start [temperature], T_stop [temperature], damp [time], dt [time], seed)``.
Langevin = _cpp.Langevin

#: Bussi canonical-sampling velocity rescale on CPU and CUDA —
#: ``CSVR(T_start [temperature], tau [time], dt [time], seed, types=[],
#: bias="none")``. ``types`` lists the force-field types (molpy
#: ``atoms.type_id``) of the thermostatted group (empty: every atom);
#: ``bias="com"`` removes the group's centre-of-mass velocity before
#: measuring and rescaling. Several may be
#: set on one driver.
CSVR = _cpp.CSVR

#: Gauss least-constraint kinetic thermostat for ``GearPC`` —
#: ``GaussThermostat(kind, temperature [temperature], axis=0)`` with ``kind``
#: ``"kinetic"`` (barycentric), ``"flow"`` (species flow along ``axis``
#: excluded) or ``"transverse"`` (``axis`` excluded). Pass it to
#: ``GearPC(dt, thermostat)``, not to ``MD.set_thermostat``.
GaussThermostat = _cpp.GaussThermostat

#: Configurational Nose-Hoover thermostat for ``GearPC`` (Braga & Travis,
#: J. Chem. Phys. 123, 134101 (2005)) —
#: ``ConfigurationalThermostat(temperature [temperature], Q
#: [energy^3 time^2/length^4])``. Pass it to ``GearPC(dt, thermostat)``.
ConfigurationalThermostat = _cpp.ConfigurationalThermostat

#: Weak coupling to one temperature or a linear ramp.
Berendsen = _cpp.Berendsen

#: Deterministic whole-system temperature correction on completed steps.
TempRescale = _cpp.TempRescale

__all__ = [
    "CSVR",
    "Berendsen",
    "ConfigurationalThermostat",
    "GaussThermostat",
    "Langevin",
    "NoseHoover",
    "TempRescale",
]
