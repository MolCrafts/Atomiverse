"""Semiempirical electronic structure with native CPU/CUDA method selection.

**Semiempirical** means a quantum-mechanical model of the valence electrons in
which the expensive electron-electron integrals are mostly dropped and the
survivors replaced by numbers fitted once per chemical element. The
approximation that does the dropping is NDDO — *neglect of diatomic
differential overlap* — and AM1, *Austin Model 1*, is one parameterization of
it. The result costs far less than a Gaussian-basis Hartree-Fock solve and far
more than a classical force field, and it is only as good as its fit.

For isolated H/B/C/N/O/F/Si/P/S/Cl/Br/I molecules, ``IPEA()`` defaults to a neutral
singlet at 300 K. Enable ``set_compute_vip(True)`` and ``set_compute_vea(True)``
for vertical ionization and signed electron affinity at fixed geometry.
The energy, charges, forces and SCC diagnostics still describe the parent.
Its ``last_orbital_energies()`` and ``last_homo_lumo_gap()`` use eV in every
Frame. ``last_occupations()`` gives electrons per spatial orbital, summed
over both spins. Both arrays are independent copies.
For vibrational modes, pass the method to
``Hessian.set_evaluator``. The driver returns the Cartesian Hessian in eV/Å² and projected modes in cm⁻¹.

For vertical singlet sticks of an isolated neutral closed-shell H/C/N/O molecule,
use ``StdaXtb(frame, energy_cutoff_ev=18.0).solve(3)``. This reads the geometry
once and returns energies in eV and dimensionless oscillator strengths.

For energy evaluators, ``calc_energy(frame)`` writes the energy and the
atom charges and leaves force columns alone; ``single_point(frame, method)`` is
the same call. It returns the total energy [Hartree], ``converged`` and ``iterations``:
an ``EnergyResult``, which for the NDDO methods also has the terms of ``AM1Result``.
``calc_forces(frame)`` also writes the forces and returns them as an
(N, 3) array. ``last_energy()``, ``last_charges()`` and the further ``last_*()``
methods read the last evaluation back, with total energy in Frame units.
Mounted with ``set_evaluator`` on a driver, a method computes forces when the
driver needs them: ``MD.set_evaluator`` gives semiempirical Born-Oppenheimer
molecular dynamics (the electrons re-converged at every geometry the nuclei
reach). CPU AM1/RM1 forces use three-direction analytic
Cartesian derivatives of the pair integrals and core repulsion, contracted
with the converged density. The model parameters are unchanged. Electronic
stationarity is required: both density and energy tolerances must be met.
The vibrational Hessian remains a finite difference of forces. Canonical deep paths:
``atomiverse.semiempirical.AM1`` / ``AM1Result`` and corresponding RM1,
MNDO and PM3 constructors/results; the top-level names are identity exports.

Example::

    import atomiverse as atv

    am1 = atv.semiempirical.AM1(charge=0)
    am1.calc_energy(frame)                   # energy [eV] + charges [e] on frame
    am1.last_heat_of_formation()     # [eV] here, as last_energy()
    f = am1.calc_forces(frame)            # (N, 3) forces [eV/Å], also on fx/fy/fz

BOMD (Born-Oppenheimer molecular dynamics) is the same method in the MD
evaluator slot. The frame needs a per-atom ``mass`` column [amu] here, which a
single point does not::

    sim = atv.md.MD(units="metal")                       # Å, eV, ps, g/mol, K
    sim.set_integrator(atv.md.integrator.VelocityVerlet(0.00025))   # [ps] (0.25 fs)
    sim.set_observer(atv.md.InitVelocity(300.0, 42))     # [K], RNG seed
    sim.set_evaluator(atv.semiempirical.AM1())
    sim.run(frame, 100)

Drivers borrow the method and keep its Python owner alive. Results remain
on the original object.
Use ``device="cuda"`` for the supported native CUDA molecular subset.
"""

from atomiverse._binding import _cpp, require_domain
from atomiverse._binding import backend_type as backend_type

require_domain(__name__, "am1")

from . import _charges, _dftb, _dftb_parameters, _nddo, _solvation, _xtb  # noqa: E402
from ._charges import *  # noqa: E402, F403
from ._dftb import *  # noqa: E402, F403
from ._dftb_parameters import *  # noqa: E402, F403
from ._nddo import *  # noqa: E402, F403
from ._solvation import *  # noqa: E402, F403
from ._xtb import *  # noqa: E402, F403

#: What ``calc_energy(frame)`` of the DFTB and xTB methods returns.
EnergyResult = _cpp.EnergyResult

__all__ = [name for group in (_charges, _dftb, _dftb_parameters, _nddo, _solvation, _xtb) for name in group.__all__]
__all__.append("EnergyResult")
__all__.sort(key=lambda name: (not name.isupper(), name))

if hasattr(_cpp, "QmmmOniom"):
    QmmmOniom = _cpp.QmmmOniom
    __all__.append("QmmmOniom")
