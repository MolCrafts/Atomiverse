"""Long-range electrostatics and Lennard-Jones dispersion.

``PairLJPME(rows, cutoff, alpha, mesh, order=5, mix=LJMix.geometric,
part=LJPart.full, special=(1, 1, 1))`` uses dispersion PPPM without a
charge column. Install it once with a NeighborList in Evaluate or local
MD. Use ``LJPart.real`` or ``LJPart.reciprocal`` to inspect one contribution.
Select the device on the driver, for example
``atv.Evaluate(device="cuda", units="lj")`` or
``atv.md.MD(device="cuda", units="lj", dt=1e-5)``. The same parameters can
be shared across drivers. Keep the mesh and atom types fixed in a
fully periodic cell. During shear or dilation, every perpendicular distance
between opposite faces must stay above twice the cutoff. See the Python
guide for a tilted two-type example.

``EwaldGroupGroup(alpha, cutoff, accuracy=1e-5, *, boundary=True, screening="exact")``
measures the 3D periodic interaction of atoms.group_mask bits 1 and 2.
Use Evaluate.set_observer with a half neighbor list. Read ewald_group_energy
and ewald_group_force (on bit 1 from bit 2) in run units from Frame metadata.

``Ewald2D(alpha, cutoff, accuracy=1e-16, *, device="cpu")`` is the complete Coulomb term
for a neutral orthorhombic slab periodic in xy and open in z. Use it alone
with a matching device and neighbor list in local Evaluate or fixed-cell MD. Preserve
the ``iz`` image counts across runs to track physical heights.

In a periodic cell the Coulomb sum ``sum q_i q_j / r_ij`` converges only
conditionally: ``1/r`` falls off too slowly to truncate at a cutoff. An
*Ewald split* fixes that by writing the sum as two absolutely convergent
pieces — a screened short-range part that does decay fast enough to
truncate, plus a smooth long-range part that converges in a handful of
Fourier components. The splitting parameter ``alpha`` [1/Å] sets where the
boundary between them falls:

``CoulLong(alpha, cutoff, s12=1, s13=1, s14=1)``
    For pairs one, two or three bonds apart inside the cutoff, the real
    term subtracts ``(1 - s) * k * qi * qj / r`` using the corresponding
    weight. The reciprocal term is unchanged.

    Real space — ``erfc(alpha·r) q_i q_j / r`` over the neighbor list
    (``cpu::CoulLong``). ``erfc`` is the
    complementary error function: 1 at ``r = 0``, decaying to 0 as
    ``alpha·r`` grows, so this half is the bare Coulomb interaction with a
    screen that switches it off before the cutoff.

``KSpacePME``
    Reciprocal space — smooth Particle-Mesh Ewald (Essmann et al., *J.
    Chem. Phys.* **103**, 8577 (1995)). Each charge is spread onto nearby
    mesh points with B-spline weights, the mesh is Fourier-transformed,
    multiplied by the *influence function* (the reciprocal-space kernel of
    the smooth term, fixed by the cell, ``alpha`` and ``order`` alone), and
    transformed back — O(N log N) instead of the O(N²) direct sum
    (``cpu::KSpacePME``).

``KSpaceEwald``
    Reciprocal space — the direct Ewald k-space sum (``cpu::KSpaceEwald``)
    with a spherical cutoff set by
    ``accuracy``, conducting boundary. O(N·k) and FFT-free, so it is part
    of every build. For an orthorhombic box periodic only in x and y,
    use ``slab_factor=3.0`` with local Evaluate or MD. A finite factor above
    one pads the reciprocal z period and adds the charged slab correction.
    The neighbor list uses the original box. The read-only ``slab_factor``
    defaults to ``None``. Call ``set_slab_factor(None)`` to restore fully
    periodic 3D for future registrations. Drivers copy the settings when
    you register the evaluator. Only the 3D sum supplies the
    second derivatives the configurational temperature and thermostat need
    (``ConfigurationalTemperature``, ``GearPC`` with
    ``ConfigurationalThermostat``). ``KSpaceEwald.recommend_alpha(cutoff,
    accuracy)`` is a heuristic for ``alpha``.
    In local 3D Evaluate, use ``sim.set_evaluator(method, per_atom=True)``
    to write ``ewald_energy`` (including self and background) and raw
    ``ewald_virial_*`` (xx, yy, zz, xy, xz, yz) in the Frame's energy unit.
    For example, a ``metal`` run on a ``real`` Frame writes site energies and
    extensive virials in kcal/mol. These columns exclude real-space pairs.

``KSpacePPPM``
    The same split with Hockney–Eastwood PPPM and ik
    differentiation. The mesh Green's function is the alias-sum
    G(k), the energy scale is ``coulomb / (2V)``, and the force is the
    Cartesian field ``i·k·V`` gathered with the spreading weights. The MD task wire
    carries the mesh and optional ``charge_threshold`` in run charge units.
    Only sites with ``abs(q) > abs(charge_threshold)`` contribute to the mesh.
    The default ``None`` includes all sites. Pair interactions, self energy and
    the uniform background always use all charges.
    Both staggered grids use the same selection. The task wire and
    accuracy estimator support ordinary PPPM only. For local periodic
    orthorhombic point charges,
    ``staggered=True`` averages two grids displaced by half a step on all
    three axes (orders 3–7). The neutralizing background contributes to
    energy only in this mode. Choose alpha and mesh or spacing explicitly.

Neither half is a Hamiltonian on its own. The driver enforces exactly one
matched real/reciprocal pair at ``build()``, so installing one without the
other raises there rather than running half an electrostatic model, and
both must be given the *same* ``alpha``::

    # Rule of thumb: at alpha·cutoff = 3.5 the screened pair term
    # has fallen to erfc(3.5) ~ 7e-7 of the bare one by the cutoff.
    alpha = 3.5 / cutoff
    sim.set_evaluator(atv.longrange.CoulLong(alpha, cutoff))
    sim.set_evaluator(atv.longrange.KSpacePME(alpha, grid_spacing=0.5, order=6))

``CoulLong`` reads the neighbor list, so the run also needs a
``NeighborList`` built with a cutoff at least as large as the ``CoulLong``
cutoff. Larger ``alpha`` screens the real-space term harder and shifts work
into the reciprocal sum; smaller ``grid_spacing`` [Å] or larger ``order``
makes that reciprocal sum finer and costlier.

Electrostatic styles require a per-atom ``charge`` column [e] on the
``molpy.Frame``. If the column is missing, ``run()`` rejects the frame.
If all atoms are uncharged, supply an explicit column of zeros.
``PairLJPME`` computes dispersion and needs no ``charge`` column.

``CoulLong`` comes with the ``potentials`` module: without it, importing
this module raises ``MissingDomainError`` naming ``ATV_BUILD_POTENTIALS``.
The mesh solvers need an FFT library and are their own module, ``kspace``: on an
extension built without ``ATV_BUILD_KSPACE=ON`` this module still exports
``Ewald2D``, ``CoulLong`` and ``KSpaceEwald``. Asking for a mesh solver or LJ-PME enum
raises ``AttributeError`` naming the flag.
For the cutoff (non-Ewald) Coulomb style see
:data:`atomiverse.potentials.pair.CoulCut`.
"""

from __future__ import annotations

from typing import Any

from atomiverse._binding import (
    _cpp,
    backend_type,
    has_domain,
    missing_domain_message,
    require_domain,
)

require_domain(__name__, "potentials")

#: Real-space Ewald/PME half — ``cpu::CoulLong(alpha [1/Å], cutoff [Å])``.
CoulLong = _cpp.CoulLong

#: Direct reciprocal Ewald half —
#: ``KSpaceEwald(alpha, accuracy=1e-5, *, slab_factor=None)``. Not carried by the MPI
#: task wire.
KSpaceEwald = _cpp.KSpaceEwald
EwaldGroupGroup = _cpp.EwaldGroupGroup
PeriodicFMM = _cpp.PeriodicFMM


def Ewald2D(alpha: float, cutoff: float, accuracy: float = 1e-16, *, device: str = "cpu"):
    """Compute the complete Coulomb term for a neutral orthorhombic slab.

    Use the same device ("cpu" or "cuda") as Evaluate or fixed-cell MD.
    Supply fixed charges and a NeighborList covering cutoff in run lengths.
    The cutoff must be below half each planar period. Alpha is in inverse
    run lengths and accuracy bounds the dimensionless reciprocal tail.
    Keep iz for open z motion and rebuild before the occupied height range
    grows by more than 1 / alpha.
    """
    return backend_type(device, "Ewald2D", "_CudaEwald2D")(alpha, cutoff, accuracy)


__all__ = ["CoulLong", "Ewald2D", "EwaldGroupGroup", "KSpaceEwald", "PeriodicFMM"]
_KSPACE_EXPORTS = ("KSpacePME", "KSpacePPPM", "KSpacePPPMTip4p", "LJMix", "LJPart", "MultilevelSummation", "PairLJPME")

if has_domain("kspace"):
    #: Reciprocal-space Ewald/PME half —
    #: ``cpu::KSpacePME(alpha [1/Å], grid_spacing [Å] = 1.0, order = 6)``.
    KSpacePME = _cpp.KSpacePME
    #: ik PPPM reciprocal half —
    #: ``cpu::KSpacePPPM(alpha [1/Å], grid_spacing [Å] = 1.0, order = 6,
    #: mesh=None, charge_threshold=None, staggered=False)``. Use
    #: ``KSpacePPPM.from_accuracy(frame, accuracy=None, cutoff=None, order=6,
    #: alpha=None, mesh=None, units=None, charge_threshold=None, *,
    #: absolute_force=None, return_estimate=False)`` with a cutoff and either
    #: a relative accuracy or an absolute RMS force target in run units.
    #: The run style defaults to :func:`atomiverse.units.units_style`.
    #: Selection and the optional RMS estimate use all charges, even when
    #: ``charge_threshold`` limits mesh assignment.
    KSpacePPPM = _cpp.KSpacePPPM
    KSpacePPPMTip4p = _cpp.KSpacePPPMTip4p
    MultilevelSummation = _cpp.MultilevelSummation
    LJMix = _cpp.LJMix
    LJPart = _cpp.LJPart
    PairLJPME = _cpp.PairLJPME
    __all__.extend(_KSPACE_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _KSPACE_EXPORTS:
        raise AttributeError(missing_domain_message(f"{__name__}.{name}", "kspace"))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
