"""Atomiverse: molecular simulation compute backend for molpy.

Atomiverse binds drivers and components only — it does not bind a Frame
data type. Simulation state crosses the boundary as a ``molpy.Frame``;
each driver ``run()`` borrows it and writes results back in place. Global
results use the exact typed ``molpy.Frame.meta`` contract.

Namespaces
----------
The DEEP paths are canonical — they mirror the C++ backend layout. The
top level re-exports the same objects under LAMMPS-style compound names
as a convenience (identity, not copies:
``atomiverse.PairLJCut is atomiverse.potentials.pair.LJCut``).

<one row per name of _exports.py>

``RHF`` / ``UHF`` / ``RKS`` / ``UKS`` are the four Gaussian-basis SCF
(self-consistent field) methods — restricted / unrestricted Hartree-Fock and
Kohn-Sham DFT; ``help(atomiverse.scf)`` explains the naming and the units.

``MC`` is the shared Monte Carlo driver. ``NptMC`` and ``GCMC`` configure it:
canonical NVT (fixed particle number N, volume V, temperature T),
isothermal-isobaric NPT (fixed N, pressure P, T — the volume is sampled)
and grand-canonical muVT (fixed chemical potential mu, V, T — the particle
number is sampled). Monte Carlo samples configurations by proposing a
random trial move and accepting or rejecting it, instead of integrating
equations of motion, so a sampler takes a *mover* (``TranslateMove``,
``VolumeMove``, ``InsertDeleteMove``, or a weighted ``MoveSelector`` mix)
where MD takes an integrator, and never produces forces.
``help(atomiverse.montecarlo)`` gives the acceptance rules and the units.
The driver, movers and kinetic event model run on the CPU.
An extension built without ``mc`` raises ``AttributeError`` naming the flag
for them, like the compile-optional rows below.

``Hessian`` / ``HessianResult`` are the harmonic vibrational analysis: the
central finite-difference Hessian over any registered force source, plus the
normal modes and the rigid-rotor/harmonic-oscillator (RRHO) thermochemistry
it diagonalizes into. Translations and rotations are projected out, so
``frequencies`` holds exactly ``3N-6`` entries (``3N-5`` when linear, none
at all for a lone atom) in cm⁻¹, and the thermochemistry is reported in
Hartree relative to an electronic energy of zero.
For crystals, ``Phonon.run(unit)`` returns the unprojected supercell
spectrum and force constants in a ``PhononResult``. Reuse them with
``PhononDispersion.compute(result, unit)`` to obtain a
``PhononDispersionResult`` along a fractional reciprocal path.
``help(atomiverse.vibration)`` gives the frame contract (masses come from
the ``atomic_number`` column, Z = 1..18), the rotational symmetry number you
must supply yourself, and the units. Like Monte Carlo it is CPU-only and takes
no ``device=``.

``StaticProblem`` solves a static finite-element problem on a mesh held by a
``molpy.Frame``. It is assembled from an element, a weak
form and a linear solver; ``help(atomiverse.finite_element)`` gives the parts
and the mesh columns. In an ``MD`` run, ``ElasticSolid`` moves such a mesh and
``ContinuumTie`` ties atoms to it; see ``help(atomiverse.multiscale)``.

``LBFGS`` / ``CG`` / ``FIRE`` are the three fixed-cell geometry optimizers
and ``IsotropicCellRelax`` / ``AnisotropicCellRelax`` /
``TriclinicCellRelax`` / ``JointIsotropicRelax`` the four variable-cell
relaxers — they move the periodic *box* (isotropically, per axis, with shear,
or jointly with the atoms) towards a target pressure. The optimizer slot is
singular, so these seven are alternatives. Termination is a separate,
composable object: an optimizer publishes metrics and a criterion judges them,
which is ``ForceConverged`` for a fixed cell and ``PressureConverged`` /
``StressConverged`` for a variable one. A relaxer additionally needs a force
source that writes the cell virial, which the classical evaluators do and the
electronic-structure ones bound here do not; ``help(atomiverse.minimizer)``
gives that gate, the pairing rules and the units.

The real-space force-field catalogue is the ``set_evaluator`` slot's menu,
and the slot is plural: a full force field is several calls. Pair styles are
``PairLJCut`` (Lennard-Jones), ``PairMorse`` (a bonded-pair well),
``PairBuck`` / ``PairBorn`` (Born-Mayer repulsion, the latter as a per-type
Fumi-Tosi table with a +D/r⁸ core), ``PairYukawa`` (screened, chargeless),
``PairWCA`` (purely repulsive, cutoff derived from σ) and ``PairDpd``
(dissipative particle dynamics — a thermostat as well as a potential, so it
replaces rather than joins one). Bonded styles are ``BondHarmonic`` /
``BondFene``, ``AngleHarmonic`` / ``AngleCosine`` / ``AngleCosineSquared``,
``DihedralMultiHarmonic`` /
``DihedralCharmm`` / ``DihedralFourier`` and ``ImproperHarmonic`` /
``ImproperCvff``, each reading the matching
topology block of the frame and indexing its parameters by that block's
type. Supply a ``NeighborList`` covering the longest pair cutoff. Morse,
Buckingham, Yukawa and WCA can also walk all owned pairs on one CPU rank
when a covering list is absent. Bonded styles walk topology tuples.
``PairBorn``'s type keys are FORCE-FIELD TYPES — the frame's
``atoms.type_id`` column, not ``atomic_number`` (the species). And
``PairDpd`` thermostats as well as
interacts, so it *replaces* ``NoseHoover`` / ``Langevin`` / ``CSVR`` instead
of joining them. All of them are unconditional — a real-space style has no
build flag of its own — and ``help(atomiverse.potentials)`` gives the deep
spellings and the units.

Every compute name belongs to one product module (``md``, ``minimize``,
``mc``, ``vib``, ``fem``, ``am1``, ``hf``, ``gpw``, ``pw``, ``kspace``,
``potentials``). On an extension built without that module, importing the
deep module raises ``MissingDomainError`` (an ``ImportError``) and the
top-level name raises ``AttributeError``, both naming the ``ATV_BUILD_*`` flag to turn on.

``__all__`` is the subset of the public names that the installed extension
actually carries: a native wheel holds only the modules it was configured
with, and ``from atomiverse import *`` must work on every such build.

Drivers use the same **categorical setters** as C++ (not phase-only
``add`` as the primary path)::

    sim = av.MD(units="real")  # LAMMPS units: kcal/mol, Å, fs, K, atm
    sim.set_evaluator(av.PairLJCut(0.2381, 3.4, 8.5))  # argon
    sim.set_neighbor(av.NeighborList(8.5, 0.5))
    sim.set_integrator(av.VelocityVerlet(1.0))
    sim.set_thermo(200)
    sim.build()
    sim.run(frame, 1000)

Backend selection is a ``device=`` constructor parameter (PyTorch-style),
never a namespace axis: ``MD(device="cpu")`` today; ``"cuda"`` raises
``ValueError`` until the CUDA bindings land.

A pure-Python wheel (no ``_atomiverse`` extension) still imports and
exposes ``__version__``; compute names raise an install-oriented
``ImportError`` pointing at ``python -m atomiverse config/compile/install``.
"""

from __future__ import annotations

from typing import Any

from atomiverse._binding import (
    MissingDomainError,
    _cpp,
    extension_available,
    has_domain,
    missing_domain_message,
    require_cpp,
)
from atomiverse._exports import COMPUTE_EXPORTS as _COMPUTE_EXPORTS

__version__ = "0.1.0"

# Top-level compute re-exports. Resolved lazily via PEP 562 so the package
# imports without the extension, and so submodules are not pulled in at
# import time (avoids stale editable maps and circular loads). The names are
# the lines of `_exports.py`; everything below is derived from them.

# The deep modules themselves (`atomiverse.md`, `atomiverse.potentials`, ...),
# resolved lazily like the names above, so `atomiverse.md.MD` needs no explicit
# `import atomiverse.md`: every module a compute name lives in, and the
# force-field compiler, which exports no top-level name.
_DEEP_MODULES: frozenset[str] = frozenset(
    {entry[0].split(".")[1] for entry in _COMPUTE_EXPORTS.values()} | {"forcefield"}
)

# Names whose product module is not the one their deep module needs: the
# reciprocal solver lives in `longrange` (a `potentials` module) but is built
# by `kspace`, which pulls `potentials` in.
_NAME_DOMAINS: dict[str, str] = {
    name: row[3] for name, row in _COMPUTE_EXPORTS.items() if len(row) > 3
}

# The public top-level names: every export but the few reachable by attribute
# only. `__all__` is the subset the installed extension carries, computed on
# first access in `__getattr__`.
_PUBLIC: tuple[str, ...] = tuple(
    name
    for name in _COMPUTE_EXPORTS
    if name
    not in {
        "GthPseudopotential",
        "KSpacePME",
        "KSpacePPPM",
        "MrecRecorder",
        "NormConservingPotential",
        "PW",
        "PWResult",
        "UpfPseudopotential",
    }
)


def _name_table() -> str:
    """The table of ``help(atomiverse)``: deep path, top-level name, C++ symbol."""
    head = ("Canonical deep path", "Top-level re-export", "C++ symbol")
    rows = [
        (f"``{row[0].removeprefix('atomiverse.')}.{row[1]}``", f"``{name}``", f"``{row[2]}``")
        for name, row in _COMPUTE_EXPORTS.items()
    ]
    widths = [max(map(len, column)) for column in zip(head, *rows)]
    rule = tuple("=" * width for width in widths)
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
        for row in (rule, head, rule, *rows, rule)
    )


if __doc__:  # None under ``python -OO``
    __doc__ = __doc__.replace("<one row per name of _exports.py>", _name_table())
del _name_table


def _carried(name: str) -> bool:
    try:
        __getattr__(name)
    except (AttributeError, ImportError):
        return False
    return True


def __getattr__(name: str) -> Any:
    if name == "__all__":
        # Without the extension every name raises the install hint, which is
        # what a star import should surface; with it, keep what resolves.
        if not extension_available():
            return list(_PUBLIC)
        names = [n for n in _PUBLIC if _carried(n)]
        globals()["__all__"] = names
        return names
    if name in ("__git_commit__", "__git_dirty__"):
        # The source revision the extension was built from: a 40-hex commit
        # or "unknown", and whether tracked files differed from it (None
        # when unknown). See cmake/AtvSourceStamp.cmake.
        require_cpp()
        return getattr(_cpp, name)
    attr: str | None
    if name in _DEEP_MODULES:
        mod_name, attr = f"{__name__}.{name}", None
    elif name in _COMPUTE_EXPORTS:
        mod_name, attr = _COMPUTE_EXPORTS[name][:2]
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # Extension must be present before any compute symbol resolves.
    require_cpp()
    domain = _NAME_DOMAINS.get(name)
    if domain is not None and not has_domain(domain):
        raise AttributeError(missing_domain_message(f"{__name__}.{name}", domain))
    import importlib

    try:
        mod = importlib.import_module(mod_name)
    except MissingDomainError as exc:
        # A name this build does not carry is a missing attribute, which is
        # what `hasattr` and `__all__` rely on; the message names the flag.
        raise AttributeError(
            missing_domain_message(f"{__name__}.{name}", exc.module)
        ) from exc
    value = mod if attr is None else getattr(mod, attr)
    globals()[name] = value  # cache
    return value


def __dir__() -> list[str]:
    names = [*globals(), *_COMPUTE_EXPORTS, *_DEEP_MODULES]
    return sorted(set(names))
