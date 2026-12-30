"""Atomiverse: molecular simulation compute backend for molpy.

Everything lives in one module per category::

    import atomiverse as atv

    sim = atv.md.MD(units="real")  # kcal/mol, Å, fs, K, atm
    sim.set_evaluator(atv.potentials.pair.LJCut(0.2381, 3.4, 8.5))  # argon
    sim.set_neighbor(atv.neighbor.NeighborList(8.5, 0.5))
    sim.set_integrator(atv.md.integrator.VelocityVerlet(1.0))
    sim.run(frame, 1000)

    rhf = atv.scf.RHF("6-31G*")
    rhf.calc_forces(frame)  # energy and forces, written to the frame

=====================  =====================================================
Module                 What it holds
=====================  =====================================================
``potentials``         force-field terms: ``pair``, ``bond``, ``angle``,
                       ``dihedral``, ``improper``, many-body, implicit solvent
``longrange``          Ewald and mesh sums, long-range dispersion
``scf``                Gaussian-basis mean field, correlation, excited states
``semiempirical``      NDDO, DFTB and xTB methods, atomic charges
``pw``, ``gpw``        periodic density functional theory
``xc``                 exchange-correlation functionals
``md``                 the MD driver; ``integrator``, ``thermostat``,
                       ``barostat``, constraints, fixes and electrodes
``montecarlo``         Monte Carlo and kinetic Monte Carlo
``minimizer``          geometry and cell optimization
``path``, ``sampling``  reaction paths, replicas, ring polymers, sampling
``bias``               collective variables and bias potentials
``perturbation``       alchemical free-energy work
``vibration``          Hessian, normal modes, phonons
``finite_element``     static finite elements and elastic modes
``multiscale``         elastic meshes coupled to atoms
``neighbor``           the neighbor list
``recorder``           trajectory and thermo output
``forcefield``         force-field files to potentials
=====================  =====================================================

An *evaluator* takes a frame and yields its energy, forces or stress. Every
method has ``calc_energy(frame)``; an electronic one returns its result, for a
self-consistent method ``energy_ha``, ``converged`` and ``iterations``. The ones
with gradients add
``calc_forces(frame)`` and ``calc_stress(frame)``. Force-field terms are
combined by ``Evaluate`` or mounted on a driver with ``set_evaluator``.
Drivers (``MD``, ``Minimize``, ``MC``, ``NEB`` ...) loop, so they ``run``.

State crosses the boundary as a ``molpy.Frame``; results are written back in
place. The backend is a ``device=`` argument, never a namespace. A module that
the installed extension was built without raises ``MissingDomainError`` on
import and ``AttributeError`` as ``atomiverse.<module>``, both naming the
``ATV_BUILD_*`` flag. A wheel without the extension still imports and exposes
``__version__``.
"""

from __future__ import annotations

import importlib

from atomiverse._binding import MissingDomainError, _cpp, missing_domain_message, require_cpp

__version__ = "0.1.0"

_MODULES = frozenset(
    {
        "bias",
        "finite_element",
        "forcefield",
        "gpw",
        "longrange",
        "md",
        "minimizer",
        "montecarlo",
        "multiscale",
        "neighbor",
        "path",
        "perturbation",
        "potentials",
        "pw",
        "recorder",
        "sampling",
        "scf",
        "semiempirical",
        "units",
        "vibration",
        "xc",
    }
)


def __getattr__(name: str) -> object:
    """Load a category on first use, so the package imports without the extension."""
    if name in ("__git_commit__", "__git_dirty__"):
        # The source revision the extension was built from: a 40-hex commit
        # or "unknown", and whether tracked files differed from it (None
        # when unknown). See cmake/AtvSourceStamp.cmake.
        require_cpp()
        return getattr(_cpp, name)
    if name in ("Evaluate", "single_point"):
        require_cpp()
        value = getattr(importlib.import_module("atomiverse.driver"), name)
    elif name in _MODULES:
        require_cpp()
        try:
            value = importlib.import_module(f"atomiverse.{name}")
        except MissingDomainError as exc:
            raise AttributeError(missing_domain_message(f"atomiverse.{name}", exc.module)) from exc
    else:
        raise AttributeError(f"module 'atomiverse' has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_MODULES, "Evaluate", "single_point"})
