"""Geometry minimization — categorical setters matching C++.

Mirrors ``cpu::minimizer::Minimize`` (headers under ``cpu/minimize/``)::

    opt = Minimize()
    opt.set_optimizer(LBFGS(memory=5, alpha0=0.02, max_ls=8))
    opt.add_criterion(ForceConverged(ftol=0.5, …))  # optional
    opt.set_evaluator(PairLJCut(…))
    opt.set_neighbor(NeighborList(…))
    opt.build()
    result = opt.run(frame, max_iter)

Geometry optimization walks the atoms (and optionally the periodic box)
downhill on the potential energy surface until the forces vanish — a
*minimum*, the structure the system would relax into at 0 K. It is not
dynamics: there is no time, no temperature and no velocity, only a sequence of
steps chosen to lower the energy.

Choosing an optimizer
---------------------
Choose one optimizer. For a fixed cell use one of the following.

``SteepestDescent(alpha=0.01, *, device="cuda", max_step=None)``
    Take a mass-weighted step without a line search. ForceConverged uses
    mobile forces and energy change. Displacement checks are unavailable.

``InternalCoordinates(inverse_curvature=0.01, max_step=0.2)``
    Fixed-cell descent using bonds, angles and proper torsions.
    Supply an int32 atoms.fixed column to hold selected sites stationary.

``LBFGS(memory=5, alpha0=0.01, max_ls=10, *, line_search=..., ...)``
    Reconstruct inverse curvature from the last ``memory`` steps. Allow
    ``max_ls`` trials per search. Fixed steps cap each displacement
    component at 0.1 in the run's length unit.
``CG(alpha0=0.01, *, formula=CGFormula.polak_ribiere_plus, line_search=..., ...)``
    Choose Polak–Ribière⁺ or ``CGFormula.fletcher_reeves`` independently
    of the search. CG allows 20 trials per search. Fixed steps are uncapped.
    With locked coordinates, strong Wolfe CG uses the forces along the
    search direction to estimate the line minimum before checking the step.

Both start fresh on each run. Choose ``LineSearchMode.strong_wolfe`` (default),
``LineSearchMode.armijo`` or ``LineSearchMode.fixed``. Searches take
``c1=1e-4``, ``max_step=0.2`` in run lengths and ``min_alpha=1e-8``.
Only strong Wolfe accepts ``c2`` (CG 0.1, LBFGS 0.9). Fixed mode uses
``alpha0`` and accepts no search constants. A failed search restarts
along the force if necessary. Exhaustion stops without convergence.

``FIRE(dt0, dt_max, …)``
    Damped dynamics with no line search — a fictitious unit-mass trajectory
    whose velocity is steered towards the force. Each run starts at rest.
    The per-atom drift cap preserves inertia and the physical velocities
    on the frame stay unchanged. Cheap per step and robust far
    from the minimum. Its defaults assume forces of order 1 in
    the run's force unit (they were tuned for eV/Å; in ``units real`` the
    same physical force is 23× larger in kcal/mol/Å, and ``max_step`` caps
    the move); on a soft system (an argon Lennard-Jones dimer sits at ~10⁻²
    eV/Å) grow the pseudo-time scale — for example ``FIRE(dt0=1.0, dt_max=20.0)``.

Note ``alpha0`` means a step size in length²/energy (Å²/eV in metal,
Å²·mol/kcal in real) for ``LBFGS`` and ``CG``, but a dimensionless
velocity-mixing fraction for ``FIRE``.

The other four move the periodic **box**: ``IsotropicCellRelax`` (one scale
factor, volume only), ``AnisotropicCellRelax`` (three box edges independently,
maskable per axis), ``TriclinicCellRelax`` (full strain, so the cell may
shear) and ``JointIsotropicRelax`` (volume *and* a steepest-descent atom
step).

Criteria: the optimizer never judges itself
-------------------------------------------
Termination is a separate object, and that separation is what makes the
optimizers interchangeable: an optimizer publishes force / displacement /
energy metrics and a *criterion* judges them. ``ForceConverged`` is the
fixed-cell policy (and the build-time default; all available metrics must
meet their tolerances together). A variable-cell run judges ``PressureConverged`` (isotropic
mean) or ``StressConverged`` (selected components) instead, because a cell
relaxer moves the box and can sit at zero force while far from the target
pressure. The slot is plural and verdicts compose by severity, so a joint
atom-plus-cell relaxation can carry both a force and a pressure test.

What a variable-cell run needs (the honest gates)
-------------------------------------------------
A relaxer follows the virial — the configurational stress an evaluator
accumulates while it computes forces, carried on the frame as the ``stress``
entry in Voigt order (xx, yy, zz, xy, xz, yz) and **extensive**, i.e. a
whole-cell energy rather than a stress. Both criteria divide it by the
cell volume and multiply by the style's ``nktv2p``, so targets and tolerances are
pressures in the run's pressure unit (``real`` atm, ``metal`` bar,
positive = compressive). Left at ``None``, ``bulk_mod``, ``ptol`` and
``stol`` are 1, 1e-5 and 1e-4 eV/Å³ expressed in the run's style.

Three details matter when configuring a run:

* **The force source must write that virial.** The classical evaluators
  (``potentials.pair.LJCut``, ``potentials.pair.CoulCut``, ``CoulLong`` + ``KSpacePME``, the bonded
  styles) do, by default. ``AM1`` writes none — it is a molecular
  method with no cell — so it cannot drive a cell step. A mounted ``PW``
  computes its analytic virial whenever the plan reads stress (a cell relaxer
  or a stress/pressure criterion). With zero internal virial, an affine
  cell step leaves the cell unchanged when all selected targets are zero.
  A nonzero applied pressure can still drive strain at zero virial.
* **The first iteration uses the initial virial.** Minimize evaluates the
  starting geometry before any step, even with an iteration budget of zero.
  Each subsequent update uses the virial of the last evaluated geometry.
* **Match the criterion to the algorithm.** Force and displacement metrics
  measure actual atomic forces and motion. A pressure or stress criterion
  reads the virial separately. For joint relaxation both criteria must be
  satisfied when both are installed.

Evaluators, and running under the MPI launcher
----------------------------------------------
On CPU, every force source the MD facade accepts is accepted here — both read one
dispatch table (``atomiverse._dispatch``), exposed on each as
``_EVALUATOR_DISPATCH``. One exception applies only when this interpreter is
hosted by the multi-rank MPI launcher: the configuration is re-sent to the
worker ranks as a task payload each run, and that payload carries
``potentials.pair.LJCut``, the ``NeighborList`` and the cell relaxers, FIRE and the default searches for LBFGS and Polak–Ribière⁺ CG.
Steepest descent, custom searches, Fletcher–Reeves and unsupported evaluators
raise ``RuntimeError`` naming the components.

Configuration is one-shot: the execution plan is compiled exactly once, so
after the first completed :meth:`Minimize.run` every setter and
:meth:`Minimize.on` raises ``RuntimeError``. Running again is still legal and
re-optimizes from the frame's current state.
"""

from __future__ import annotations

from atomiverse._binding import _cpp, backend_type, require_domain
from atomiverse._units import resolve as _resolve_units

require_domain(__name__, "minimize")
from atomiverse._dispatch import EVALUATOR_DISPATCH as _EVALUATOR_DISPATCH  # noqa: F401  (tests compare the facades)
from atomiverse._dispatch import bind_evaluator as _bind_evaluator

_PHASE_MAP: dict[str, object] = {
    "search_direction": _cpp.MinimizePhase.search_direction,
    "line_search": _cpp.MinimizePhase.line_search,
    "force": _cpp.MinimizePhase.force,
    "convergence_check": _cpp.MinimizePhase.convergence_check,
    "end_of_step": _cpp.MinimizePhase.end_of_step,
}

# Optimizer types accepted by set_optimizer. Unconditional: they all live in
# `cpu/minimize/`, which `ATV_BUILD_MINIMIZER` (ON by default) compiles as a
# unit — there is no per-optimizer build flag to probe for.
_OPTIMIZER_TYPES: tuple[type, ...] = (
    _cpp._CpuSteepestDescent,
    _cpp.InternalCoordinates,
    _cpp.ProjectedGradient,
    _cpp.LBFGS,
    _cpp.CG,
    _cpp.FIRE,
    _cpp.IsotropicCellRelax,
    _cpp.AnisotropicCellRelax,
    _cpp.TriclinicCellRelax,
    _cpp.JointIsotropicRelax,
)

if hasattr(_cpp, "EigenvectorFollowing"):
    _OPTIMIZER_TYPES += (_cpp.EigenvectorFollowing,)

# Criterion types accepted by add_criterion, likewise unconditional
# (`cpu/driver/criteria.h` is part of the driver, not of a method domain).
_CRITERION_TYPES: tuple[type, ...] = (
    _cpp.DistanceConverged,
    _cpp.ForceConverged,
    _cpp.PressureConverged,
    _cpp.StressConverged,
)

if hasattr(_cpp, "SaddleConverged"):
    _CRITERION_TYPES += (_cpp.SaddleConverged,)

_PHASE_DISPATCH: dict[type, str] = {
    _cpp.PairLJCut: "add_pair_lj_cut",
    _cpp.NeighborList: "add_neighbor_list",
}


class PhaseBuilder:
    """Fluent builder returned by :meth:`Minimize.on` (escape hatch)."""

    def __init__(self, cpp_builder: object) -> None:
        self._cpp = cpp_builder

    def add(self, component: object, order: int = 0) -> PhaseBuilder:
        method_name = _PHASE_DISPATCH.get(type(component))
        if method_name is None:
            supported = ", ".join(t.__name__ for t in _PHASE_DISPATCH)
            raise TypeError(f"Cannot add {type(component).__name__} to a minimizer phase. Supported: {supported}")
        getattr(self._cpp, method_name)(component, order)
        return self


class Minimize:
    """Geometry-minimization driver for the CPU backend.

    Parameters
    ----------
    convergence : DistanceConverged | ForceConverged | PressureConverged | StressConverged, optional
        Triclinic relaxation and independent orthorhombic targets always
        require stress convergence. Other optimizers default to force
        convergence. All registered requirements must pass together.
    units : str, optional
        Unit style of the run (see :class:`atomiverse.md.MD`);
        default :func:`atomiverse.units.units_style`.
    device : str, optional
        Execution backend: ``"cpu"`` or ``"cuda"``. CUDA currently binds
        harmonic bonds with default searched LBFGS or CG, FIRE, SteepestDescent or fixed-step Fletcher–Reeves
        CG and ForceConverged. AM1, RM1, MNDO and PM3 require SteepestDescent.
        For orthorhombic harmonic bonds, use AnisotropicCellRelax with
        StressConverged. The relax and check masks are independent.
        JointIsotropicRelax scales the displaced atoms and the box together.
        Add PressureConverged and ForceConverged for simultaneous convergence.
        Both cell optimizers require periodic harmonic bonds on CUDA. Combining
        electronic evaluators with CUDA LBFGS, CG, FIRE or either cell optimizer
        raises ValueError in either registration order. For PairLJCut use
        default searched LBFGS or CG and install a NeighborList with set_neighbor.
    """

    def __init__(
        self,
        convergence: object | None = None,
        device: str = "cpu",
        units: str | None = None,
    ) -> None:
        self._device = device
        self._cpp = backend_type(device, "Minimize", "_CudaMinimize")()
        self._cpp.set_units(_resolve_units(units))
        self._built = False
        if convergence is not None:
            self.add_criterion(convergence)

    @property
    def device(self) -> str:
        """Backend of this driver, ``"cpu"`` or ``"cuda"``."""
        return self._device

    def set_units(self, style: str) -> Minimize:
        """Set the unit style of this run (before the first ``run``)."""
        self._cpp.set_units(style)
        # The style's defaults (neighbor skin, …) are applied at build.
        self._built = False
        return self

    @property
    def units_style(self) -> str:
        """Unit style of this run."""
        return self._cpp.units_style

    def set_optimizer(self, component: object) -> Minimize:
        """Install the optimizer (``Minimize::set_optimizer``).

        For a saddle, install an EigenvectorFollowing search with its
        set_evaluator forces and add SaddleConverged(search). Match the
        Frame units and use no additional components.

        Use ``ProjectedGradient`` with ``DistanceConverged`` for fixed-cell
        bond and angle constraints on one CPU rank. The alternatives are ``InternalCoordinates``,
        ``SteepestDescent``, ``LBFGS``, ``CG``, ``FIRE`` and the four
        variable-cell relaxers. Pair a cell relaxer with
        ``PressureConverged`` or ``StressConverged``. For joint relaxation,
        add ``ForceConverged`` to check atomic motion as well.
        On CPU, use keyword ``target=(xx, yy, zz)`` for independent
        orthorhombic pressures or append ``xy, xz, yz`` for triclinic
        strain. None freezes a component. Zero is an active pressure.
        StressConverged(stol=...) follows these pressures and selection.
        A relaxer needs a force source that writes the virial starting
        with the initial geometry.
        """
        if self.device == "cuda":
            if not isinstance(
                component,
                (
                    _cpp.LBFGS,
                    _cpp.CG,
                    _cpp.FIRE,
                    _cpp._CudaSteepestDescent,
                    _cpp.AnisotropicCellRelax,
                    _cpp.JointIsotropicRelax,
                ),
            ):
                raise TypeError(
                    "CUDA Minimize accepts LBFGS, FIRE, SteepestDescent, CG, AnisotropicCellRelax or JointIsotropicRelax"
                )
        elif type(component) not in _OPTIMIZER_TYPES:
            supported = ", ".join(t.__name__ for t in _OPTIMIZER_TYPES)
            raise TypeError(f"set_optimizer does not support {type(component).__name__}. Supported: {supported}")
        self._cpp.set_optimizer(component)
        self._built = False
        return self

    def set_evaluator(self, component: object) -> Minimize:
        """Register an energy/force source (``Driver::set_evaluator``, plural).

        The slot is plural: each call appends another term and the driver sums
        them. On CPU the accepted types are exactly those ``MD.set_evaluator``
        accepts — one shared dispatch table — so a bonded force field, an
        Ewald split, a semiempirical method or plane-wave DFT all drive a
        geometry optimization.

        Local fixed-cell runs with ``QmmmMechanical``, ``QmmmElectrostatic``
        or ``QmmmOniom`` read ``atoms.qm``, ``type_id`` and ``atomic_number``.
        Supply ``charge`` for mechanical and electrostatic embedding and for
        ONIOM with Coulomb interactions. Three-layer ONIOM also requires
        ``qm_intermediate``. The optional int32 ``atoms.fixed`` mask freezes
        selected coordinates independently of the QM region. Fixed atoms
        retain their reaction forces. Cell optimizers and pressure or stress
        criteria raise ``RuntimeError`` at setup because these couplings
        provide no cell virial.

        Electrostatic embedding requires zero classical charge on QM rows
        and a neighbor list covering the LJ and embedding cutoffs. Register
        MM interactions separately.

        Native Gaussian methods and ``DFTB2`` are borrowed and kept alive by
        the driver, with diagnostics on the original object. Their current
        task format supports local runs; launcher use is rejected explicitly.

        Two caveats this dispatch cannot catch for you:

        * ``CoulLong`` and ``KSpacePME`` are the two halves of one Ewald
          split. Register both, with the same ``alpha`` — the driver rejects
          a lone half at :meth:`build`, not here.
        * every Coulomb style reads the per-atom ``charge`` column [e] of the
          frame.
        """
        if (
            type(component) not in (_cpp.BondHarmonic, _cpp.PairLJCut)
            and getattr(component, "device", "cpu") != self.device
        ):
            raise ValueError("Evaluator and driver must use the same device")
        if self.device == "cuda":
            self._cpp.set_evaluator(component)
        else:
            _bind_evaluator(self._cpp, component)
        self._built = False
        return self

    def set_neighbor(self, component: object) -> Minimize:
        """Install the neighbor list (``Driver::set_neighbor``)."""
        if type(component) is not _cpp.NeighborList:
            raise TypeError(f"set_neighbor expects NeighborList, got {type(component).__name__}")
        self._cpp.set_neighbor(component)
        self._built = False
        return self

    def add_criterion(self, criterion: object) -> Minimize:
        """Attach a termination criterion (``Driver::add_criterion``).

        All convergence requirements must pass on the same step. A stop
        request takes precedence even when all requirements pass.
        """
        if self.device == "cuda" and isinstance(criterion, _cpp.DistanceConverged):
            raise TypeError("DistanceConverged requires device='cpu'")
        if type(criterion) not in _CRITERION_TYPES:
            supported = ", ".join(t.__name__ for t in _CRITERION_TYPES)
            raise TypeError(f"add_criterion does not support {type(criterion).__name__}. Supported: {supported}")
        self._cpp.add_criterion(criterion)
        self._built = False
        return self

    def on(self, phase: str) -> PhaseBuilder:
        """Escape hatch for explicit phase binding.

        Raises ``RuntimeError`` once :meth:`run` has completed: ``on`` is the
        registration entry point, so the refusal lands here rather than at
        ``PhaseBuilder.add``.
        """
        if self.device == "cuda":
            raise ValueError("CUDA Python on is not implemented for this molecular slice")
        cpp_phase = _PHASE_MAP.get(phase)
        if cpp_phase is None:
            valid = ", ".join(f'"{p}"' for p in _PHASE_MAP)
            raise ValueError(f"Unknown minimizer phase {phase!r}. Valid: {valid}")
        # The handle owns the already-run guard and is asked FIRST: a refused
        # registration must leave this object's build state untouched.
        cpp_builder = self._cpp.on(cpp_phase)
        self._built = False
        return PhaseBuilder(cpp_builder)

    def build(self) -> None:
        """Compile the execution plan (called automatically by ``run``)."""
        self._cpp.build()
        self._built = True

    def run(self, frame: object, max_iter: int) -> object:
        """Optimize ``frame`` for at most ``max_iter`` iterations.

        Returns a :class:`MinimizeResult` with loop-control metadata.
        Geometry / energy / forces — and, for a variable-cell run, the box and
        the ``stress`` metadata entry — are written back into *frame*.

        For local fixed-cell CG, L-BFGS, FIRE or steepest descent, supply
        a fixed_axes block with scalar int32 tag, fixed_x, fixed_y and fixed_z.
        Each unique atoms.tag may appear once. A 1 locks the component and
        a 0 leaves atoms.fixed in effect. Forces include locked components,
        while convergence uses only free components. Match Frame and run
        units and use an orthorhombic box for partial locks with a neighbor
        list or steepest descent.

        The plan is compiled on the FIRST call only. A completed run freezes
        the configuration (every setter refuses afterwards), so calling ``run``
        again re-runs that same compiled plan from the frame's current state.

        Under the MPI launcher this raises ``RuntimeError`` when the
        configuration names a component the task payload cannot carry; the
        message names the components. See the module docstring.
        """
        try:
            if not self._built:
                self.build()
            return self._cpp.run(frame, max_iter)
        except Exception:
            if self.device == "cuda":
                self._cpp._invalidate_results()
            raise

    def __repr__(self) -> str:
        state = "built" if self._built else "not built"
        return f"Minimize({state})"


def SteepestDescent(alpha: float = 0.01, *, device: str = "cuda", max_step: float | None = None):
    """Move each mobile atom by alpha times its acceleration, even uphill.

    Alpha is positive in squared run time units. For local runs,
    max_step optionally bounds each displacement norm in run length units.
    Supply positive mobile masses and optionally scalar int32 atoms.fixed
    (1 for an anchor, 0 for a mobile atom) on a single rank. Select
    device="cpu" for fixed_axes. Partially mobile atoms need positive
    finite masses. The cap applies to the free part of the displacement.
    """
    native = backend_type(device, "_CpuSteepestDescent", "_CudaSteepestDescent")
    return native(alpha, max_step)


ProjectedGradient = _cpp.ProjectedGradient
DistanceConverged = _cpp.DistanceConverged
InternalCoordinates = _cpp.InternalCoordinates
LBFGS = _cpp.LBFGS
CG = _cpp.CG
CGFormula = _cpp.CGFormula
LineSearchMode = _cpp.LineSearchMode
FIRE = _cpp.FIRE
IsotropicCellRelax = _cpp.IsotropicCellRelax
AnisotropicCellRelax = _cpp.AnisotropicCellRelax
TriclinicCellRelax = _cpp.TriclinicCellRelax
JointIsotropicRelax = _cpp.JointIsotropicRelax
ForceConverged = _cpp.ForceConverged
PressureConverged = _cpp.PressureConverged
StressConverged = _cpp.StressConverged
MinimizeResult = _cpp.MinimizeResult


class BasinHopping(_cpp.BasinHopping):
    """Sample relaxed minima with a configured fixed-cell CPU Minimize.

    The local minimizer must supply both energy and forces, even for zero hops.
    Each run restarts the seed. Displace each coordinate uniformly within
    ±displacement (run length units) and quench for at most max_iter steps.
    Temperature uses run units (K in metal). The initial quench must converge.
    A failed trial quench counts as a rejection with zero probability.

    run(frame, hops) returns the accepted count and writes the best minimum.
    Read current_energy and best_energy in run units, attempts, accepted,
    last_probability and last_accepted after the run.
    """

    def __init__(
        self,
        local: Minimize,
        temperature: float,
        displacement: float,
        seed: int,
        max_iter: int,
    ) -> None:
        if not isinstance(local, Minimize) or local.device != "cpu":
            raise TypeError("BasinHopping requires a CPU Minimize")
        super().__init__(local._cpp, temperature, displacement, seed, max_iter)


__all__ = [
    "CG",
    "FIRE",
    "LBFGS",
    "AnisotropicCellRelax",
    "BasinHopping",
    "CGFormula",
    "DistanceConverged",
    "ForceConverged",
    "InternalCoordinates",
    "IsotropicCellRelax",
    "JointIsotropicRelax",
    "LineSearchMode",
    "Minimize",
    "MinimizeResult",
    "PhaseBuilder",
    "PressureConverged",
    "ProjectedGradient",
    "SteepestDescent",
    "StressConverged",
    "TriclinicCellRelax",
]

if hasattr(_cpp, "MinimaHopping"):

    class MinimaHopping(_cpp.MinimaHopping):
        """Search isolated systems by NVE escapes and fixed-cell quenches.

        Use run(frame, attempts, directions=None) to write the best accepted
        minimum and return the accepted count. Supply one velocity Frame per
        attempt in unchanged tag order or omit directions for seeded draws.
        Omit the box for isolated clusters, including those using NeighborList.
        Time, energy and distance parameters use the local minimizer's units.
        """

        def __init__(
            self,
            local: Minimize,
            timestep: float,
            escape_energy: float,
            threshold: float,
            mdmin: int = 1,
            max_md_steps: int = 10000,
            max_iter: int = 500,
            seed: int = 0,
            beta1: float = 1.1,
            beta2: float = 1.1,
            beta3: float = 1 / 1.1,
            alpha1: float = 0.98,
            alpha2: float = 1 / 0.98,
            energy_tol: float = 1e-8,
            distance_tol: float = 1e-5,
        ) -> None:
            if not isinstance(local, Minimize) or local.device != "cpu":
                raise TypeError("MinimaHopping requires a CPU Minimize")
            super().__init__(
                local._cpp,
                timestep,
                escape_energy,
                threshold,
                mdmin,
                max_md_steps,
                max_iter,
                seed,
                beta1,
                beta2,
                beta3,
                alpha1,
                alpha2,
                energy_tol,
                distance_tol,
            )

    __all__.append("MinimaHopping")
