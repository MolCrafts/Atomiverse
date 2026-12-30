"""Monte Carlo samplers (mirrors the ``cpu/montecarlo/`` backend dir).

What these samplers do
----------------------
Molecular dynamics moves atoms by integrating Newton's equations. Monte
Carlo proposes configurations by a random walk. Acceptance uses energies.
The walk is a *Markov chain* — each configuration
is proposed from the previous one and from nothing else — and one step of
it is called a **trial**:

1. a *mover* proposes a small random change (displace one atom, rescale
   the cell, insert or delete one atom),
2. the registered energy sources score the whole changed configuration,
3. the proposal is **accepted** (kept) or **rejected** (undone).

For a symmetric NVT proposal, Metropolis acceptance is
``min(1, exp(-dE / (k_B T)))``, where ``dE`` is the trial energy minus the
last accepted energy, ``k_B`` is the Boltzmann constant and ``T`` is the
temperature. Asymmetric proposals also need the reverse to forward
proposal probability ratio. Equilibrium averages include the repeated
state after a rejected trial.

For a density of states at fixed volume and population, call
``MC(seed=...).set_wang_landau(lower, upper, bins, min_log_growth=1)``
before the first run. Every bin in the half-open energy window must be
reachable. Read ``wang_landau_log_dos`` for relative log densities and
``wang_landau_histogram`` for stage visits. Once ``wang_landau_complete``
is true, subsequent trials sample at fixed weights.

An *ensemble* is the set of macroscopic quantities held fixed. Configure
``MC(seed=...)`` with ``set_nvt(T)``, ``set_npt(T, P)``, ``set_semigrand(T, delta_mu)`` or
``set_gcmc(T, mu, m)``. The following constructors configure the same driver:

===========================  =================================================
``MC(T, seed)``              canonical NVT — fixed N, V, T
``NptMC(T, P, seed)``        isothermal-isobaric — fixed N, P, T; V sampled
``GCMC(T, mu, m, seed)``     grand-canonical muVT — fixed mu, V, T; N sampled
``TranslateMove(delta)``     displace one random atom in [-delta, delta]^3
``TransmutationMove(a,b)``   flip one force-field label at fixed N and V
``VolumeMove(dv_max)``       isotropic volume change (NPT)
``InsertDeleteMove(t,z,m)``  insert / delete one atom: type t, species z
``MoveSelector()``           weighted mix — fires exactly ONE child per trial
===========================  =================================================

Use ``RigidTranslateMove(delta)`` to translate a uniformly selected bonded
molecule in run length units, or ``RigidRotateMove(max_angle)`` to rotate
one about its mass center (radians). Both use minimum-image bonds and
leave isolated sites fixed. Rotation requires positive masses.

**NVT** holds the particle number N, the cell volume V and the temperature
T fixed — the plain canonical ensemble. **NPT** holds N, the external
pressure P and T fixed and samples V instead, so the cell settles at the
size where the system's own pressure matches P (the ensemble to use for a
density at a given pressure). **muVT** holds the chemical potential mu, V
and T fixed and samples N, treating the cell as being in contact with an
infinite particle reservoir at that mu — the ensemble for adsorption and
vapour problems, where the average population is the answer.

For two periodic boxes at fixed volumes use ``Gibbs(T, seed, units=...)``.
To exchange volume, also pass ``dv_max`` (positive half-width in length cubed)
and ``volume_probability`` in (0, 1]. Use 1 to fix both particle counts.
Register a neighbor list and LJCut for each box (0 and 1). Continue with
``a, b = chain.run(a, b, n_trials)``. The returned copies carry the accepted
energies and forces. The inputs remain unchanged.

Access movers as ``atv.montecarlo.<Name>`` after ``import atomiverse as atv``.
They exist on an extension built
with the ``mc`` module (``ATV_BUILD_MC=ON``). On one built without it,
importing this module raises ``MissingDomainError`` (an ``ImportError``)
naming the flag, and ``atomiverse.montecarlo.MC`` raises ``AttributeError`` with the
same message.

The equilibrium ``MC`` constructors run on the CPU and take no ``device``
argument. For kinetic Monte Carlo on CUDA, use ``KMC(device="cuda")``
with fixed ``StateTransitions`` and ``LinearEventSelector``. The ``Widom``
estimator also accepts ``device="cuda"``.

Units
-----
Equilibrium MC uses the selected ``units_style`` for temperature,
pressure, chemical potential, mass, displacement, volume and energy.
The ``units=`` argument selects the style, with the default taken from
``atomiverse.units.units_style()`` (initially reduced ``lj``). For example,
``metal`` uses K, bar, eV, g/mol and Å. Pressure is positive in compression.
Chemical potential
includes the ideal part. Kinetic rates and the KMC clock use ps-based
units regardless of the Frame unit style.

Shape
-----
Categorical setters as in MD — ``set_evaluator`` (plural: energy sources
are summed), ``set_neighbor`` and the MC-only ``set_mover`` (singular) —
and the frame is still the only I/O currency. That is the whole handle
surface: there is no ``set_thermostat`` / ``set_thermo`` / ``set_record``
and no explicit ``build()``; the first ``run()`` compiles the plan::

    import atomiverse as atv

    sim = atv.montecarlo.MC(300.0, seed=42)
    sim.set_units("metal")
    sim.set_evaluator(atv.potentials.pair.LJCut(0.0104, 3.4, 8.5))
    sim.set_neighbor(atv.neighbor.NeighborList(8.5, 1.0))
    sim.set_mover(atv.montecarlo.TranslateMove(0.3))
    sim.run(frame, 100_000)
    print(sim.acceptance_ratio(), sim.current_energy())

``set_neighbor`` takes the ordinary ``NeighborList(cutoff, skin)``, but
builds it in the MC-correct form (``every=1, delay=0, check=yes``, the
defaults MD uses too): an accepted trial move can cross the skin at
any trial, so the rebuild check must never be deferred.

Two sizing rules are the caller's, not the engine's: the neighbor cutoff
must be at least the pair potential's cutoff, and ``cutoff + skin`` must
stay below half the shortest box edge, because pair distances are taken
under the minimum-image convention (each pair is seen only through its
nearest periodic copy). Under ``NptMC`` that has to hold at the smallest
volume the chain visits, not only at the starting cell. Neither is
checked.

Acceptance rules
----------------
Common notation: ``dE`` in run energy units is the trial energy minus the
last accepted energy, ``beta = 1/(k_B T)``, ``N`` the particle
count, ``V`` the cell volume and ``V'`` the trial volume.

* NVT displacement — ``min(1, exp(-beta dE))``.
* Semigrand transmutation — ``min(1, exp(-beta (dE - s delta_mu)))``,
  where ``delta_mu = mu_B - mu_A`` and s is +1 for A to B or -1 for B to A.
  Register the move directly with equal-mass A and B sites, an unbonded
  frame, a neighbor list and LJCut without tails. Other types are spectators.
* NPT volume move —
  ``min(1, exp(-beta [dE + P (V' - V) - N k_B T ln(V'/V)]))``. The middle
  term is the work done against the external pressure P converted to energy per volume; the last
  one credits the free volume the N atoms gain, and it is what pairs with
  drawing the trial volume uniformly in V (``VolumeMove``) rather than in
  ln V.
* muVT insertion, N -> N+1 —
  ``min(1, V / (Lambda^3 (N+1)) * exp(beta (mu - dE)))``.
* muVT deletion, N -> N-1 —
  ``min(1, Lambda^3 N / V * exp(-beta (mu + dE)))``.

In the muVT formulas N counts guests alone. For M total atoms before
the move, the mover corrects the uniform all-atom reference by adding
``log((M+1)/(N+1))`` for insertion or ``log(N/M)`` for deletion to the
log acceptance ratio. Both vanish for a pure gas. Custom C++
movers must set ``Transaction::log_proposal_ratio`` for every nonempty
trial. It adds the log reverse/forward proposal ratio and any change of
measure omitted from the reference acceptance factor.

The reference formulas are from Frenkel & Smit, *Understanding Molecular Simulation* (2nd ed.
2002) §5.4 and §5.6.1, and they are the rules the C++ policies implement
in ``include/atomiverse/cpu/montecarlo/npt_mc.h`` and ``gcmc.h``.

Chemical potential and the thermal wavelength
---------------------------------------------
``mu`` [run energy units] passed to ``GCMC`` is the **total** chemical potential — the
ideal-gas part included, not the excess part alone. It enters the two muVT
rules only through the *activity* z, defined by the following equations::

    z = exp(beta mu) / Lambda**3        [inverse volume]
    Lambda = h / sqrt(2 pi m k_B T mvv2e)  [length]

``Lambda`` is the thermal de Broglie wavelength, the quantum length scale
of a free particle of mass m at temperature T. The run style sets the
kinetic energy conversion mvv2e. The factor 1/Lambda³ gives z its units
of inverse volume. For an ideal gas z *is* the number
density, so ``mu = k_B T ln(z Lambda**3)`` converts a target density into
the argument to pass. This is the convention of Frenkel & Smit eq. (5.6.9).

Because ``GCMC(T, mu, m, seed)`` builds ``Lambda`` from its ``m``, the
``InsertDeleteMove(type, atomic_number, m)`` that actually stamps atoms into
the cell must carry the same mass. The policy checks this match.
``InsertDeleteMove`` checks that the Frame is unbonded and contains
only the configured neutral species by default. With ``allow_hosts=True``,
only atoms matching every present identity column (``type_id``, ``atomic_number``)
are guests. They must have the configured mass and zero charge. Other rows
remain in the energy calculation. Use this mover alone for fixed hosts,
since other movers can still move them.

Chain continuation
------------------
Consecutive ``run()`` calls on one sampler extend ONE Markov chain — the
standard ``run(equilibrate); run(sample)`` pattern — so the tallies
accumulate and the configuration carries over. The frame is materialized
once, on the first call: edits made to the ``molpy.Frame`` between calls
do not change the chain. A fresh chain needs a fresh sampler object.

The execution plan is likewise compiled once, on that first call, so a
``set_*`` call afterwards would have no effect on the running chain and
raises ``RuntimeError`` instead of silently doing nothing. Configure the
sampler fully before the first ``run()``.

``run(frame, n_trials)`` counts single trial moves, not sweeps: each count
is one proposal plus one accept/reject decision, so a system of N atoms
needs roughly N times more trials here than it would "one move per
particle" sweeps.

Statistics are handle accessors, not frame metadata (the C++ loop keeps no
acceptance keys): ``attempts()``, ``accepts()`` and ``acceptance_ratio()``
take an optional *verb* — the kind of move a trial turned out to be:
``"displace"``, ``"box"``, ``"insert"``, ``"delete"``, ``"a_to_b"``, ``"b_to_a"`` — and aggregate over
every verb when called with none. An unknown name raises ``ValueError``.
The aggregate also counts the trials that ended with no verb at all (a
deletion drawn with no guests, a volume draw that would take V <= 0;
both always rejected), so ``attempts()`` is exactly the number of trials
run while the named verbs can sum to less.

What comes back on the frame
---------------------------
After a single-box equilibrium ``MC.run()``, the same ``molpy.Frame`` holds the
accepted positions, box and ``frame.meta["energy"]`` in the frame's original
units. This also applies to masses in a rebuilt atoms block. The sampler's
``current_energy()`` uses run units. Semigrand sampling writes back ``type_id`` and physical
forces, including after a rejection. NVT, NPT and muVT return
zeroed ``fx``/``fy``/``fz``. Velocities are left untouched
(an inserted atom gets zero velocity), since nothing here moves in time.

Variable particle number
------------------------
A sampler with ``InsertDeleteMove``, including one inside a ``MoveSelector``,
checks the destination frame on every call. It accepts only positions
(``x``, ``y``, ``z``), velocities (``vx``, ``vy``, ``vz``), forces (``fx``, ``fy``, ``fz``),
image counters (``ix``, ``iy``, ``iz``), ``tag``, ``charge``, ``mass``, ``type_id`` and
``atomic_number``. Additional atom columns such as ``group_mask``, ``pw_species``
or string labels raise ``ValueError`` before any trials or frame updates.
New guests have no defined values for those annotations.

An accepted insertion or deletion rebuilds the atoms block even if the
final size is unchanged. Supplied identity columns follow the atoms and
absent ones stay absent. The rebuilt block includes tags and image counters
even when omitted on input. Tags default to the original zero-based row
numbers and missing image counters start at zero. Inserted guests get a
fresh tag, the configured mass and identity, and zero velocity, charge and
image counters. Track survivors by tag because deletion can move the last
atom to another row.
``n_atoms()`` includes hosts. Count guests by identity and include rejected
trials when sampling.

Single rank
-----------
Monte Carlo is single-rank by design: no MC task exists in the MPI launcher
protocol, so ``run()`` raises ``RuntimeError`` under
``atomiverse-launcher`` rather than silently sampling one independent chain
per rank.

Kinetic Monte Carlo
-------------------
Configure ``KMC(seed=...)`` with ``set_event(StateTransitions(edges))`` and
``set_selector(LinearEventSelector())``.
Each edge is ``(source, destination, rate)`` with a rate in inverse picoseconds.
On a ``molpy.Frame``, set the integer initial label in ``meta["kmc_state"]``.
After a run, Frame metadata holds the clock ``kmc_time_ps`` and the last
event's ``kmc_waiting_time_ps`` and ``kmc_event_id``. ``StateTransitions``
uses the zero-based table row as its channel ID. A custom C++ Event can
report an unwrapped ``kmc_displacement`` in Frame length units when
``kmc_has_displacement`` is true. Collect output at each event to obtain
event-resolved histories. The waiting time belongs to the state before
the event, so use that state for residence-time averages.

``run(frame, n_events)`` returns the number executed and can stop at an
absorbing state. Supply isolated state labels via ``states``. KMC uses no
trial acceptance statistics. The rates are constant between events. Their
physical interpretation depends on the supplied model. On CPU, the solver
receives a freshly enumerated rate vector on each step. CUDA requires a
fixed ``StateTransitions`` table. It builds cumulative rates per state in
``set_event`` and selects each channel by prefix search. Use ``run_history``
on CUDA to collect every transition for a single trajectory.
"""

from __future__ import annotations

from atomiverse._binding import _cpp, backend_type, require_domain

require_domain(__name__, "mc")

MC = _cpp.MC
WidomPotential = _cpp.WidomPotential
StateTransitions = _cpp.StateTransitions
LinearEventSelector = _cpp.LinearEventSelector


class KMC(_cpp.KMC):
    """Run continuous-time kinetic Monte Carlo with a clock in ps.

    KMC(seed=0, units=None, *, device="cpu") keeps the random stream across
    run calls. Attach an event model and a solver before the first run.
    CUDA accepts StateTransitions and LinearEventSelector only. Use
    run_history(frame, n_events) for a scalar trace or run_ensemble(frames,
    n_events) for independent chains in fixed order. Philox streams differ
    from CPU streams. An unavailable device raises ValueError.
    """

    def __new__(cls, seed=0, units=None, *, device="cpu"):
        if device == "cpu":
            return super().__new__(cls)
        return backend_type(device, "KMC", "_CudaKMC")(seed, units)

    def __init__(self, seed=0, units=None, *, device="cpu"):
        super().__init__(seed, units)


class Widom(_cpp.Widom):
    """Sample a periodic orthorhombic snapshot in reduced LJ units.

    Every model requires a finite, strictly positive temperature.
    Use (temperature, epsilon, sigma, cutoff, n_trials=1000, seed=1)
    for shifted LJ or (temperature, diameter, n_trials, seed,
    WidomPotential.hard_sphere) for exclusion. Pass device="cuda" for
    GPU insertion or omit device for CPU. Use one estimator per thread.

    For a mixture use (temperature, probe_type, coeffs, cutoff,
    n_trials=1000, seed=1) with one explicit LJTypeCoeff per occupied
    host type_id. The read-only properties probe_type and coeffs preserve
    the probe ID, row order and optional cutoff overrides.
    Call set_neighbor with a NeighborList covering every
    pair cutoff. sample(host) draws uniform sites. sample(host, sites)
    reads positions from a second Frame in the same box without drawing.
    Both update the running mean and replace trial_energies, trial_weights
    and trial_forces in site order. reset() clears both and rewinds the RNG.
    """

    def __new__(cls, *args, device="cpu", **kwargs):
        if device == "cpu":
            return super().__new__(cls)
        return backend_type(device, "Widom", "_CudaWidom")(*args, **kwargs)

    def __init__(self, *args, device="cpu", **kwargs):
        super().__init__(*args, **kwargs)


def NptMC(temperature: float, pressure: float, seed: int, units: str | None = None) -> MC:
    """Construct an MC driver configured for isothermal-isobaric sampling."""
    driver = MC(seed=seed, units=units)
    driver.set_npt(temperature, pressure)
    return driver


def GCMC(temperature: float, mu: float, mass: float, seed: int, units: str | None = None) -> MC:
    """Construct an MC driver configured for grand-canonical sampling."""
    driver = MC(seed=seed, units=units)
    driver.set_gcmc(temperature, mu, mass)
    return driver


Gibbs = _cpp.Gibbs

#: Single-particle displacement Mover —
#: ``cpu::mc::TranslateMove(delta [A])``.
TranslateMove = _cpp.TranslateMove
RigidTranslateMove = _cpp.RigidTranslateMove
RigidRotateMove = _cpp.RigidRotateMove
TransmutationMove = _cpp.TransmutationMove

#: Isotropic volume-change Mover — ``cpu::mc::VolumeMove(dv_max [A^3])``.
VolumeMove = _cpp.VolumeMove

#: Grand-canonical insertion/deletion Mover —
#: ``cpu::mc::InsertDeleteMove(type, atomic_number, mass)``.
InsertDeleteMove = _cpp.InsertDeleteMove

#: Weighted mix of Movers, one child per trial —
#: ``cpu::mc::MoveSelector()``.
MoveSelector = _cpp.MoveSelector

ConRotMove = _cpp.ConRotMove
InterphaseRotationMove = _cpp.InterphaseRotationMove
ParallelRotationMove = _cpp.ParallelRotationMove
TorsionMove = _cpp.TorsionMove
AtomIdentityExchangeMove = _cpp.AtomIdentityExchangeMove
EndMerRotationMove = _cpp.EndMerRotationMove
LibrationMove = _cpp.LibrationMove
DimerFlipMove = _cpp.DimerFlipMove
PivotMove = _cpp.PivotMove
ReptationMove = _cpp.ReptationMove
GeneralizedReptationMove = _cpp.GeneralizedReptationMove
InterchainBridgeMove = _cpp.InterchainBridgeMove
CBMCMove = _cpp.CBMCMove
ExtendedCBMCMove = _cpp.ExtendedCBMCMove

__all__ = [
    "GCMC",
    "KMC",
    "MC",
    "AtomIdentityExchangeMove",
    "CBMCMove",
    "ConRotMove",
    "DimerFlipMove",
    "EndMerRotationMove",
    "ExtendedCBMCMove",
    "GeneralizedReptationMove",
    "Gibbs",
    "InsertDeleteMove",
    "InterchainBridgeMove",
    "InterphaseRotationMove",
    "LibrationMove",
    "LinearEventSelector",
    "MoveSelector",
    "NptMC",
    "ParallelRotationMove",
    "PivotMove",
    "ReptationMove",
    "RigidRotateMove",
    "RigidTranslateMove",
    "StateTransitions",
    "TorsionMove",
    "TranslateMove",
    "TransmutationMove",
    "VolumeMove",
    "Widom",
    "WidomPotential",
]
