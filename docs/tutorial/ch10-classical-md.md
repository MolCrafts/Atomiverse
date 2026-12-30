# Molecular Dynamics

Status tables: [MD roadmap](../roadmap/molecular-dynamics.md) · [Force Fields](../roadmap/force-fields.md).

How does a collection of atoms move when each responds to its neighbors?
Classical molecular dynamics turns that question into a sequence of force
evaluations and small time steps. Argon provides a manageable first model:
its approximately spherical neutral atoms let us begin without molecular topology.

**Learning goals.** Relate pair energy to force, interpret velocity Verlet,
and test whether a chosen time step resolves the modeled motion.

**Before you begin.** Use the derivative and Taylor expansion in
[Mathematical Tools](mathematical-tools.md), and the frame conventions in
[Systems and Units](ch01-foundations.md).

## The classical model

Classical molecular dynamics treats nuclei as particles with positions and
momenta. An energy function represents their interactions, and Newton's
equations determine their motion. This is a model choice, not a property
of the integration algorithm. Nuclear quantum effects and the adequacy of
the chosen interaction model need separate consideration.

Argon is a useful starting point because an isotropic interaction between
neutral atoms avoids bonds and angles in the input topology. The
Lennard–Jones pair energy is

$$u(r)=4\epsilon[(\sigma/r)^{12}-(\sigma/r)^6],\qquad
U=\sum_{A<B}u(r_{AB}).$$

The sum counts each distinct pair once. The energy scale $\epsilon>0$ is
the well depth, and the length $\sigma>0$ is the zero-crossing distance,
not the equilibrium separation. The attractive inverse-sixth-power term
models dispersion in a simplified form; the inverse-twelfth-power repulsion
is a convenient empirical choice, not a derivation of electronic overlap.

Define $\mathbf R_{AB}=\mathbf R_A-\mathbf R_B$. Applying the chain rule gives
the force on $A$ due to $B$:

$$\mathbf F_{A\leftarrow B}
=\frac{24\epsilon}{r_{AB}}
\left[2\left(\frac{\sigma}{r_{AB}}\right)^{12}
-\left(\frac{\sigma}{r_{AB}}\right)^6\right]
\frac{\mathbf R_{AB}}{r_{AB}}.$$

The force is repulsive at short distance and attractive at sufficiently
large distance before truncation. It vanishes at $r_0=2^{1/6}\sigma$, where
$u(r_0)=-\epsilon$. Check these identities and the opposite force on $B$
before constructing a many-atom sample. They test the chosen formula, not
whether it describes every property of real argon.

## What is conserved

For fixed masses in coherent units, Newton's equation is
$m_A\ddot{\mathbf R}_A=\mathbf F_A$. Kinetic energy is
$K=\sum_A m_A|\mathbf v_A|^2/2$. If the potential has no explicit time
dependence and all forces are its negative gradient, the chain rule gives

$$\frac{d(K+U)}{dt}
=\sum_A\mathbf v_A\cdot
\left(m_A\dot{\mathbf v}_A+\nabla_A U\right)=0.$$

This is a statement about the continuous equations for an isolated
conservative model. A thermostat, external driving, or moving boundary
can exchange energy with the system. A finite-step algorithm also has
numerical error. These are different reasons for seeing a changing energy.

For an isolated pair model, opposite internal forces imply conservation of
total momentum. Net center-of-mass motion is not the same as internal
thermal motion. Record whether it was removed when initializing velocities.

## Advancing one time step

Velocity Verlet divides the acceleration update into two halves. For an
atom of mass $m$, omitting its label for readability, the update is

$$\begin{aligned}
\mathbf v^{n+1/2}&=\mathbf v^n+\frac{\Delta t}{2m}\mathbf F(\mathbf R^n),\\
\mathbf R^{n+1}&=\mathbf R^n+\Delta t\,\mathbf v^{n+1/2},\\
\mathbf v^{n+1}&=\mathbf v^{n+1/2}
+\frac{\Delta t}{2m}\mathbf F(\mathbf R^{n+1}).
\end{aligned}$$

The superscript labels a numerical time level. Forces at the initial
geometry must already be available for the first half update. After the
position update, evaluate forces again before completing the velocity.
These equations use coherent units; in a unit style such as `real` or
`metal` the force-over-mass term carries the style's `ftm2v`, which the
engine takes from the run's `set_units` (`units=` in Python).

For smooth conservative forces and a fixed step, this method is
time-reversible and symplectic: it preserves the canonical phase-space
structure, not the exact original energy at each discrete step. Small
bounded energy oscillations are therefore not automatically a failure.
Long-time accuracy still depends on the model, regularity, and step size.

A harmonic oscillator makes the limitation visible. With angular frequency
$\omega$, the Verlet position recurrence is

$$x_{n+1}-2x_n+x_{n-1}=-(\omega\Delta t)^2x_n.$$

An oscillatory trial solution gives
$\cos(\widetilde\omega\Delta t)=1-(\omega\Delta t)^2/2$.
Bounded harmonic motion requires $0<\omega\Delta t<2$ away from the
marginal endpoints. This is a stability condition, not an accuracy target:
the numerical frequency $\widetilde\omega$ can be wrong well before the
trajectory becomes unstable. Refine the step for the observable being measured.

The same limit holds for an elastic solid that moves with the atoms, see
[atoms on a solid](../user-guide/finite-elements.md#tie-atoms-to-a-moving-solid).

## Boundaries and cutoffs

In a cubic periodic cell of edge $L$, the usual single-image treatment of a
short-range pair interaction requires a cutoff $r_c<L/2$. Other cell shapes
require the corresponding geometric condition. The neighbor-list skin is
an additional search buffer that permits list reuse; it does not extend
the physical interaction range. The list must be rebuilt before motion
can bring an unlisted pair into that range.

Three cutoff conventions should not be confused. Simple truncation sets
the interaction to zero beyond $r_c$. An energy shift uses
$u_{\mathrm{ES}}(r)=u(r)-u(r_c)$ below $r_c$ and zero above it. This makes
energy continuous but generally leaves a force jump. A force shift uses

$$u_{\mathrm{FS}}(r)=u(r)-u(r_c)-(r-r_c)u'(r_c),\qquad r<r_c,$$

and zero beyond the cutoff. It changes the force throughout the retained
range while making it vanish continuously at $r_c$. Match the convention
when comparing energies, forces, and pressure between implementations.
Smooth-force arguments about the integrator do not automatically apply at
a discontinuous cutoff.

## Choosing a state

For a face-centered-cubic starting lattice, $n_c$ conventional cells per
direction contain $N=4n_c^3$ atoms, with box edge $L=n_c a$ and nearest
separation $a/\sqrt2$. The number density is $N/L^3=4/a^3$; mass density
also includes the atomic mass and a unit conversion. Thus choosing a
lattice constant is already choosing a density.

The reduced quantities $T^*=k_{\mathrm B}T/\epsilon$ and
$\rho^*=(N/V)\sigma^3$ make the state easier to compare across parameter
sets. A useful time scale is $t_0=\sigma\sqrt{m/\epsilon}$ in coherent
units. An initial crystal does not prove that the equilibrium phase at
the chosen density and temperature is crystalline.

## Practice plan

1. Verify the isolated pair energy and force at a compressed separation,
   at $r_0$, and at a stretched separation below the cutoff. Compare a
   nonzero force with finite differences before using a many-atom geometry.
2. Build the argon sample below. Record density, pair parameters, cutoff
   convention, neighbor settings, boundaries, and velocity initialization.
3. Prepare the state, then run a short trajectory without heat or pressure
   control. Record potential energy, kinetic energy, total momentum, and
   elapsed physical time at consistently completed time steps.
4. Repeat at half the time step for the same physical duration, rather
   than the same number of steps. Compare energy drift and oscillation
   amplitude; investigate close contacts or cutoff crossings when necessary.
5. Only after these checks add the ensemble controls developed in
   [Statistical Ensembles](ch11-ensembles.md). A thermostat can remove
   integration-generated heat and thereby conceal a poor baseline.

Keep the first successful test small. It gives a reference you can return
to when a larger sample behaves unexpectedly.

## Checking a run

- **Geometry and cell.** Initialize all coordinates and a valid cell before
  neighbor construction. Inspect separations; a severe overlap can produce
  enormous forces even when the program is behaving as specified.
- **Search range.** Ensure the neighbor scheme covers every interacting pair
  and respects its rebuild criterion. Do not infer these settings from the
  potential cutoff alone.
- **Velocities.** Explicitly initialize or load them. Zero velocities are a
  legitimate chosen state, but they are not a thermal distribution at an
  arbitrary requested temperature.
- **Topology.** For bonded models, document exclusions or scaled nonbonded
  terms. Otherwise the intended bonded interaction can coexist with an
  unintended short-range repulsion.
- **Controls.** Begin with one validated thermostat or barostat arrangement
  for each controlled group. Do not stack controls on the same degrees of
  freedom without a defined sampling scheme.

## Changing the evaluator

An electronic evaluator can occupy the force stage of an MD workflow, but
the substitution is not a complete physical setup. It requires an electronic
state, model data, converged energy and derivatives, and consistent units.
Stress availability must also be checked before allowing the cell to change.
The cost and tolerable time step can change substantially.

A validated classical test can help isolate a scheduling problem from an
electronic-convergence problem. It is not an alternative physical model of
the same accuracy simply because the software interface is shared.
[Comparing Models](ch15-cross-method.md) develops this distinction.

## Force evaluation in the driver

Force evaluation runs between the position update and the final velocity
update. The phase order

```text
initial_integrate → neighbor → pre_force → force → post_force → final_integrate → end_of_step
```

works for both regimes. In a classical run, the components bound at the
`force` phase are pair potentials and bonded-energy terms; in AIMD the
same phase may hold a concrete electronic method. The force evaluator
writes forces and energy; the integrator uses forces to update motion, and
observers read the quantities they report. Sharing the frame does not mean
that every component writes the same fields.

The following table relates component names to their physical contributions.

| Component | Functional form | Writes |
|---|---|---|
| `cpu::PairLJCut` | $4\varepsilon[(\sigma/r)^{12} - (\sigma/r)^6]$, shifted | Energy &#124; Force &#124; Stress |
| `cpu::BondHarmonic` | $K(r - r_0)^2$ | Energy &#124; Force &#124; Stress |
| `cpu::AngleHarmonic` | $K(\theta - \theta_0)^2$ | Energy &#124; Force &#124; Stress |
| `cpu::DihedralMultiHarmonic` | $\sum_n a_n \cos^n\phi$ | Energy &#124; Force &#124; Stress |

They share the same lifecycle. The pair style reads the registered neighbor
list; the bonded terms read the topology columns of the frame. None of them
know about the integrator. That decoupling is what makes the rest of the
chapter short.

## Building an argon sample

A small but realistic test problem is a face-centred-cubic crystal of
Argon at the experimental nearest-neighbour spacing. Four atoms per
conventional cell, $4^3$ cells, gives 256 atoms in an isotropic box
that fits comfortably in cache:

```cpp
cpu::Frame make_fcc_argon(int n_cells, double a) {
    constexpr double basis[4][3] = {
        {0.0, 0.0, 0.0}, {0.5, 0.5, 0.0},
        {0.5, 0.0, 0.5}, {0.0, 0.5, 0.5}
    };
    cpu::Frame f(n_cells * n_cells * n_cells * 4);
    auto x = f.span(kAtom_x);
    auto y = f.span(kAtom_y);
    auto z = f.span(kAtom_z);
    auto mass = f.span(kAtom_mass);
    auto type = f.span(kAtom_type);
    auto Z    = f.span(kAtom_atomic_number);
    int idx = 0;
    for (int ix = 0; ix < n_cells; ++ix)
      for (int iy = 0; iy < n_cells; ++iy)
        for (int iz = 0; iz < n_cells; ++iz)
          for (int b = 0; b < 4; ++b) {
              x[idx] = (ix + basis[b][0]) * a;
              y[idx] = (iy + basis[b][1]) * a;
              z[idx] = (iz + basis[b][2]) * a;
              mass[idx] = 39.948;                  // amu
              type[idx] = 1;                       // force-field type
              Z[idx]    = 18;                      // Ar
              ++idx;
          }
    f.box = cpu::Box::cubic(n_cells * a);
    return f;
}
```

The `cpu::Box` is constructed last from the side length. A frame is a
plain value object — there is no "open" or "init" call to make, no
implicit registration. Hand it to the driver and you are done.

## Integrating the pair model

The simplest possible classical MD is an NVE run with a single pair
potential. A driver starts in the reduced `lj` style, so a run with numbers in
eV and Å selects `metal` first: energies in eV, lengths in Å, times in **ps**,
temperatures in K and pressures in bar. The full driver setup is:

```cpp
auto frame = make_fcc_argon(4, /*a=*/5.32);  // Å, FCC Ar lattice constant

cpu::md::MD sim;
sim.set_units("metal");                      // eV, Å, ps, K, bar
sim.on(md::Phase::initial_integrate)
   .add(cpu::md::InitVelocity{/*T [K]=*/100.0, /*seed=*/42u}, /*order=*/-999);
sim.set_integrator(cpu::md::VelocityVerlet{/*dt [ps]=*/0.004});
sim.set_neighbor(cpu::NeighborList<>{/*cutoff=*/6.8});
sim.on(md::Phase::force).add(
    cpu::PairLJCut{/*eps=*/0.0104, /*sig=*/3.4, /*cutoff=*/6.8});
sim.build();
sim.run(frame, 10000);
```

Read the setup in the order it appears:

1. **`InitVelocity{T, seed}`** has no categorical setter, so it is bound
   explicitly at `initial_integrate @ -999` — the phase and order its own
   `default_bindings()` declare. Its
   `launch()` is a no-op; its `build()` draws a Maxwell-Boltzmann sample,
   removes the centre-of-mass velocity and rescales to exactly the
   temperature $T$. By the time the first MD
   step runs, the `kAtom_vx/vy/vz` columns already carry physical thermal
   velocities.
2. **`VelocityVerlet{dt}`** is the integrator, so it goes through the
   `set_integrator` categorical setter (singular — a second call throws).
   It binds at `initial_integrate @ 0` (first half-kick + position drift)
   and `final_integrate @ 0` (second half-kick). The factor `ftm2v` between
   $f$ in eV/Å, $m$ in amu and $v$ in Å/ps comes from the run's unit style.
3. **`NeighborList`** goes through `set_neighbor`, which places it at the
   driver's `neighbor_phase @ -10` — for MD the dedicated `neighbor` phase,
   after the ghost build and before `force`. Every pair style needs one:
   without a registered list `build()` throws and names the pair style. The
   list is built from cells out to `cutoff + skin`; a skin that is not given
   takes the default of the unit style (2 Å in `metal`). By default each step
   scans the displacements and rebuilds the list only when an atom may have
   crossed half the skin. The optional arguments `every`, `delay` and `check`
   change that cadence.
4. **`PairLJCut`** binds explicitly at `force`. The constructor takes
   $\varepsilon$ in eV, $\sigma$ in Å, and a cutoff in Å. The neighbor-list
   cutoff must be at least the pair cutoff; here both are $2\sigma$. Energy is
   shifted so that $V(r_{\mathrm{cut}}) = 0$.
5. **`build()`** compiles the plan: the bindings contributed by the
   categorical setters are merged with the explicit `on(phase).add()`
   bindings, sorted by `(phase, order, insertion)`, and validated.

There is no bare `sim.add(component)`. Registration is either a categorical
setter (`set_integrator`, `set_thermostat`, `set_barostat`, `set_evaluator`,
`set_neighbor`, `set_observer`, `set_record`, `set_thermo`) or the explicit
`sim.on(phase).add(component, order)` — the phase is never guessed. The
rvalue form transfers ownership; pass an lvalue you own with
`add_ref` / `set_*_ref` instead (plain `add(lvalue)` is `= delete`d).

The driver's auto-added infrastructure — `ZeroForces`, `ZeroEnergy` and
`ZeroStress` at `pre_force` (orders -1000, -999 and -998), `ZeroKinetic` at
`end_of_step @ -1000` and `KineticEnergy` at `end_of_step @ -100` — is wired by
`cpu::md::MD` itself. You almost never have to think
about them, but if you ever wonder why `frame.meta.get(kEnergy)` is zero before the
first force component runs each step, that is why.

## Couple one type pair at a time

In a solute insertion calculation, keep the solvent (type 1) fully coupled
and vary only the solute–solvent interaction. Give `LJCutSoft` one row for
every unordered pair of zero-based `type_id` values, including explicit
cross terms. Each row holds $[\epsilon,\sigma,\lambda]$ in run energy,
run length and dimensionless units. A fourth value overrides the default
cutoff for that pair. Here the solute self-interaction is disabled.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(10.0)
atoms = molpy.Block()
atoms.insert("type_id", np.array([0, 1, 1], dtype=np.uint64))
atoms.insert("mass", np.ones(3))
atoms.insert("x", np.array([2.0, 3.2, 4.5]))
for key in ("y", "z"):
    atoms.insert(key, np.ones(3))
frame["atoms"] = atoms

pair = atv.potentials.pair.LJCutSoft(
    {(0, 0): [0.85, 0.96, 0.0], (0, 1): [1.13, 1.04, 0.62, 2.8], (1, 1): [0.92, 1.01, 1.0]},
    cutoff=2.5,
    alpha=0.5,
    n=2,
    shift=True,
)
sim = atv.Evaluate(units="lj")
sim.set_neighbor(atv.neighbor.NeighborList(pair.cutoff, 0.3))
sim.set_evaluator(pair)
sim.run(frame)
print(frame.meta["energy_pair"], pair.coupling(0, 1), pair.dU_dlambda(0, 1))
```

For $r<r_c$, the Beutler soft core uses $D=(r/\sigma)^6+\alpha(1-\lambda)^2$
and $g(r)=D^{-2}-D^{-1}$. The pair energy is
$4w\epsilon\lambda^n [g(r)-g_c]$. With `shift=True`, $g_c=g(r_c)$
at the **same coupling**. Otherwise $g_c=0$. The shift leaves the force
unchanged. Energy, force and derivative vanish at and beyond the cutoff.
The three `special` weights in $[0,1]$ set $w$ for bonded neighbors one,
two or three bonds apart. All weights default to one.

Use $\epsilon\geq0$, positive lengths, $\alpha>0$, $n\geq1$ and
$0\leq\lambda\leq1$. Overlap is finite below full coupling. At one,
an interacting pair recovers ordinary Lennard-Jones and cannot overlap.
At zero, the energy and force vanish. The coupling derivative can remain
nonzero for $n=1$ and vanishes for $n>1$.

Use the same evaluator and neighbor list with local `atv.md.MD`.
After either driver evaluates forces, `dU_dlambda(i, j)` gives the partial
in run energy units at the last geometry, including the derivative of
the shift. Construct a new table for each window. For a path $s$ that
changes several rows, sum $(\partial U/\partial\lambda_{ij})
(d\lambda_{ij}/ds)$ once per unordered pair. A fixed solvent row contributes
nothing to this sum, even if its partial is nonzero.

## Temperature control

The fragments in this and the next section extend the `metal` run above, so
times are in ps. Read
[Statistical Ensembles](ch11-ensembles.md) for the distribution being sampled
and the checks needed before interpreting the resulting averages.

Two common thermostats differ in *how* they enforce temperature, not in the
wiring you write:

**Nose-Hoover** is a deterministic single-chain thermostat (Martyna et
al., 1992). It rescales velocities in `initial_integrate` and
`final_integrate` by an integrator variable $\xi$ that itself relaxes
toward the target on a timescale $\tau$. Use it when you want a smooth,
deterministic time series — the textbook canonical ensemble.

```cpp
sim.set_thermostat(cpu::md::NoseHoover{/*T=*/100.0, /*tau=*/0.2,
                                       /*dt=*/0.004});
```

**Langevin** is a stochastic thermostat applied as additive friction
plus a fluctuating random kick (Schneider–Stoll form). It binds at
`post_force @ +500`, after every physical-force evaluator has finished,
so the friction and noise see the total force already in the array. The
combined drag + kick satisfies the fluctuation–dissipation theorem;
velocity-Verlet integration of the augmented force gives canonical NVT.

```cpp
sim.set_thermostat(cpu::md::FixLangevin{/*T_start=*/100.0, /*T_stop=*/100.0,
                                        /*damp=*/0.1, /*dt=*/0.004,
                                        /*seed=*/0xDEADBEEFu});
```

A Langevin run is the right choice when you want trajectories from
different seeds to be *independent* samples of the canonical ensemble
(useful for free-energy estimators or for hopping out of metastable
wells). A Nose-Hoover run is cheaper per step, has no random forces, and
is the right choice when you need a smooth power spectrum. Register one of
them for the same atoms, not both: `set_thermostat` appends, and the driver does
not refuse a second thermostat.

A bookkeeping note on Langevin: its kind is `Thermostat`, but because
its `launch()` writes additive forces into `fx/fy/fz`, its
`provides_force()` returns true. That lets a *pure* Langevin run
(diffusion in a featureless box, no LJ at all) still satisfy
`cpu::md::MD`'s "something must produce forces" build-time check.
The kind describes structure; `provides_energy()` and `provides_force()`
describe data flow.

## Pressure control

For NPT, combine a thermostat with the Berendsen barostat:

```cpp
sim.set_thermostat(cpu::md::NoseHoover{T_target, tau_T, dt});
sim.set_barostat  (cpu::md::Barostat{P_target, tau_P, dt});
```

`Barostat` needs the instantaneous pressure, and it builds that from *two*
stress accumulators on the Frame. The configurational part is the pair
virial $\sigma$ in `frame.meta.get(kStress)`, accumulated by the force
evaluators as $\sigma = \sum_{i<j} \mathbf{r}_{ij}\otimes\mathbf{f}_{ij}$
with $\mathbf{r}_{ij}$ the pair separation and $\mathbf{f}_{ij}$ the force
it carries. The kinetic part is $\sigma^{\mathrm{kin}}$ in
`frame.meta.get(kStressKinetic)`, written by MD's `KineticEnergy` at the
end of every step as $\sum_i m_i \mathbf{v}_i\otimes\mathbf{v}_i$, so its
trace is twice the kinetic energy. Neither is divided by volume when stored, so the barostat
does that division itself, with $V$ the cell volume:

$$
P \;=\; \frac{\mathrm{tr}\,\sigma + \mathrm{tr}\,\sigma^{\mathrm{kin}}}{3V}
  \;=\; \frac{2\,\mathrm{KE} + \sum_{i<j}\mathbf{r}_{ij}\cdot\mathbf{f}_{ij}}{3V}.
$$

That plus sign matters: it is LAMMPS's `compute pressure` convention, in
which a positive $P$ is a system pushing outwards on its box, so holding it
requires compression. Every pressure quantity in Atomiverse — `kStressKinetic`,
`Barostat`, `NoseHooverNH` — uses this one convention, and a `P_target`
you pass anywhere carries the same sign. The stress entries hold energies; the
barostat converts $P$ to the pressure unit of the run (bar in `metal`, atm in
`real`), which is also the unit of `P_target` and `bulk_modulus`.

The box edges and every atom position (owned rows *and* their ghost copies,
so neighbour separations stay consistent until the next halo refresh) are
then multiplied by the Berendsen dilation factor

$$
\mu \;=\; \left[\,1 - \frac{\Delta t}{\tau_P\,B}
                 \bigl(P_{\mathrm{target}} - P\bigr)\right]^{1/3},
$$

where $B$ is the `bulk_modulus` constructor argument (LAMMPS `modulus`)
— a tunable stiffness that divides the correction, so a larger $B$ gives
a gentler per-step rescale. The default is 10 in the run's pressure unit. Read the sign off the formula: if the system is over-pressurised
($P > P_{\mathrm{target}}$) the bracket exceeds 1, $\mu > 1$, and the box
expands — which is what relieves the pressure. The bracket is clamped to
$[0.5, 2]$ before the cube root so one pathological step (a force spike at
step 0, say) cannot collapse or explode the cell.

It is bound at `end_of_step @ -45`, just after the global reduction at
`-50`, so the stresses it sees are already summed across MPI ranks: every
rank computes the same $\mu$ from the same $P$ and $V$, and the box update
stays consistent without any extra communication.

This Berendsen barostat is *isotropic*: one scalar $\mu$ multiplies the
whole cell matrix, so the cell keeps its shape and only changes size. It is
also not a rigorous NPT method — it relaxes the pressure towards the target
without sampling the correct constant-pressure distribution, which makes it
a good equilibrator and a poor production ensemble. The CPU backend does
have the rigorous alternatives: `cpu::md::NoseHooverNH`, which can also
barostat individual axes, and `cpu::md::ParrinelloRahmanNPT`, whose full
cell matrix lets the box shear as well as breathe. Both are integrators
that *replace* `VelocityVerlet` + thermostat + barostat rather than joining
them. [Statistical Ensembles](ch11-ensembles.md) is where the NPT ensemble is worked
through properly — when Berendsen is enough, how `NoseHooverNH` is
configured, and the conserved-quantity trace that tells you an NPT run is
actually correct; `ParrinelloRahmanNPT` takes the same arguments in the
order `(T_target, P_target, tau_T, tau_P, dt)` and is documented in its
header.

The `Barostat::set_enabled` toggle and `set_P_target` setter are intended
for multi-stage protocols that mix NVT and NPT segments under a single
driver instance.

## Bonded interactions

Pair potentials alone describe noble gases and not much else. Most
soft-matter force fields are built from harmonic-bond, harmonic-angle,
and dihedral terms; each is an evaluator of its own.

A typical OPLS-style snippet looks like:

```cpp
sim.on(md::Phase::force).add(cpu::PairLJCut{eps, sigma, cutoff});
sim.on(md::Phase::force).add(
    cpu::BondHarmonic{/*K=*/{14.6}, /*r0=*/{1.09}});       // eV/Å², Å
sim.on(md::Phase::force).add(
    cpu::AngleHarmonic{/*K=*/{1.71}, /*theta0=*/{1.89}});  // eV/rad², rad
```

Each constructor takes a `std::vector` indexed by *bond type* (or angle
type, or dihedral type) — the type indices are what you store in
the `kAtom_bond_type`, `kAtom_angle_type`, and `kAtom_dihedral_type`
columns when you assemble the topology.

A subtle detail that is easy to miss: by default, `PairLJCut` does *not* know
about your topology. If you want LAMMPS-style "special bonds" — i.e.
weight the LJ pair on 1–2 (bonded), 1–3 (across an angle vertex), or 1–4
(across a dihedral) atom pairs — you must opt in after
`Frame::build_special_list()`:

```cpp
// Water-style full exclusions:
auto lj = cpu::PairLJCut{eps, sigma, cutoff};
lj.set_special_bonds(/*s12=*/0.0, /*s13=*/0.0, /*s14=*/0.0);

// Amber / GAFF: 1–2 and 1–3 off, 1–4 at half weight (scales energy *and* force):
auto lj_gaff = cpu::PairLJCut{eps, sigma, cutoff};
lj_gaff.set_special_bonds(/*s12=*/0.0, /*s13=*/0.0, /*s14=*/0.5);
// Mirror the same triple on PairCoulCut / CoulLong for charged molecules.
```

Scales are true weights: `0` drops the pair, values in `(0,1]` multiply
pair energy and force. A charged molecule read with `load_lammps_data` needs
a data file in **atom_style full**, which carries the partial charges. If you
forget specials when topology is present, bonded atoms clash through the
nonbonded wall and the trajectory will explode. `cpu::DihedralFourier` holds the
multi-term torsions of Amber and GAFF.

### Helical torsions

The Guo–Thirumalai potential (J. Mol. Biol. **263**, 323–343, 1996)
distinguishes a chain from its mirror image. For each ordered quadruplet
it adds

$$
E = A(1-\cos\phi) + B(1+\cos 3\phi) + C(1+\cos(\phi+\pi/4)).
$$

Use minimum-image bonds $b_1=r_2-r_1$, $b_2=r_3-r_2$ and $b_3=r_4-r_3$.
Helix places atoms 1 and 3 in the nearest images to atom 2, then atom 4
in the nearest image to atom 3. Keep the full precision of the cell lengths
and coordinates when comparing nearly planar torsions across a periodic face.
The angle between $b_1\times b_2$ and $b_2\times b_3$ is negative when
$(b_1\times b_2)\cdot b_3<0$. Reflection changes the energy by
$E(\phi)-E(-\phi)=-\sqrt{2}\,C\sin\phi$. Reversing the four indices
preserves the angle.

Pass three equal-length sequences of finite energies in the run's units,
indexed by the zero-based `dihedrals.type_id`. Use zeroes for unused types.
The term adds no 1–4 pair interaction. The example crosses a periodic face
and has $\phi=\pi/2$.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
xyz = np.array([[11.5, 6, 5], [11.5, 5, 5], [0.5, 5, 5], [0.5, 5, 6]])
for axis, key in enumerate("xyz"):
    atoms.insert(key, xyz[:, axis].copy())
atoms.insert("mass", np.ones(4))
atoms.insert("type_id", np.zeros(4, dtype=np.uint64))
frame["atoms"] = atoms
torsions = molpy.Block()
for row, key in enumerate("ijkl"):
    torsions.insert("atom" + key, np.array([row], dtype=np.uint32))
torsions.insert("type_id", np.array([0], dtype=np.uint32))
frame["dihedrals"] = torsions

driver = atv.Evaluate(units="lj")
driver.set_evaluator(atv.potentials.dihedral.Helix([0.73], [-0.28], [0.41]))
driver.run(frame)
print(frame.meta["energy_dihedral"])  # about 0.570086
```

Use the same `set_evaluator` call with `atv.md.MD`. Both local drivers
skip undefined planes. They floor each bend sine at $10^{-3}$ when
forming the torsion cosine. In the force projection the divisor
$\sin\phi$ becomes positive $10^{-5}$ on **both** sides when
$|\sin\phi|<10^{-5}$. The energy still uses the original angle. This
regularization can change the energy gradient near planarity and gives
zero force for the exactly planar right-angle bends in this example
if the fourth atom is moved to $[0.5,6,5]$.

## Drive one atom type at constant velocity

Use `atv.md.FixMove(vx, vy, vz, type_id)` to translate a group without
a spring. All three Cartesian components use the run's length and time
units. A zero component holds that coordinate fixed. In this example
the first atom passes through the upper x face while the second feels
its Lennard–Jones force.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(10.0)
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.array([1, 2], dtype=np.uint64))
atoms.insert("mass", np.ones(2))
for axis, values in zip("xyz", ([9.999, 1.1], [3.0, 3.3], [4.0, 4.2])):
    atoms.insert(axis, np.array(values))
    atoms.insert("v" + axis, np.zeros(2))
    atoms.insert("i" + axis, np.zeros(2, dtype=np.int32))
frame["atoms"] = atoms

sim = atv.md.MD(units="lj")
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.005))
sim.set_neighbor(atv.neighbor.NeighborList(3.0, 0.001))
sim.set_evaluator(atv.potentials.pair.LJCut(0.8, 1.0, 3.0, energy_shift=True))
sim.set_observer(atv.md.FixMove(0.4, -0.2, 0.0, type_id=1))
sim.run(frame, 0)
sim.run(frame, 1)
sim.run(frame, 9)
atoms = frame["atoms"]
np.testing.assert_allclose(atoms["x"][0] + 10 * atoms["ix"][0], 10.019)
assert atoms["fx"][0] == 0
```

Setup records unwrapped positions by tag and zeros the driven forces.
A zero-step run leaves the velocities unchanged. The first drift sets
the prescribed velocities. After \(n\) steps the driven positions satisfy
\(x + H i = R_0 + n\,\Delta t\,v\), where \(H\) contains the cell vectors
and \(i\) holds the signed `ix`, `iy`, `iz` image counts. Preserve these
columns across crossings. Consecutive calls on the same unchanged frame
keep the origins. A new frame starts a new trajectory.

Choose a nonnegative `type_id` that occurs in the frame and supply unique
tags. Register one motion per driven type. Use ordinary Velocity Verlet
with a fixed cell on one rank. Avoid constraints, velocity rescaling,
barostats and force updates after projection. Only mobile atoms receive
Verlet kicks and drift. All atoms contribute to the interaction energy
and virial. The prescribed motion can do work on the mobile atoms.

## Restrain a group at a fixed point

Use `FixSpringTether` to hold the center of mass near a point, a line or a
plane while the atoms move relative to one another. This example restrains
the first two atoms in the xz plane. The second atom has crossed the x face,
so its unwrapped x coordinate is 10.25. The third atom feels no spring.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(10.0)
atoms = molpy.Block()
atoms.insert("mass", np.array([1.0, 3.0, 1.0]))
atoms.insert("type_id", np.ones(3, dtype=np.uint64))
atoms.insert("group_mask", np.array([2, 3, 1], dtype=np.uint64))
atoms.insert("x", np.array([9.75, 0.25, 5.0]))
atoms.insert("y", np.array([1.0, 3.0, 7.0]))
atoms.insert("z", np.array([2.0, 4.0, 5.0]))
for axis in "xyz":
    atoms.insert("i" + axis, np.array([0, int(axis == "x"), 0], dtype=np.int32))
    atoms.insert("v" + axis, np.zeros(3))
frame["atoms"] = atoms

md = atv.md.MD(units="lj")
md.set_integrator(atv.md.integrator.VelocityVerlet(0.02))
md.set_neighbor(atv.neighbor.NeighborList(2.5, 0.01))
spring = atv.md.FixSpringTether(K=2.0, anchor=(4.0, None, 1.5), r0=2.0, group_mask=2)
md.set_evaluator(spring)
md.run(frame, 0)
print(spring.com, spring.last_energy, spring.force, spring.reaction)
md.run(frame, 4)
print(spring.signed_force)
```

Register the spring once with `md.set_evaluator(spring)`. You can call
`md.run` repeatedly with that spring. Use a separate spring instance for
each live MD driver. Once the driver is destroyed, you can register the
spring with another driver.

Use single-rank Verlet and positive finite masses. Omit `group_mask` to
include all atoms. A positive selector matches any shared bit of the current
`atoms.group_mask` (unsigned integers from 0 through 2³¹−1). Select at least
one atom. The signed image counts `ix`, `iy`, `iz` keep `com` continuous across
periodic boundaries, including in tilted cells. Choose the anchor in that
same unwrapped coordinate system. The displacement never folds to the
nearest image.

Set positive `K` in run energy per squared length, and `anchor` and nonnegative
`r0` (default zero) in run lengths. Set a coordinate to `None` to zero that
component of the displacement $d$ from the anchor to the center. Enable at
least one axis. With $r=\max(\lVert d\rVert,10^{-10})$, the spring adds
$K(r-r_0)^2/2$ to potential energy and no virial. The group force is
$-K(r-r_0)d/r$. Each atom receives its mass fraction of this force from
the first kick onward. At coincidence the force vanishes and the radius
floor still enters the energy.

`force` acts on the group and `reaction` is its opposite on the support.
`signed_force` gives the actual force magnitude, positive in extension
and negative in compression. All three use run energy per length.

## Recenter a group after drift

`FixRecenter` measures the unwrapped center of mass after the Verlet drift
and translates positions before neighbor handling and force evaluation.
Use a number in run length units for a fixed coordinate, `"INIT"` to keep
the center measured before the first drift, or `None` to leave an axis free.
This example keeps the first two atoms centered along x and shifts all
three atoms together.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(10.0)
atoms = molpy.Block()
atoms.insert("x", np.array([9.99, 1.19, 2.53]))
atoms.insert("ix", np.array([0, 1, 1], dtype=np.int32))
atoms.insert("vx", np.array([4.0, -0.2, 0.1]))
for axis in "yz":
    atoms.insert(axis, np.full(3, 4.0))
    atoms.insert("v" + axis, np.zeros(3))
    atoms.insert("i" + axis, np.zeros(3, dtype=np.int32))
atoms.insert("mass", np.array([1.0, 3.0, 1.0]))
atoms.insert("type_id", np.ones(3, dtype=np.uint64))
atoms.insert("group_mask", np.array([3, 3, 2], dtype=np.uint64))
frame["atoms"] = atoms

sim = atv.md.MD(device="cpu", units="lj")
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.005))
sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
sim.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5))
fix = atv.md.FixRecenter(("INIT", None, 4.0), group_mask=1, shift_mask=2)
sim.set_observer(fix)
sim.run(frame, 4)
print(fix.target, fix.group_mask, fix.shift_mask)
print(fix.com, fix.shift, fix.distance)
```

The read-only `target` tuple keeps `"INIT"` and `None` even after a run.
The read-only `group_mask` is `None` for all atoms. The read-only
`shift_mask` is `None` when omitted or equal to `group_mask`, since both
choices move the measured group.

The center uses positive masses and positions $r_i + H n_i$, where the
integer image counts `ix`, `iy`, `iz` identify the periodic copies. Supply
them when the measured group straddles a boundary. The read-only diagnostics
give the latest center **before** translation, the applied vector and its
length, all in run lengths. A zero-step run never translates atoms.
Continued runs on the same unedited Frame retain the initial target.

The default measurement includes all atoms. A positive mask selects atoms
sharing any of its bits in `atoms.group_mask` (unsigned integers up to
$2^{31}-1$). Membership follows tags. By default the measured atoms move.
With an independent shift mask the measured center moves by the shift times
the fraction of measured mass that also moves. Partial overlap can therefore
change relative positions and the next forces. The translation itself leaves
velocities, forces and image counts untouched. Use static groups and local
Verlet integration. Fractional and lattice targets are unsupported.

## Pull a group with a moving spring

`FixSMD` steers the unwrapped center of mass of atoms whose initial
`atoms.group_mask` shares any bit with the positive `group_mask` argument.
Supply one unsigned integer per atom (0 through 2³¹−1). Membership follows
atom tags. Alternatively, select one initial `type_id` or omit both
selectors to pull all atoms. The atoms can move relative to each other. In this example the
spring acts along x and the heavier atom receives three quarters of its force.

```python
import molpy
import numpy as np
from atomiverse.md import FixSMD, MD
from atomiverse.md.integrator import VelocityVerlet

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(16.0)
atoms = molpy.Block()
atoms.insert("x", np.array([3.0, 5.0]))
atoms.insert("group_mask", np.array([2, 3], dtype=np.uint64))
for axis in "yz":
    atoms.insert(axis, np.array([4.0, 4.0]))
atoms.insert("mass", np.array([1.0, 3.0]))
atoms.insert("type_id", np.ones(2, dtype=np.uint64))
frame["atoms"] = atoms

sim = MD(device="cpu", units="lj")
sim.set_integrator(VelocityVerlet(0.01))
pull = FixSMD(mode="cvel", group_mask=2, K=2.5, velocity=0.4, anchor=(1.0, None, None), r0=0.75)
sim.set_evaluator(pull)
sim.run(frame, 0)
print(pull.com, pull.force, pull.current_target, pull.next_target)
sim.run(frame, 6)
print(pull.last_energy, pull.accumulated_work)
```

Use positive stiffness `K` in energy per squared length, signed `velocity` in
length per time and an anchor in run lengths. A `None` coordinate drops that
axis from the projected radius $r$. The diagnostic `distance` uses all three
axes with omitted anchor coordinates set to zero.

The initial target $R$ is the first projected radius. The spring adds
$K(r-r_0-R)^2/2$ to Frame energy, where `r0` is a nonnegative length
(default zero). Positive velocity increases the target. Even the setup
call with zero steps evaluates `current_target` and advances `next_target`
by velocity times timestep. Work accumulates as minus `projected_force`
times that increment, using the initial direction from the center toward the
anchor. At $r \le 0.001$ the energy formula still applies, but force and
work increment vanish. If setup starts there, the initial direction defaults
to (1, 1, 1) as in LAMMPS.

Continue on the same MD and Frame with unchanged masses. A new Frame starts
a new tether. Use a separate instance per driver. The anchor form covers a
single tethered group on one rank with Verlet, excluding rRESPA and restart files.

### Couple two moving groups

Replace the anchor with `couple_mask` and `direction` to pull two nonempty,
disjoint groups. Both masks match any shared bit. Use one rank, velocity
Verlet and fixed positive masses. Here the first group follows the second
along x while the initial y displacement is one length unit.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(16.0)
atoms = molpy.Block()
atoms.insert("group_mask", np.array([2, 2, 4, 4], dtype=np.uint64))
atoms.insert("type_id", np.ones(4, dtype=np.uint64))
atoms.insert("mass", np.array([1.0, 3.0, 3.0, 1.0]))
atoms.insert("x", np.array([2.0, 2.0, 6.0, 8.0]))
atoms.insert("y", np.array([2.0, 4.0, 5.0, 5.0]))
atoms.insert("z", np.array([2.0, 2.0, 3.0, 5.0]))
frame["atoms"] = atoms

sim = atv.md.MD(device="cpu", units="lj")
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.01))
pull = atv.md.FixSMD(
    K=2.5,
    velocity=-0.4,
    group_mask=2,
    couple_mask=4,
    direction=("auto", 1.0, None),
    r0=0.125,
)
sim.set_evaluator(pull)
sim.run(frame, 0)
print(pull.com, pull.com2, pull.current_target, pull.next_target)
sim.run(frame, 2)
sim.run(frame, 3)
print(pull.force, pull.projected_force, pull.distance)
print(pull.last_energy, pull.accumulated_work)
```

The displacement $D$ is `com2 - com` using unwrapped centers, even when a
shorter periodic image exists. Its full norm is `distance`. For the initial
vector, a number specifies a displacement in run lengths, `"auto"` takes
that component of $D$, and `None` disables the axis. Numeric zero keeps
an axis active. The vector's norm sets the first target $R$ and its
normalized direction sets $n$. At setup and after each drift, refresh
automatic components from $D$, use $R n_j$ on numeric axes and zero on
disabled axes, then normalize again. A norm at or below 0.001 keeps the
previous direction, initially $(1,1,1)$.

Let $q$ be $D-Rn$ with disabled components set to zero and $r=|q|$.
The first group receives `force` $F=K(r-r_0)q/r$, the second $-F$,
distributed by mass. Both forces vanish for $r\leq 0.001$.
The Frame includes `last_energy` $K(r-r_0)^2/2$ once, even inside that
guard. The spring adds no virial. Its force follows from differentiating
this energy with the instantaneous target and direction held fixed.

Every new step, including setup, adds `projected_force` $F\cdot n$ times
$|v|\,dt$ to `accumulated_work` and advances `current_target` by signed
$v\,dt$ to give `next_target`, which can be negative. Keep the same MD and
Frame for a split trajectory so the direction history, target and work
carry over. Refreshing the same step leaves the clock and work unchanged.

## Couple two groups with a spring

Use two distinct positive single-bit selectors in `atoms.group_mask`.
A mask of 3 belongs to both groups below and receives both contributions.
Zero selects neither. Each group needs members with finite positive mass.

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(16)
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.ones(2, dtype=np.uint64))
atoms.insert("group_mask", np.array([1, 2], dtype=np.uint64))
atoms.insert("mass", np.array([1.0, 2.0]))
atoms.insert("x", np.array([7.0, 2.0]))
for key in ("y", "z", "vx", "vy", "vz"):
    atoms.insert(key, np.zeros(2))
frame["atoms"] = atoms
sim = atv.md.MD(device="cpu", units="lj")
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
spring = atv.md.FixSpringCouple(2, 1, 2, (0, None, 0), r0=1)
sim.set_evaluator(spring)
sim.run(frame, 0)
print(spring.last_energy, spring.force)  # 16 and (-8, 0, 0)
sim.run(frame, 1)
frame["atoms"]["group_mask"][1] = 3  # add the second atom to A and keep it in B
sim.run(frame, 1)  # continue to step two
```

The spring subtracts the offset from the unwrapped center of mass of B
minus that of A. A `None` coordinate drops that axis. Image counters include
lattice tilt, with no minimum-image reduction. For projected distance
`r` (floored at 1e-10 in run lengths), the potential includes
`K * (r - r0)**2 / 2` exactly once. Use finite positive stiffness in energy
per squared length, finite offsets and a finite nonnegative rest length.
Read the unwrapped centers from `com_a` and `com_b`. For projected displacement
`d`, the load on A is `force = K * (r - r0) * d / r`. The floor leaves the
numerator's displacement unchanged, so coincident centers exert zero force.
Group B receives `reaction = -force`. Each member receives its mass fraction
of its group's load. The magnitude `signed_force` is negative in compression.
The latest contribution `last_energy` is included in `frame.meta["energy"]`
without a virial term.

Use single-rank velocity Verlet and one spring instance per live driver.
Repeated calls on the same frame continue the motion. You can edit
`group_mask` or `mass` between calls if every component accepts the change.
Verlet recomputes the spring force before the next half-kick. This example
needs no neighbor list. With a `NeighborList` attached, use a fresh frame
for membership or mass changes.

In C++, supply a populated integer mask column with the `kColMigrate` flag
so it follows atoms through sorting. Marking the column unset invalidates its stored bits.

## Rotate atoms about a fixed line

Use `atv.md.FixMove` with `MD.set_observer` and velocity Verlet to prescribe
the motion of one atom type. Give a point on the line in run length units, a
nonzero direction and a positive period in run time units. The direction
sets the right-hand sense of rotation. In this example the first atom
starts one unit along $+x$ from the axis and reaches $+y$ after two steps.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(10.0)
atoms = molpy.Block()
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.array([1, 1], dtype=np.uint64))
atoms.insert("mass", np.ones(2))
for key, values in zip("xyz", ([6.0, 5.0], [5.0, 5.0], [5.0, 6.0]), strict=True):
    atoms.insert(key, np.array(values))
    atoms.insert("v" + key, np.zeros(2))
frame["atoms"] = atoms

dt = 0.01
md = atv.md.MD(units="lj")
md.set_integrator(atv.md.integrator.VelocityVerlet(dt))
md.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
md.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5))
move = atv.md.FixMove(point=(5, 5, 5), axis=(0, 0, 1), period=0.08, type_id=1, dt=dt)
md.set_observer(move)
md.run(frame, 1)
md.run(frame, 1)
np.testing.assert_allclose(frame["atoms"]["y"], [6.0, 5.0])
```

The integrator supplies the effective timestep. Keep the same driver and
unedited Frame across runs. Each tag keeps its initial unwrapped position
$X_0$, including the translations recorded in `ix`, `iy` and `iz`. A zero-step
setup leaves velocities unchanged. For axis point $P$, unit direction $u$
and $\omega=2\pi/T$, each drift sets

$$
d = R_u(\omega t)(X_0-P), \qquad X=P+d, \qquad v=\omega u\times d.
$$

The driver forms Rodrigues' rotation matrix once per step and applies it to
each selected atom. This keeps the cost linear in the number of atoms and
avoids accumulating angular errors. The `axis` property returns the unit
direction. For straight motion use `atv.md.FixMove(vx, vy, vz, type_id)`
instead. Only that form has constant velocity properties.

Both forms clear the selected atoms' forces during `post_force`. Other
atoms still feel their interactions, and energy and virial include them.
External driving can change the total energy.

MD rejects `Langevin` with `FixMove` because its drag and noise would
change the forces after projection.

Attach each instance to one live driver and use a full Frame on one rank. The
[roadmap](../roadmap/molecular-dynamics.md#4-nonequilibrium) lists backend support.

## Tether atoms to their starting positions

Use `FixSpringSelf` for a harmonic restraint with a separate origin for each
atom. This example moves one atom by 0.25 Å along x. Its spring adds
−0.5 eV/Å to the x force and 0.0625 eV to the potential energy.

```python
import molpy
import numpy as np
from atomiverse.md import FixSpringSelf, MD
from atomiverse.md.integrator import VelocityVerlet

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(16.0)
atoms = molpy.Block()
for axis in "xyz":
    atoms.insert(axis, np.array([4.0]))
atoms.insert("mass", np.array([40.0]))
atoms.insert("type_id", np.array([1], dtype=np.uint64))
frame["atoms"] = atoms

sim = MD(device="cpu", units="metal")
sim.set_integrator(VelocityVerlet(0.001))
spring = FixSpringSelf(K=2.0, direction="xy", type_id=1, device="cpu")
sim.set_evaluator(spring)
sim.run(frame, 0)
atoms = frame["atoms"]
atoms["x"][0] += 0.25
frame["atoms"] = atoms
sim.run(frame, 0)
print(frame["atoms"]["fx"][0], spring.last_energy)
```

For a constant spring, supply a finite positive `K` in run energy per squared length. Choose
`xyz` (default), `xy`, `xz`, `yz`, `x`, `y` or `z`. Omit `type_id` to tether
all atoms. The first run captures the selected atoms and their unwrapped
positions, including initial `ix`, `iy` and `iz` images. A crossing adds the
full lattice vector, including tilt. Displacements can exceed half a box.

For CUDA, set `device="cuda"` on both `MD` and `FixSpringSelf` in the example.
Use a single GPU with the full Frame. Keep atom order fixed between calls
when the plan includes a neighbor list.

Use the same Frame to continue, even after editing positions. A new Frame
starts new springs. Use one spring instance per driver. The energy is
included in `frame.meta["energy"]` without a spring virial.

### Ramp the spring stiffness

Use `ramp=(K_stop, first, last)` to change the stiffness linearly from
`K` to `K_stop` between absolute Verlet steps `0 <= first < last`.
Both endpoints must be finite and nonnegative, in run energy per squared
length. Before and after that interval the nearest endpoint holds.
Read `spring.ramp` to inspect the configured tuple. A constant spring
returns `None`. This example releases an atom over four steps in two calls.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(8.0)
atoms = molpy.Block()
for axis in "xyz":
    atoms.insert(axis, np.array([2.0]))
    atoms.insert("v" + axis, np.array([1.0 if axis == "x" else 0.0]))
atoms.insert("mass", np.ones(1))
atoms.insert("type_id", np.ones(1, dtype=np.uint64))
frame["atoms"] = atoms

sim = atv.md.MD(units="lj")
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.125))
spring = atv.md.FixSpringSelf(4.0, direction="xz", type_id=1, ramp=(0.0, 0, 4))
assert spring.ramp == (0.0, 0, 4)
sim.set_evaluator(spring)
sim.run(frame, 2)
assert spring.last_energy > 0  # K = 2
sim.run(frame, 2)
assert spring.last_energy == 0  # K = 0
```

A zero-step run refreshes forces at the current step. After each drift,
the spring uses the new step for both force and energy. Changing the
stiffness does work on the system, so total mechanical energy can change.
Use single-rank Verlet and a full Frame. Restart files, per-atom schedules,
minimization and rRESPA are outside this interface. See the
[roadmap](../roadmap/molecular-dynamics.md#4-nonequilibrium) for backend support.

## Replace individual force components

Use `FixSetForce` to prescribe finite forces in the run's units from the
first Verlet kick. Pass `None` to keep an axis unchanged. Here the second
atom keeps its incoming y force, loses its x force and receives a z force
of −0.1. Its velocity is free to evolve.

```python
import molpy
import numpy as np
from atomiverse.md import FixSetForce
from atomiverse.md import MD, FixGravity

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("type_id", np.array([1, 2], dtype=np.uint64))
atoms.insert("mass", np.ones(2))
atoms.insert("x", np.array([3.0, 6.0]))
for key in ("y", "z", "vx", "vy", "vz"):
    atoms.insert(key, np.zeros(2))
frame["atoms"] = atoms
md = MD(device="cpu", units="lj", dt=0.002)
md.set_evaluator(FixGravity(2, 1, 0, 0))
fix = FixSetForce(0, None, -0.1, type_id=2)
md.set_evaluator(fix)
md.run(frame, 1)
np.testing.assert_allclose(fix.original_force, [2, 0, 0])
np.testing.assert_allclose(frame["atoms"]["fx"], [2, 0])
```

Omit `type_id` to select all owned atoms. A positive selector reads the
current type at every evaluation. The read-only `original_force` sums
all incoming components over those atoms, including unchanged axes,
and is zero for an empty selection. Setting all forces to zero preserves
drift. This single-rank Verlet operation adds no energy or virial and
accepts no variables, regions, minimization or rRESPA callbacks.

## Average forces on a group

Use `FixAveForce` to give selected atoms the same force on one or more
axes before each Verlet kick, including the first. A zero offset requests
the mean. `None` keeps each atom’s original component. Offsets use the
run’s force units. For example, two unequal masses in a gravity field
start with x forces of 2 and 4. Both receive 3 after averaging.

```python
import molpy
import numpy as np
from atomiverse.md import MD, FixAveForce, FixGravity

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("type_id", np.array([1, 1], dtype=np.uint64))
atoms.insert("mass", np.array([1.0, 2.0]))
atoms.insert("x", np.array([3.0, 6.0]))
for key in ("y", "z", "vx", "vy", "vz"):
    atoms.insert(key, np.zeros(2))
frame["atoms"] = atoms
sim = MD(dt=0.002, units="lj")
sim.set_evaluator(FixGravity(2, 1, 0, 0))
fix = FixAveForce(0.0, None, -0.125, type_id=1)
sim.set_evaluator(fix)
sim.run(frame, 0)
np.testing.assert_allclose(frame["atoms"]["fx"], [3, 3])
np.testing.assert_allclose(frame["atoms"]["fz"], [-0.125, -0.125])
np.testing.assert_allclose(fix.last_original_force, [6, 0, 0])
```

Omit `type_id` for all owned atoms. A positive type selects current rows
at each evaluation. The read-only total includes disabled axes and is zero
for an empty group. This fix adds no energy or virial. It supports constant
offsets in single-rank Verlet runs only. Regions, variable expressions,
minimization and rRESPA are outside this interface.

## Project forces onto a line or a plane

Use `FixLineForce(dx, dy, dz)` to keep only the force along a direction.
Use `FixPlaneForce(dx, dy, dz)` to remove that component, leaving force in
the plane perpendicular to the direction. The vector is dimensionless,
finite and nonzero. Reversing or rescaling it has no effect.

The example splits a force of (2, 0, 0) into two perpendicular components
using separate evaluations of the same initial state.

```python
import molpy
import numpy as np
from atomiverse.md import MD, FixGravity, FixLineForce, FixPlaneForce

for fix, expected_y in [(FixLineForce, 1), (FixPlaneForce, -1)]:
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12.0)
    atoms = molpy.Block()
    atoms.insert("type_id", np.array([1, 2], dtype=np.uint64))
    atoms.insert("mass", np.ones(2))
    atoms.insert("x", np.array([3.0, 6.0]))
    for key in ("y", "z", "vx", "vy", "vz"):
        atoms.insert(key, np.zeros(2))
    frame["atoms"] = atoms
    sim = MD(device="cpu", units="lj", dt=0.002)
    sim.set_evaluator(FixGravity(2, 1, 0, 0))
    sim.set_evaluator(fix(1, 1, 0, type_id=1))
    sim.run(frame, 0)
    np.testing.assert_allclose(frame["atoms"]["fx"], [1, 2])
    np.testing.assert_allclose(frame["atoms"]["fy"], [expected_y, 0])
```

Omit `type_id` to project every owned atom. A positive selector reads the
current `atoms.type_id` values at each application. Supply positive types
for all owned atoms when using a selector. The projection acts after loads
such as gravity and drag, before virtual-site redistribution and constraint
corrections, including before the first Verlet half-kick. It leaves energy
and virial unchanged. Existing velocity perpendicular to a line or normal
to a plane still moves the atom. This interface covers single-rank Verlet
and excludes rRESPA and minimization.

## Apply linear viscous drag

`FixViscous` adds a force opposite to the velocity for positive drag
coefficients. Set `gamma` in run units of force divided by velocity.
The type factors are dimensionless. In this example the three atoms start
with the same x velocity and receive x forces of −0.4, −0.6 and 0.

```python
import molpy
import numpy as np
from atomiverse.md import MD, FixViscous
from atomiverse.md.integrator import VelocityVerlet

frame = molpy.Frame()
frame.meta["units_style"] = "lj"
frame.box = molpy.Box.cube(12.0)
atoms = molpy.Block()
atoms.insert("type_id", np.array([1, 2, 3], dtype=np.uint64))
atoms.insert("mass", np.array([1.0, 2.0, 4.0]))
atoms.insert("x", np.array([2.0, 4.0, 6.0]))
atoms.insert("vx", np.ones(3))
for key in ("y", "z", "vy", "vz"):
    atoms.insert(key, np.zeros(3))
frame["atoms"] = atoms

sim = MD(device="cpu", units="lj")
sim.set_integrator(VelocityVerlet(0.002))
sim.set_evaluator(FixViscous(0.4, scales={2: 1.5, 3: 0.0}))
sim.run(frame, 0)
np.testing.assert_allclose(frame["atoms"]["fx"], [-0.4, -0.6, 0.0])
sim.run(frame, 10)
```

Supply positive `type_id` values and all three velocity columns, including
zeros. Unlisted types use a factor of one. Scales for absent types have no
effect. Coefficients must be finite. A negative effective coefficient adds
energy to the motion. Mass affects the velocity kicks only.

Use this fix with single-rank Verlet on all atoms. It adds no potential
energy or virial. After a step, the stored drag uses the half-step velocity.
Continuing on the same frame reuses that force. Editing velocities before
the next run causes a fresh initial force evaluation.

## Measurements and output

The `end_of_step` phase is where observers and recorders live. It runs
once per MD step after the integrator has finished, the thermostat has
had its second half-kick, and the kinetic energy has been recomputed.

The auto-added components in `cpu::md::MD` are, in order:

1. `ZeroKinetic` (-1000) — clear `frame.meta.get(kKinetic)` so KE is reaccumulated
   from current velocities each step.
2. `KineticEnergy` (-100) — the kinetic energy $\frac{1}{2} \sum_i m_i v_i^2$
   and the kinetic part of the stress.
3. `mpi::Reduce` (-50) — single-rank no-op; multi-rank
   `MPI_Allreduce` for `kEnergy`, `kKinetic`, and the stress
   components so every rank sees the same global totals.

Asynchronous observers and recorders need no component of their own: the
Runtime copies the columns they ask for into the shared capture buffer.

User-side, the canonical first additions are:

```cpp
sim.set_thermo(/*every=*/100);
sim.set_observer(ATV::RDF{/*r_max=*/5.5, /*n_bins=*/200,
                          /*freq=*/100});
```

`set_thermo(N)` binds `cpu::Thermo{N}` at `end_of_step @ +20`; it prints the
line `step temp pe ke etotal` on rank 0, or the columns named in the second
argument. `ATV::RDF` is an
async observer — it inherits `cpu::md::AsyncObserver`, runs on a background
thread, and accumulates a pair-distance histogram from the frames the
driver captures for it (lossless: a slow analysis makes the run wait, it
never skips a frame). It writes no file. `set_observer` takes an **rvalue**; to
read the normalized $g(r)$, declare the observer first, borrow
it with `set_observer_ref(rdf)`, and call `sim.shutdown()` after the last run. That
ends the trajectory and fills `rdf.gr()`.

**Trajectory output is a Recorder.** A *Recorder* is the Component kind whose
only job is writing outside the process — the LAMMPS `dump` slot. For
trajectories that component is `cpu::XyzRecorder`, and it goes in through
`set_record`:

```cpp
sim.set_record(cpu::XyzRecorder{"traj.xyz", /*freq=*/100});
```

It binds itself at `end_of_step @ +10` and follows the LAMMPS `dump` step
convention: a frame's step is the number of completed MD steps and the frame
is the state after exactly that many steps. Every `run()` first writes the
current state when its step is a multiple of `freq` (LAMMPS `Output::setup`),
and the end of every step whose completed count is a multiple of `freq` writes
another; no step is written twice. The count keeps going across consecutive
`run(frame, n)` calls on the same `cpu::Frame`, so a 1000-step run at
`freq=100` writes frames for steps 0, 100, …, 1000 — eleven of them, the
initial and the final state included. The recorder truncates the file on its first write
and appends afterwards, so one recorder owns one trajectory file; MPI runs
gather to rank 0, which writes the complete tag-ordered geometry.

`set_record` takes an rvalue and owns the recorder; use `set_record_ref` to
borrow one you declared yourself when you want to read `n_frames_written()`
after the run. Underneath it, `cpu::XYZ` is still a plain writer (`write` /
`append`) you can drive by hand for one-off geometries, and
`cpu::minimizer::TrajectoryWriter` is the sibling Recorder bound to the
minimizer phases.

## Reference energy conservation

Thermo output every 200 steps of a Lennard-Jones NVE run (energies in eV):

| step | \(E_\mathrm{pot}\) | \(E_\mathrm{kin}\) | \(E_\mathrm{total}\) |
|-----:|-------------------:|-------------------:|---------------------:|
| 0 | −10.0451 | 0.4226 | **−9.622484** |
| 200 | −9.8187 | 0.1962 | −9.622481 |
| 400 | −9.8734 | 0.2509 | −9.622482 |
| 600 | −9.9145 | 0.2920 | −9.622480 |
| 800 | −10.0050 | 0.3825 | −9.622481 |
| 1000 | −10.2620 | 0.6395 | **−9.622481** |

Drift over 1000 steps: **\(2.93\times 10^{-6}\) eV** (relative \(\sim 3\times 10^{-7}\)).

```molplot preset="molplot" theme="auto" width="100%" aspect="16:10"
mark: {type: line, point: true, tooltip: true}
data:
  values:
    - {step: 0, series: E_total, E: -9.622484}
    - {step: 200, series: E_total, E: -9.622481}
    - {step: 400, series: E_total, E: -9.622482}
    - {step: 600, series: E_total, E: -9.622480}
    - {step: 800, series: E_total, E: -9.622481}
    - {step: 1000, series: E_total, E: -9.622481}
    - {step: 0, series: E_pot, E: -10.0451}
    - {step: 200, series: E_pot, E: -9.8187}
    - {step: 400, series: E_pot, E: -9.8734}
    - {step: 600, series: E_pot, E: -9.9145}
    - {step: 800, series: E_pot, E: -10.0050}
    - {step: 1000, series: E_pot, E: -10.2620}
encoding:
  x: {field: step, type: quantitative, title: Step}
  y: {field: E, type: quantitative, title: "Energy (eV)", scale: {zero: false}}
  color: {field: series, type: nominal, title: null}
```

Potential and kinetic trade off; **total** is flat — the NVE signature of a
correct Velocity-Verlet + LJ force pipeline.

## Scope and next steps

Three pieces of MD machinery exist on the CPU side and are not
discussed in detail here:

- **`Deform`** — affine box deformation for NVT-deformation studies.
  Implemented in `cpu/dynamics/deform.h`.
- **`NoseHooverNH`** — a single integrator that does both thermostat
  and barostat work with Martyna–Tobias–Klein chains. Prefer it over the
  Berendsen barostat when you need rigorous NPT statistics.
- **`cpu::md::mpi`** — domain decomposition, halo exchange and atom
  migration, active in runs with more than one rank.

The next chapter
([Geometry Minimization](ch12-geometry-optimization.md)) reuses the same
force evaluators under a different driver — `cpu::minimizer::Minimize`
— and shows how the SCF pattern that anchored the AIMD chapter
also anchors *ab initio* geometry optimization. From a wiring
perspective, the two are the same recipe with the integrator swapped
for an L-BFGS step.

## Questions for reflection

Why can the pair force vanish where its energy is negative? Which cutoff errors would not disappear merely by halving the time step?
