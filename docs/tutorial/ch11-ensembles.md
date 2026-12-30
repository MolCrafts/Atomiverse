# Statistical Ensembles

Status tables: [MD roadmap](../roadmap/molecular-dynamics.md).

A thermally isolated sample and one immersed in a heat bath are different
experiments. Ensembles describe these conditions as probability distributions
over possible microscopic states. A thermostat is useful when it samples the
intended distribution, not merely when a plotted temperature looks smooth.

**Learning goals.** Distinguish NVE, NVT, and NPT; interpret fluctuations;
separate equilibration from statistical measurement.

**Before you begin.** Read [Molecular Dynamics](ch10-classical-md.md) and the
discussion of probability in [Mathematical Tools](mathematical-tools.md).

## Microstates and ensembles

A microstate specifies positions and momenta. An observable, such as
potential energy or pressure, assigns a value to that microstate. An
ensemble specifies a probability distribution over possible microstates
under stated macroscopic conditions. It describes how observations are
weighted, not a single configuration that must look representative.

For **NVE**, particle number $N$, volume $V$, and total energy $E$ are fixed.
The microcanonical distribution is supported on the allowed constant-energy
surface. A Hamiltonian trajectory remains on that surface in exact dynamics,
but conservation alone does not show that it explores all relevant regions.
Using time averages as ensemble averages requires adequate sampling of the
accessible states, an assumption that should be tested rather than presumed.

For **NVT**, the system exchanges energy with a much larger heat reservoir
at temperature $T$, while $N$ and $V$ remain fixed. The temperature is a
reservoir parameter; the system's instantaneous kinetic energy fluctuates.

## The canonical distribution

The probability of a system state is proportional to the number of reservoir
states compatible with it. Write reservoir entropy as $S_{\mathrm{res}}=k_{\mathrm B}\ln\Omega_{\mathrm{res}}$. If the system has
energy $H$ and the combined energy is $E_{\mathrm{tot}}$, a first-order
expansion for a sufficiently large reservoir gives

$$S_{\mathrm{res}}(E_{\mathrm{tot}}-H)
\simeq S_{\mathrm{res}}(E_{\mathrm{tot}})-\frac{H}{T}.$$

Here $\partial S_{\mathrm{res}}/\partial E=1/T$ defines temperature.
Exponentiating the entropy relation yields the Boltzmann weight. With
$H(\mathbf R,\mathbf p)=K+U$,

$$p(\mathbf R,\mathbf p)=Z^{-1}e^{-\beta H},\qquad
\beta=\frac{1}{k_{\mathrm B}T},\qquad
Z=\int e^{-\beta H}\,d\mathbf R\,d\mathbf p.$$

The partition function $Z$ normalizes the density. Constant factors in the
classical phase-space measure cancel from normalized averages here; they
must be treated consistently when comparing absolute free energies or
systems with different particle numbers. At fixed $N,V,T$, an observable
is averaged with this probability, not by setting its value to a target
at every time step.

## Kinetic temperature

For an unconstrained Cartesian momentum component of mass $m$, the canonical
density is Gaussian: $p(p_\alpha)\propto
\exp[-p_\alpha^2/(2m k_{\mathrm B}T)]$. Its second moment is
$\langle p_\alpha^2\rangle=m k_{\mathrm B}T$, so the corresponding mean
kinetic energy is $k_{\mathrm B}T/2$. This is classical equipartition for
independent quadratic momentum degrees of freedom.

If $f$ such degrees of freedom remain, define the kinetic-temperature
estimator $T_{\mathrm{inst}}=2K/(f k_{\mathrm B})$. In the corresponding
canonical momentum distribution,

$$\langle K\rangle=\frac{f}{2}k_{\mathrm B}T,\qquad
\operatorname{Var}(K)=\frac{f}{2}(k_{\mathrm B}T)^2,\qquad
\frac{\sqrt{\operatorname{Var}(T_{\mathrm{inst}})}}{T}
=\sqrt{\frac{2}{f}}.$$

For an unconstrained three-dimensional atomic sample with only its total
center-of-mass momentum fixed, $f=3N-3$. Additional independent constraints
change that count. Use the degrees of freedom and any streaming-velocity
subtraction associated with the actual temperature estimator. These kinetic
relations are classical; they are not quantum equipartition statements.

Fluctuations are therefore expected, especially in a small system. Forcing
the instantaneous estimator to equal the reservoir temperature removes part
of the canonical kinetic-energy distribution rather than demonstrating
better sampling.

## Pressure and volume

In **NPT**, the reservoir also imposes pressure $p_{\mathrm{ext}}$, and the
volume can fluctuate. For isotropic volume changes, the joint weight in
physical coordinates contains $e^{-\beta(H+p_{\mathrm{ext}}V)}$. If positions
are instead represented by scaled coordinates $\mathbf R_A=L\mathbf s_A$
in a cubic cell with $V=L^3$, their integration measure contributes $V^N$.

That Jacobian is why a barostat is more than a rule for driving mean pressure
toward a number. The equations, cell variables, measure, and constraints
must together produce the intended distribution. Instantaneous pressure can
be noisy; the reservoir fixes neither the instantaneous pressure nor the
instantaneous volume. General cell-shape sampling requires additional care.

## Choosing a control method

Deterministic Nosé–Hoover dynamics uses auxiliary variables to exchange
energy with the system. It can sample poorly for small, nearly harmonic
systems, so a plausible mean is not a sufficient check. Langevin dynamics
balances friction with stochastic forcing; their relation is needed for
the intended equilibrium distribution. Stochastic velocity rescaling uses
a random global rescaling chosen to preserve canonical kinetic statistics.

Weak-coupling methods can be useful for preparing a state, but matching a
mean temperature or pressure does not establish canonical or NPT
fluctuations. If a different method is used for production, allow that
production distribution to equilibrate before measuring it.

The system's ordinary $K+U$ need not be constant under a thermostat. Some
methods provide an extended conserved quantity or an energy-exchange
diagnostic; its meaning is method-specific. None by itself proves that all
slow configurations have been visited. Controls can also alter time
correlations, which matters when the target is a transport coefficient.

## From a trajectory to an estimate

For stationary samples $A_j$, the joint statistics do not change when the
sample indices are shifted together. Let $C_\ell$ be the covariance between
samples separated by $\ell$ saved intervals. In terms of deviations
$\delta A_j=A_j-\langle A\rangle$, this means
$C_\ell=\langle\delta A_j\delta A_{j+\ell}\rangle$, and $C_0$ is the variance.
Positive covariance means that deviations tend to persist with the same
sign across that interval. Expanding the variance of the sample mean gives
the finite-sample identity

$$\operatorname{Var}(\overline A)
=\frac{1}{M}\left[C_0+2\sum_{\ell=1}^{M-1}
\left(1-\frac{\ell}{M}\right)C_\ell\right].$$

Independence removes the nonzero-lag terms. Positive correlations usually
increase uncertainty relative to that independent-sample estimate. The
correlation time depends on the observable: temperature may settle long
before density, molecular orientation, or a phase change is sampled.

A practical check divides an equilibrated trajectory into $B$ equal blocks,
each long compared with the relevant correlation time. If their means are
approximately independent and have sample standard deviation $s_b$, estimate
the standard error of the overall mean as $s_b/\sqrt B$. Increase block
length to look for a stable estimate while retaining enough blocks to judge
its variability. If neither condition can be met, more simulation is needed.
A smooth running mean alone does not establish a small uncertainty.

## Practice plan

Use one argon parameterization and density for the initial NVE and NVT
comparison. Changing the model or density at the same time would obscure
what the thermostat changes.

1. Establish the time-step and force checks of
   [Molecular Dynamics](ch10-classical-md.md) without heat or pressure control.
2. Prepare an NVT state. Record target temperature, coupling parameters,
   degrees of freedom, initialization, and any random seeds. Inspect the
   kinetic-energy mean and distribution, not only the last temperature.
3. Choose and justify an equilibration interval. Estimate uncertainty from
   the remaining trajectory using sufficiently long blocks, and repeat from
   independent initial conditions when feasible.
4. For NPT, additionally record the pressure convention, cell degrees of
   freedom, mean volume, and volume fluctuations. Check the supported stress
   evaluation and input pressure units before starting.
5. Compare means within statistical uncertainties and separately study
   time-step and coupling-parameter effects. For transport, check whether the
   control scheme perturbs the time correlation being measured.

The reference fragments below illustrate several controls, not instructions
to combine them into one run. Choose the ensemble from the physical question
before choosing the corresponding software components.

## Control components

There is no `NVTDriver` or `NPTDriver`. The ensemble is assembled from
components attached to the one `cpu::md::MD` driver, each of its own kind:

| component | kind | what it does |
|---|---|---|
| `VelocityVerlet` | Integrator | symplectic time stepping (the NVE core) |
| `NoseHoover` | Thermostat | deterministic single-chain canonical thermostat |
| `FixLangevin` | Thermostat | stochastic friction + random kick (also writes Force) |
| `FixCSVR` | Thermostat | Bussi stochastic velocity rescaling (canonical, with a conserved quantity) |
| `Berendsen` | Thermostat | weak coupling; for equilibration, not canonical |
| `Barostat` | Barostat | Berendsen isotropic pressure coupling |
| `NoseHooverNH` | Integrator | MTK integrator that *is* thermostat + barostat + integration in one |
| `ParrinelloRahmanNPT` | Integrator | the same with a full cell matrix, so the cell may shear |

`cpu::md::MD` requires *something* that produces forces and *an* integrator,
and it schedules each component at the phase its physics belongs to (thermostat
half-steps interleave with the velocity-Verlet kicks; the Berendsen barostat
runs at `end_of_step` after the global reductions). You compose the ensemble;
the driver sequences it.

One consequence worth stating up front: **most thermostats need a separate
integrator.** `NoseHoover`, `FixLangevin`, and `FixCSVR` each thermostat an
existing NVE trajectory, so you pair them with `VelocityVerlet`.
`NoseHooverNH` and `ParrinelloRahmanNPT` are the exceptions — they hold
integration, thermostat and barostat in one Trotter splitting, so they *replace*
`VelocityVerlet` and are registered as the integrator.

## Ensemble configurations

The categorical setters on `cpu::md::MD` are the primary API:
`set_integrator` (singular — one integrator), `set_thermostat` and
`set_barostat` (plural — each call appends), plus the shared `set_evaluator`,
`set_neighbor`, `set_thermo`. A component with no categorical setter of its
own — `InitVelocity` below, for instance — is bound with the explicit
`sim.on(phase).add(component, order)`. There is no bare `sim.add(...)`: the
phase is always either implied by a setter or written out.

Every number is in the unit style of the run. The default is the reduced `lj`
style. The NVE and NVT snippets use `metal` (eV, Å, ps, K), the pressure
snippets `real` (kcal/mol, Å, fs, K, atm).

### NVE — the baseline

No thermostat, no barostat. This is [Molecular Dynamics](ch10-classical-md.md)'s run,
restated as the reference point:

```cpp
using namespace ATV;

auto frame = make_fcc_argon(4, /*a=*/5.32);   // 256 Ar atoms, Å

cpu::md::MD sim;
sim.set_units("metal");                       // eV, Å, ps, K, bar
sim.on(md::Phase::initial_integrate)
   .add(cpu::md::InitVelocity{100.0, /*seed=*/42u}, /*order=*/-999);
sim.set_evaluator(cpu::PairLJCut{/*eps=*/0.0104, /*sigma=*/3.4, /*cutoff=*/6.8});
sim.set_neighbor(cpu::NeighborList<>{6.8, 0.3});
sim.set_integrator(cpu::md::VelocityVerlet{/*dt [ps]=*/0.004});
sim.set_thermo(100);
sim.build();
sim.run(frame, 10000);
```

### NVT with Nosé-Hoover — canonical, deterministic

Add a `NoseHoover` thermostat via `set_thermostat`. Its constructor is
`(T_start, tau_T, dt)`: the target temperature, the coupling time
constant (LAMMPS `Tdamp` — how quickly the bath responds), and the time
step.

```cpp
sim.set_integrator(cpu::md::VelocityVerlet{0.004});
sim.set_thermostat(cpu::md::NoseHoover{/*T=*/100.0, /*tau_T=*/0.2, /*dt=*/0.004});
```

Nosé–Hoover couples motion to a deterministic auxiliary variable whose
evolution responds to a kinetic-energy deviation from the target. This
single-chain thermostat publishes no conserved quantity. For Nosé–Hoover chains
with an extended energy in `frame.meta.get(kConserved)`, use `NoseHooverNH` with
`tau_P = 0`. A small drift is not proof of canonical sampling or adequate
exploration of configuration space.

Deterministic control avoids explicit random forcing, but it does not
guarantee an unperturbed vibrational spectrum or bitwise agreement across
hardware and parallel decompositions. Check the observable and the sampling
behavior before choosing a coupling scheme for production.

A linear temperature ramp — anneal from `T_start` to `T_stop` over a run — is
opt-in through one setter, mirroring LAMMPS `fix nvt temp Tstart Tstop`:

```cpp
auto nh = cpu::md::NoseHoover{300.0, 0.2, 0.004};
nh.set_ramp(/*T_stop=*/100.0, /*nfirst=*/0, /*nlast=*/10000);
sim.set_thermostat(std::move(nh));
```

### Rigid-body NVT

[`RigidNVT`](../user-guide/python.md#rigid-bodies-at-constant-temperature)
uses separate Nosé–Hoover chains for translation and rotation following
Kamberaj et al. (JCP **122**, 224114, 2005). For $B$ bodies including $b$
linear ones, the two mean kinetic-energy targets are $3B k_B T/2$ and
$(3B-b)k_B T/2$. The thermodynamic temperature instead uses the usual
centre-of-mass subtraction,

$$
T_\mathrm{kin} = \frac{2(K_t+K_r)}{(6B-b-3) k_B}.
$$

A dimer and a nonlinear trimer have six translational and five rotational
modes. Their reported temperature divides by eight modes. The distinction
matters most for small samples. The inertia pseudoinverse drops moments
below $10^{-7}$ of the largest. The rotational bath also omits moments
smaller than $10^{-7}$ in run mass times length squared.

Each step sums atomic force and torque about the centre of mass, applies a
half kick, then scales the momenta with the old chain rates. The rigid
drift uses the NO_SQUISH split (Miller et al., JCP **116**, 8649, 2002).
For a principal unit vector $e_k$, the Hamiltonian
$(L\cdot e_k)^2/(2I_k)$ keeps both the laboratory angular momentum $L$
and $e_k$ fixed. Rotate the other two axes through
$\delta (L\cdot e_k)/I_k$. Apply half steps about axes 3 and 2, a full
step about 1, then the reverse half steps, skipping only zero moments.
This implements the quaternion rotation directly on the body axes.

Advance both chains once with fixed post-drift kinetic energies, evaluate
forces on the reconstructed sites and scale momenta with the new rates
before the final half kick. The two force reductions and site reconstruction
cost linear time in the number of atoms. Each body needs one inertia
diagonalization at setup and at most five rotations per step.

### NVT with CSVR — canonical, stochastic, with a conserved quantity

The Bussi canonical-sampling-through-velocity-rescaling thermostat is
`FixCSVR(T_start, tau, dt, seed)`. It rescales all velocities once per step by
a single stochastic factor chosen to drive the kinetic energy toward its
canonical target *with the correct fluctuations*, and — unlike Berendsen
rescaling — it carries a conserved quantity (accumulated in
`frame.meta.get(kConserved)`), so it genuinely samples the canonical ensemble.

```cpp
sim.set_integrator(cpu::md::VelocityVerlet{0.004});
sim.set_thermostat(cpu::md::FixCSVR{/*T=*/100.0, /*tau=*/0.1,
                                    /*dt=*/0.004, /*seed=*/12345u});
```

**Groups and streaming velocity.** `FixCSVR(T, tau, dt, seed, types, bias)`
thermostats only the atoms whose force-field type is listed, with
`N_f = 3 N_g − 3 −` the constraints those atoms own (LAMMPS `fix temp/csvr`
on a group). With `ATV::md::TemperatureBias::Com` the temperature is measured
relative to the group's centre-of-mass velocity and only that peculiar part is
rescaled (LAMMPS `fix_modify temp` with a `compute temp/com`): a field-driven
species keeps its drift. Several instances, one per species and each with its
own seed, may be registered on one driver; they share the frame's
`kThermostatEnergy` bookkeeping. The same class exists as `cuda::md::FixCSVR`
and draws the same random numbers.

```cpp
using ATV::md::TemperatureBias;
sim.set_thermostat(cpu::md::FixCSVR{420.0, 0.1, 0.001, 11u, {19}, TemperatureBias::Com});
sim.set_thermostat(cpu::md::FixCSVR{420.0, 0.1, 0.001, 12u, {13, 14, 15, 16, 17}, TemperatureBias::Com});
```

CSVR provides a canonical velocity-rescaling scheme. Even if the rescaling
random numbers depend only on `(seed, step)`, trajectories need not be
bitwise identical across MPI decompositions: force reductions and other
floating-point operations can change their rounding order. Test ensemble
statistics separately from random-stream and bitwise reproducibility.

### NVT with Langevin — canonical, stochastic, force-based

`FixLangevin(T_start, T_stop, damp, dt, seed)` applies a per-atom Stokes drag
plus a fluctuating random kick that together satisfy the
fluctuation-dissipation theorem. Note the **five** arguments: pass
`std::nullopt` as `T_stop` for a constant-temperature run (the ramp form uses a
temperature with `set_run_span`).

```cpp
sim.set_integrator(cpu::md::VelocityVerlet{0.004});
sim.set_thermostat(cpu::md::FixLangevin{/*T_start=*/100.0, /*T_stop=*/std::nullopt,
                                        /*damp=*/0.1, /*dt=*/0.004,
                                        /*seed=*/0xDEADBEEFu});
```

Langevin's kind is `Thermostat`, but because it *writes additive forces*
into `fx/fy/fz` its `provides_force()` is true — which means a *pure*
Langevin run (free diffusion in a box, no pair potential at all) still
satisfies the driver's "something must produce forces" check. Pick Langevin
when you want trajectories from different seeds to be *independent* canonical
samples — useful for free-energy estimators or for hopping out of metastable
wells. Attach one thermostat per group of atoms: `set_thermostat` appends, and
the driver does not refuse a second one.

### NPT — thermostat plus barostat

For NPT, combine a thermostat with the Berendsen `Barostat(P_target, tau_P,
dt, bulk_modulus=10.0)`. Pressure is in the run's LAMMPS pressure unit
(`units real`: atm, `units metal`: bar; LAMMPS-standard sign, positive ⇔
compressive), and so is `bulk_modulus` (LAMMPS `modulus`, default 10).

```cpp
sim.set_units("real");                       // fs, K, atm
sim.set_integrator(cpu::md::VelocityVerlet{4.0});
sim.set_thermostat(cpu::md::NoseHoover{100.0, 200.0, 4.0});
sim.set_barostat  (cpu::md::Barostat{/*P [atm]=*/1.0, /*tau_P=*/2000.0, /*dt=*/4.0});
```

`Barostat` reads `frame.meta.get(kStress)` and
`frame.meta.get(kStressKinetic)` to compute the internal pressure; it declares
`requires_system_stress()`, so the force styles accumulate the virial, and the
kinetic part is written every step by MD's `KineticEnergy`. It rescales the box edges and all owned atoms by the Berendsen
dilation factor each `end_of_step`. Berendsen relaxes pressure smoothly but
does *not* produce a rigorous NPT distribution — for production NPT
statistics, prefer the MTK integrator below.

### Extended-system NPT

`NoseHooverNH` is a Martyna-Tobias-Klein integrator that fuses velocity
integration, an M-chain Nosé-Hoover thermostat, and an NHC barostat into one
Trotter step. It **replaces** `VelocityVerlet` / `NoseHoover` /
`Barostat` and is set as the *integrator*:

```cpp
sim.set_units("real");                    // kcal/mol, Å, fs, K, atm
sim.set_evaluator(cpu::PairLJCut{0.2381, 3.4, 6.8});
sim.set_neighbor(cpu::NeighborList<>{6.8, 0.3});
sim.set_integrator(cpu::md::NoseHooverNH{
    /*T_target*/ 100.0,
    /*tau_T*/ 200.0,
    /*P_target*/ 1.0, // atm
    /*tau_P*/ 2000.0,
    /*dt*/ 4.0});
sim.set_thermo(100);
```

The first five constructor arguments (`T_target`, `tau_T`, `P_target`, `tau_P`,
`dt`) are required. `tau_T = 0` turns the thermostat off (NPH) and `tau_P = 0`
the barostat (NVT). The rest have defaults (`drag = 0`, `mtchain = mpchain =
3`, `couple_axis = {true,true,true}` for isotropic coupling, no `T_stop` and so
no ramp). With the barostat on it declares
`requires_system_stress()`. It writes the full MTK
extended Hamiltonian to `frame.meta.get(kConserved)` — the flat trace of *that*
quantity is the rigorous correctness check for an NPT run. Pass `couple_axis`
to barostat individual axes (e.g. `{false,false,true}` for uniaxial), and use
`set_run_span` with `T_stop` for a temperature ramp.

### The `set_nvt` shortcut

For the common canonical case, `set_nvt` bundles integrator + thermostat into
one call, mirroring LAMMPS `fix nvt`:

```cpp
sim.set_nvt(cpu::md::NVT(/*dt=*/0.004, /*T=*/100.0, /*tau=*/0.1,   // metal: ps
                         cpu::md::NVT::Thermostat::CSVR, /*seed=*/12345u));
```

It expands into `VelocityVerlet{dt}` plus the chosen thermostat
(`NVT::Thermostat::NoseHoover` or `CSVR`), each with its correct phase
bindings — exactly the two explicit calls, so it composes with `set_evaluator` /
`set_neighbor` and even with a DFT evaluator on the force phase the same way.

## Controls and force models

Every ensemble in this chapter was built on classical `PairLJCut` forces, but
nothing in the thermostat or barostat touches the force *source*. Replace the
pair potential with an `RHF` on the force phase and every line about
temperature control stays exactly as written — that is **ab
initio molecular dynamics in the canonical ensemble**. Pressure control needs an
electronic evaluator that writes a stress:

```cpp
cpu::md::MD aimd;
aimd.set_units("metal");                                       // eV, Å, ps, K
aimd.set_integrator(cpu::md::VelocityVerlet{0.0005});          // 0.5 fs
aimd.set_thermostat(cpu::md::NoseHoover{300.0, 0.1, 0.0005});  // NVT, unchanged
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
rhf.set_predictor(3);
aimd.on(md::Phase::force).add(std::move(rhf));                 // quantum forces
aimd.build();
aimd.run(frame, n_steps);
```

The thermostat does not know, and does not care, whether the forces it is
regulating came from a Lennard-Jones cutoff or a converged Kohn-Sham
calculation. This is the same "swap the evaluator, keep the loop" invariant
of [Comparing Models](ch15-cross-method.md). Learn the ensembles once, on cheap
classical forces; apply them unchanged to any level of theory.

## Interpreting the diagnostics

After equilibration, compare the mean kinetic temperature with the reservoir
temperature using its estimated standard error. For NPT, inspect pressure
and volume together. A fixed percentage is not a universal statistical
tolerance: the expected uncertainty depends on correlation, run length,
system size, and the estimator.

Check fluctuations as well as means. The classical kinetic prediction
$\sqrt{\operatorname{Var}(T_{\mathrm{inst}})}/T=\sqrt{2/f}$ applies to the
canonical momentum distribution with the specified degrees of freedom.
It does not state that every observable's fluctuations scale the same way,
particularly near a phase transition.

When a component reports an extended conserved quantity, examine its
time-step dependence rather than demanding an exactly flat discrete trace.
Drift can indicate inadequate resolution, force or stress inconsistency,
or an implementation problem; it does not identify a unique cause.
`FixCSVR`, `NoseHooverNH` and `ParrinelloRahmanNPT` write their conserved
quantity to `kConserved`; the thermo keyword `econserve` prints it. `Berendsen`
writes a sum there that is not conserved.

Separate three questions in the report: are the mean and fluctuations
consistent with the intended distribution, is numerical error controlled,
and has the trajectory explored the configurations relevant to the observable?

## Ensemble validation

An external comparison should match the potential, cutoff treatment, state,
constraints, estimator definitions, and numerical settings. Agreement of
individual stochastic trajectories is neither expected nor required. Compare
equilibrated distributions and means with quantified uncertainty, and use
independent initial conditions where practical.

A shared algorithm name does not guarantee identical scheduling or conventions.
Treat any quoted percentage threshold as belonging to its documented case,
not as a general definition of correct ensemble sampling.

## Reference provenance

`regressions/test_ensemble.py` compares the mean and variance of samplers with
the exact values of their ensembles, and `regressions/test_conservation.py`
checks the conserved energy of runs without a thermostat. A recorded comparison
with LAMMPS for the Lennard-Jones fluid is in
[`lj-lammps`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/benchmarks/compare/lj-lammps).

## Further reading

- G. Bussi, D. Donadio, and M. Parrinello, *Canonical sampling through velocity
  rescaling*, J. Chem. Phys. 126, 014101 (2007), DOI: 10.1063/1.2408420.
  The [authors' manuscript](https://arxiv.org/abs/0803.4060) explains the
  stochastic rescaling method and its diagnostic quantity.
- The official [LAMMPS thermostat guide](https://docs.lammps.org/Howto_thermostat.html)
  describes temperature estimators and control choices. Use its conventions
  as a comparison reference, not as an Atomiverse API specification.

## Questions for reflection

Why does a mean of 300 K not prove canonical sampling? Why can adding more saved frames leave the uncertainty of the mean almost unchanged?
