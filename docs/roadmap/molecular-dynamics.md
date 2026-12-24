# Molecular Dynamics

Tutorial: [MD](../tutorial/ch10-classical-md.md) · [ensembles](../tutorial/ch11-ensembles.md) · [vibrations](../tutorial/ch14-vibrations.md).

`cpu::md::MD` / `cuda::md::MD`. NVE/NVT/NPT on both backends. Legend:
[Roadmap index](index.md). Electrode Components:
[Electrodes](electrodes.md).

## 0. CUDA precision modes

| Mode | Force math / mesh / FFT | Coordinates | Integration, v, m | Energy, virial | Forces |
| ---- | ----------------------- | ----------- | ----------------- | -------------- | ------ |
| `double` (default) | FP64 | FP64 | FP64 | FP64 | 64-bit fixed point |
| `mixed` | FP32 | FP32 + FP32 correction | FP64 | FP64 | 64-bit fixed point |
| `single` | FP32 | FP32 | FP32 | FP64 | 64-bit fixed point |

`ATV_CUDA_PREC_MODE` selects the mode; `mixed` follows OpenMM's mixed
precision. A force outside the fixed-point range (|F| ≥ 2.2·10⁶ eV/Å, or
NaN) stops integration and is reported with atom tag and step.

The full single-GPU CUDA unit gate passes in `double`, `mixed` and
`single` on NVIDIA GH200 and A100; tests that need multiple GPUs or a peer
device are skipped on one GPU. The AMD MI250X audit at `6ca23535d` recorded
failures in both reduced modes. Verification of the fixes on HIP remains open.

## 1. Integrators and thermostats

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Velocity Verlet | ✓ | ✓ | |
| rRESPA (LAMMPS `run_style respa`) | ◐ | ◐ | `MD::set_respa(ATV::md::Respa({n1, ...}).set_level(term, level))` (Python `MD.set_respa(loop, levels)`), same schedule, event order and placement rule on both backends (`core/respa.h`): LAMMPS `Respa` levels and defaults, per-level forces, energy and virial. Single rank / single GPU (CUDA: the level walk is captured into the step graphs; fixed-point level sums are exact). `VelocityVerlet` (`fix nve`) and `NoseHooverNH` (`fix npt`/`nph`) step on every level, `FixEfield` acts on the outermost level, end-of-step thermostats (`FixCSVR`) act once per step on the summed forces; any other integrate- or force-phase fix is refused at the first run. Matches LAMMPS `run_style respa 2 4 dihedral 2` NVE, NPH and NPH + `fix efield` in real units ([units parity](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/compare/lammps-units/lammps_units.cpp)) |
| Langevin (Schneider–Stoll) | ✓ | ✓ | Not BAOAB/GJF |
| Brownian dynamics | ✓ | ◐ | CUDA: device kernel; CPU-only build throws `brownian_integrate`. Einstein ⟨r²⟩=6Dt pin stays the CPU regression |
| Nosé–Hoover (single chain) | ✓ | ✓ | Standalone NVT |
| Nosé–Hoover chain (M-chain) | ✓ | ✓ | Inside MTK NPT only |
| Bussi / CSVR | ✓ | ✓ | `FixCSVR(T, tau, dt, seed[, types, bias])`, LAMMPS `fix temp/csvr`: whole system or a type group (`types`, Frame `kAtom_type`), bias `None` (`compute temp`) or `Com` (`compute temp/com`: rescale relative to the group COM velocity, group momentum kept); N_f = 3N_g − 3 − constraints owned by group atoms (`ConstraintProvider::count_constraints_by_type`, LAMMPS `FixShake::dof(igroup)`); several instances per driver (plural thermostat slot). Both backends draw R₁ and χ²(N_f−1) from one counter-keyed stream (`core/csvr.h`, splitmix64 + Box–Muller + Marsaglia–Tsang), so CPU and CUDA runs agree step by step; `kThermostatEnergy` accumulates −ΔK over every instance and `kConserved = E + K + kThermostatEnergy`. CUDA: two kernels per step, no host sync, graph-capturable, single GPU; `conserved` is assembled from the step's `energy`, so it is meaningful on the steps whose energy is evaluated (thermo / recorder cadence). Unit tests: noise moments, α² limits, group/bias/DOF, canonical K sampling (CPU); CUDA vs CPU one-to-25-step parity incl. three COM-biased species groups; pytest CPU ⇄ CUDA parity through `MD`. No LAMMPS pin (different RNG; the regression runner is retired) |
| DPD thermostat | ◐ | ○ | No external pin; self-pinned case removed |
| NVELimit | ✓ | ✓ | Displacement cap |
| Linear momentum removal (LAMMPS `fix momentum N linear 1 1 1`) | ✓ | ✓ | `ZeroMomentum(every)`; CPU removes it when the MD step is a multiple of `every` (LAMMPS `ntimestep % nevery`) and rejects `every <= 0`. Python `md.ZeroMomentum` (CPU) and the CPU MPI launcher (wire ID 44); CUDA is C++ only. Unit tests: CPU cadence, CUDA momentum zeroing |
| Fifth-order Gear predictor–corrector | ◐ | ◐ | `GearPC(dt)`: six-value Nordsieck history on the first-order system (r, v), Gear's corrector 95/288, 1, 25/24, 35/72, 5/48, 1/120 (`core/gear_pc.h`); one force evaluation per step at the predicted positions; history follows spatial sorting by tag. Zero start for the third-and-higher derivatives (one-time transient, ~40 steps). Refuses spatial decomposition and holonomic constraints. Unit tests: global error falls as dt⁶, the corrector is the Nordsieck form of fifth-order Adams–Moulton, the component reproduces the core law in metal units. Python `md.integrator.GearPC(dt, thermostat, device="cpu"\|"cuda")`; not on the task wire. No external pin. CUDA: `cuda::md::GearPC`, history and thermostat scalars on the device, no host read inside the step; a run on unchanged inputs continues the history (the CPU restarts at every run); single GPU. Unit tests (`test_cuda_gear_pc`): 40-step trajectory of a driven NaCl melt equals the CPU's to 1e-9 for every thermostat, chunked and graphed runs equal the eager one |
| Gaussian isokinetic / flow / transverse thermostats | ◐ | ◐ | `GaussThermostat{kind, T, axis}` inside `GearPC` (Petravic & Delhommelle, JCP 118, 7477 (2003), eqs. 9–11): v̇ = F/m − α w, α = Σ m w·a / Σ m w² with the total force (an applied field included); `Kinetic` barycentric (3N − 3 dof), `Flow` species-peculiar along the field axis (3N − 2 − n_species), `Transverse` field axis free (2N − 2); the corrector's truncation drift is projected out and published (`constraint_drift`). Unit tests: α against eqs. 9–11, each constrained temperature (measured independently) exact to 1e-12 for 200 steps of a 0.5 V/Å field on Tosi–Fumi NaCl with every-step re-sorting. Python `md.thermostat.GaussThermostat`. CUDA: the same parameter object inside `cuda::md::GearPC` (flow: at most 8 species); each constrained temperature exact to 1e-12 over 40 steps of the 0.5 V/Å field |
| Configurational Nosé–Hoover thermostat | ◐ | ◐ | `ConfigurationalThermostat{T0, Q}` inside `GearPC`, eqs. 12a–c: ṙ = v + (ξ/T0) ∂T_C1/∂r, ξ̇ = −Q (T_C1 − T0)/T0, T_C1 from the curvature protocol (observables: configurational temperature). Unit test: drives T_C1 of a NaCl melt from its free 1080 K to 700 K and 1500 K targets within 10 %. Python `md.thermostat.ConfigurationalThermostat`. No external pin; the equilibrium T_conf = T_kin gate is open. CUDA: inside `cuda::md::GearPC`, ξ and T_C1 against the CPU in the trajectory test |

## 2. Barostats and ensembles

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| NVE / NVT / NPT | ✓ | ✓ | |
| NPH (LAMMPS `fix nph`) | ✓ | ✓ | `NoseHooverNH` with `tau_T = 0` (CUDA: orthorhombic; t0 read once at build, then graph-capturable): FixNH without the atom thermostat, barostat chain at the starting temperature (or `T_target` as `ptemp`); takes an outside thermostat (`fix nph` + `fix temp/csvr`). Steps match LAMMPS `fix nph iso` in lj, real and metal units ([units parity](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/compare/lammps-units/lammps_units.cpp)) |
| MTK NPT (diagonal) | ✓ | ✓ | `NoseHooverNH` (LAMMPS `fix npt`); CUDA orthorhombic, with PME or Ewald reciprocal virial |
| Parrinello–Rahman NPT (full cell) | ✓ | ○ | CPU full-cell LJ regression; general-cell neighbor lists and spatial decomposition |
| Surface-tension NPT | ✓ | ○ | Semi-isotropic |
| Berendsen barostat | ✓ | ✓ | Protocol reproduction — not for sampling |
| Temperature ramp | ✓ | ✓ | |

CPU `Box` uses lattice vectors in columns (`r = H s`) and supports general
triclinic cells. Neighbor construction, fractional spatial decomposition and
periodic halo images support both single-rank and MPI execution, including
shear changes and multiple images of the same atom. LJ, EAM and SW+LJ tilted
initial/one-step states are compared with LAMMPS; general cell matrices and
self-image multiplicity have direct tests. The 800-step PR-NPT LJ regression
also passes. These checks do not establish every potential/barostat combination;
GPW and slab Ewald retain orthorhombic restrictions.

Image flags follow LAMMPS `Domain::pbc` on both backends: every wrap of atom
state (CPU rebuild wrap, SLLOD and the MC translate move; CUDA velocity
Verlet, NVE limit, MTK NPT, SLLOD, Brownian and the `sd` / `cg` / `lbfgs`
minimizer steps) adds the lattice translation to `image`, so
\(r + H\,\mathrm{image}\) is continuous and is what a retrieved Frame carries
(unwrapped transport, `FixEfield` energy). A rejected MC move and an L-BFGS
Armijo rollback restore the images they changed. Each image component is an
`ImageInt` (int32) on both backends, so a run may cross the cell ±2³¹ times
per axis; LAMMPS data files and molpy frames carry `ix/iy/iz` in and out
exactly.

On CUDA a plan whose integrator tilts the cell (SLLOD yz/xz/xy) dispatches the
general-cell pair, neighbor and mask kernels from the first step. Both
backends decide a Verlet rebuild with LAMMPS `Neighbor::check_distance`'s box
check: the half-skin trigger shrinks by the motion of the cell corners since
the last build (`core/neighbor_check.h`), and a cell change that alone
consumes the skin rebuilds; on CUDA the decision is the device skin gate, so a
deforming cell no longer rebuilds every step.

The CUDA cluster-pair CSR is reserved at build (the larger of twice the
measured first list and a liquid estimate: the Minkowski sum of two cluster
boxes, 1.5x the 32/ρ cube edge, and the search ball). A rebuild that outgrows
it never truncates: it empties the list and raises `ForceFault::kCapacity`,
freezing the state before the faulting step's neighbor phase. When the host
observes the fault (non-blocking, every 64 steps) the error path regrows the
CSR and the packed tiles of its consumers in place (`grow_reserve`, required
entries + 25 %), forgets every step graph and finishes that step from the
frozen state; frames captured while frozen are void and never reach a
consumer, so the continued run is bitwise the run that never overflowed
(`MD.RunRegrowsAnOutgrownNeighborReserveExactly`). rRESPA runs and the
multi-GPU host cadence report the fault instead.

CUDA MD is run-to-run deterministic on one GPU and build: forces accumulate
in 64-bit fixed point (2⁻³²) and PME spreads charges into a 64-bit
fixed-point mesh (2⁻⁴⁴ e, overflow raises `kAccumulation`) decoded once per
step, so neither depends on atomic arrival order. Block-partial reductions of
scalars (kinetic energy, thermostat sums, virial) still add per-block partials
atomically in double; a thermostat that rescales from such a sum can differ
in the last bits between runs. Measured on an RTX 5090 (`md.residency`, two
runs each): `lj-nve`, `ion-pme`, `ethane-rattle` and `water-settle`
end with bitwise-identical positions and velocities (the reported kinetic and
potential sums differ in the last ulp; before the fixed-point mesh `ion-pme`
and `ethane-rattle` trajectories diverged), while `lj-nh` diverges through
its Nosé–Hoover kinetic-energy sum. `perf ab` of the fixed-point mesh against
the double-atomic one (4 rounds): ion-pme 1.019 [1.012, 1.027],
ethane-rattle 1.004 [0.998, 1.010], water-settle 1.007 [0.987, 1.023], all
verdict unchanged. `water-settle` now runs on the default reserve (3000
steps, no override).

CPU MD uses one Runtime rebuild sequence and explicit periodic ghost rows for
both serial and MPI execution. Frame owns row extents; neighbor consumers
declare interaction coverage independently of skin and communication reach.
The [LJ CPU benchmark](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/compare/lj-lammps/README.md) compared
the same input against LAMMPS at 10,648 and 103,823 atoms (Apple M4,
2026-10-19): the tested loop meets the performance target, while communication category
parity remains open. This does not establish parity for other potentials or
cluster hardware.

## 3. Constraints and virtual sites

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| SHAKE / RATTLE | ✓ | ✓ | Force-level SHAKE and position/velocity RATTLE; bond and 1–3 distance constraints, DOF removal and six-component constraint virial (including initialization); RATTLE adds tangent-velocity projection. MPI on CPU, graph capture on single-GPU CUDA. C++ and Python `MD.set_observer` |
| SETTLE | ✓ | ✓ | Three-site rigid water; one thread per water on CUDA (single GPU) |
| Virtual sites | ✓ | ○ | Weighted3 (TIP4P), OutOfPlane3 (TIP5P) |
| LINCS | ✓ | ○ | `FixLincs(dt, tolerance, max_iter, order)`: the SHAKE/RATTLE rule set (bonds, 1–3 distances), cluster table, DOF removal, six-component virial and MPI route, with RATTLE's position and velocity stages solved by the matrix expansion of Hess et al., J. Comput. Chem. 18, 1463 (1997), iterated to the tolerance; a cluster whose expansion does not converge throws. Task wire ID 43; Python `MD.set_observer` on CPU. Unit tests: held distances, momentum, tangent velocities, converged positions/velocities/virial equal to RATTLE, run-zero virial in every unit style. No external pin; multi-rank runs untested |
| General rigid bodies | ○ | ○ | |

## 4. Nonequilibrium

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Constant E-field | ✓ | ◐ | `FixEfield` (LAMMPS `fix efield`, constant path): \(F = qE\), field in V/Å; \(U = -\sum q\,E\cdot r^u\) through the image flags (orthorhombic and triclinic), no virial (LAMMPS `fix_modify virial` default off). CUDA `cuda::md::FixEfield`: device-only, graph-capturable; unit tests vs analytic and CPU on a charged pair, no external pin. Wire ID 38; Python `FixEfield` via `MD.set_evaluator` on CPU and CUDA |
| Oscillating E-field | ✓ | ○ | |
| Constant-force pull | ✓ | ○ | |
| Constant-velocity pull (SMD) | ◐ | ○ | No external pin; self-pinned case removed |
| Uniaxial Deform | ✓ | ✓ | `Deform(Mode::erate` or `Mode::trate, rate, dt, axis)` on both backends: one axis, remap x (the axis row of the cell and the coordinates scale together, so tilted cells keep fractional coordinates), no shear; CUDA unit test vs CPU on a tilted cell; neither backend's `Deform` is exposed to Python |
| NVT SLLOD (`fix nvt/sllod` + `fix deform erate`, remap v) | ◐ | ◐ | `NvtSllod`, one direction per run (x y z yz xz xy), constant engineering rate, upper-triangular cell, Nosé–Hoover chain of length `tchain` (default 1, the LAMMPS `fix nvt/sllod` default; FixNH order with the carried peculiar temperature), LAMMPS `flip yes` box flip when a tilt passes half its box length (decided at end_of_step, executed at the next pre_exchange with `Domain::image_flip`; on CUDA both on the device). Same scalar laws on both backends (`core/sllod_flow.h`); unit tests: the chain against a transcription of `FixNH::nhc_temp_integrate`, CUDA vs CPU one step and an eight-step `tchain = 3` run (chain variables, unwrapped state), the flip on both backends, and an LJ shear across the flip whose per-step energy and forces equal a freshly built list (CPU) and the CPU run (CUDA). `PressureSeries` writes the six-component −P (lab-frame kinetic, LAMMPS default thermo) for one continuous run. Python: `NvtSllod(..., tchain=1)` + `MD.set_pressure_series` (CUDA). No external pin |
| Lees–Edwards / heat flux | ○ | ○ | |

## 5. Ab initio MD

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| HF BOMD | ✓ | ◐ | CUDA: STO-3G s/p RHF only |
| KS BOMD (Gaussian) | ✓ | ○ | |
| GPW BOMD | ✓ | ○ | Γ pinned; multi-k / UKS / smear reachable, not separately pinned |
| PW BOMD | ✓ | ○ | Foothold |
| AM1 BOMD | ◐ | ○ | AM1 forces pinned; no external-pinned MD case (self-pinned case removed) |
| DFTB / xTB MD | ◐ | ○ | Via forces → MD; forces pinned, no external-pinned MD case (self-pinned DFTB2 MD cases removed) |
| CPMD (GPW) | ✓ | ○ | eNH; multi-k / UKS |
| Second-gen CPMD | ✓ | ○ | ASPC + partial SCF; OT variants |
| XL-BOMD | ✓ | ○ | Incl. linearized F/σ |

## 6. Nuclear quantum / nonadiabatic

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| PIMD skeleton | ✓ | ○ | Ring springs + IdentityReplication |
| RPMD / PILE / contraction | ○ | ○ | |
| FSSH / Ehrenfest | ○ | ○ | NAC vectors ship; no dynamics consumer |

## 7. Vibrations

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| FD Hessian (`cpu::vib::Hessian`) | ✓ | ○ | 6N central; any force evaluator |
| Normal modes / RRHO thermochem | ✓ | ○ | |
| Method analytic Hessian | — | — | See [HF](hartree-fock.md) / [DFT](dft.md); not this generic path |
| FD phonons / DFPT | — | — | See [DFT §5](dft.md#5-periodic-response-and-analysis) |
