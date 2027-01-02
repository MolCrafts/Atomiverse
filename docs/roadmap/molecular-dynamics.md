# Molecular Dynamics

Tutorial: [MD](../tutorial/ch10-classical-md.md) · [ensembles](../tutorial/ch11-ensembles.md) · [vibrations](../tutorial/ch14-vibrations.md).

`cpu::md::MD` / `cuda::md::MD`. NVE/NVT/NPT on both backends. Legend:
[Roadmap index](index.md). Electrode Components:
[Electrodes](electrodes.md).

## 0. CUDA precision modes

| Mode | Force math / mesh / FFT | Coordinates | Integration, v, m | Energy, virial | Forces |
| ---- | ----------------------- | ----------- | ----------------- | -------------- | ------ |
| `double` (default) | FP64 | FP64 | FP64 | FP64 | 64-bit coarse + 64-bit residual (38 extra fractional bits, [cosine and GAFF replay](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/forcefield/small-force-resolution/REFERENCE.md), [✓ PPPM replay](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/longrange/pppm/REFERENCE.md#single-rank-ik-pppm)) |
| `mixed` | FP32 | FP32 + FP32 correction | FP64 | FP64 | 64-bit fixed point |
| `single` | FP32 | FP32 | FP32 | FP64 | 64-bit fixed point |

`ATV_CUDA_PREC_MODE` selects the mode; `mixed` follows OpenMM's mixed
precision. A force outside the fixed-point range (|F| ≥ 2.2·10⁶ eV/Å, or
NaN) stops integration and is reported with atom tag and step.

The full single-GPU CUDA unit gate passes in `double`, `mixed` and
`single` on NVIDIA GH200 and A100; tests that need multiple GPUs are
registered only where `ATV_TEST_GPUS` covers them. The single-GPU gate also passes in all three
modes on one AMD MI250X GCD with ROCm 6.3.4, and the multi-GPU tests on
four GCDs.

## 1. Integrators and thermostats

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Velocity Verlet | ✓ | ✓ | Public CPU Python MD matches LAMMPS 20250722 fix nve for unequal masses across opposite periodic crossings, a rebuild and continued runs. [NVE reference](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/nve/REFERENCE.md) |
| rRESPA (LAMMPS `run_style respa`) | ◐ | ◐ | `MD::set_respa(schedule)` with `ATV::md::Respa schedule({n1, ...})` and `schedule.set_level(term, level)` (Python `MD.set_respa(loop, levels)`), same schedule, event order and placement rule on both backends (`core/respa.h`): LAMMPS `Respa` levels and defaults, per-level forces, energy and virial. Single rank / single GPU (CUDA: the level walk is captured into the step graphs; checked fixed-point sums reject overflow at setup and during stepping, including the two-level bond and angle cases in [`forcefield/small-force-resolution`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/forcefield/small-force-resolution)). `VelocityVerlet` (`fix nve`) and `NoseHooverNH` (`fix npt`/`nph`) step on every level, constant `FixEfield` and translational `FixLangevin` act on the outermost level (Langevin requires `post_force` even with an explicit phase override, [drag, field and ramp reference](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/respa-fixes/REFERENCE.md)), end-of-step thermostats (`FixCSVR`) act once per step on the summed forces; any other integrate- or force-phase fix is refused at the first run. Matches LAMMPS `run_style respa 2 4 dihedral 2` NVE, NPH and NPH + `fix efield` in real units ([units parity](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/benchmarks/compare/lammps-units/lammps_units.cpp)) CPU extension to the outer-only rule above. Set independent `efield` and `addforce` levels for constant biases, defaulting to outermost. The charged dimer pins cover both biases and a changed load. CUDA rejects inner bias levels. [evidence](../../tests/cpu/dynamics/test_md.cpp) |
| Periodic temperature rescaling (TempRescale) | ✓ | ○ | Whole-system numeric targets, linear ramps, constraint-adjusted temperature and cumulative bath work. Local Python MD with Velocity Verlet. No bias removal or variable targets. [evidence](../../python/tests/test_md_temp_rescale.py) Berendsen weak coupling on every completed step. [evidence](../../python/tests/test_md_berendsen.py) |
| Langevin (Schneider–Stoll) | ✓ | ✓ | Not BAOAB/GJF (CPU verification covers ordinary Verlet at constant temperature and continued runs). [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/langevin) Translational Schneider–Stoll thermostat with constant or ramped targets. Verlet and outer rRESPA use the current step at setup and the step endpoint during production, including continued runs. CPU and single-GPU CUDA match the LAMMPS ramp targets. Random streams differ between backends. |
| Langevin (middle scheme) | ○ | ◐ | `cuda::md::LangevinMiddle(dt, temperature, damp, seed)`: integrator and thermostat in one component, kick - half drift - exact velocity update - half drift, constraints as with `VelocityVerlet`. C++ only, constant temperature, single GPU. [One launch against its closed form, noise moments](../../tests/cuda/dynamics/test_langevin_middle.cu) |
| Brownian dynamics | ✓ | ◐ | CUDA: device kernel; CPU-only build throws `brownian_integrate`. Einstein ⟨r²⟩=6Dt pin stays the CPU regression for free diffusion. Python `md.integrator.Brownian` on CPU supports single-rank runs. LAMMPS checks cover drift and Gaussian displacement moments. [Brownian reference](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/brownian/REFERENCE.md) The CPU MPI launcher also accepts Brownian. Gaussian draws follow tags across rank boundaries and velocities stay unchanged. Run the whole trajectory in one call. [evidence](../../python/tests/test_md_brownian.py) |
| Nosé–Hoover (single chain) | ✓ | ✓ | Standalone NVT |
| Nosé–Hoover chain (M-chain) | ✓ | ✓ | Inside MTK NPT only [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/npt/mtk.jsonl) |
| Bussi / CSVR | ✓ | ✓ | `FixCSVR(T, tau, dt, seed[, types, bias])`, LAMMPS `fix temp/csvr`: whole system or a type group (`types`, Frame `kAtom_type`), bias `None` (`compute temp`) or `Com` (`compute temp/com`: rescale relative to the group COM velocity, group momentum kept); N_f = 3N_g − 3 − constraints owned by group atoms (`ConstraintProvider::count_constraints_by_type`, LAMMPS `FixShake::dof(igroup)`); several instances per driver (plural thermostat slot). Both backends draw R₁ and χ²(N_f−1) from one counter-keyed stream (`core/csvr.h`, splitmix64 + Box–Muller + Marsaglia–Tsang), so both thermostats use the same random draws; `kThermostatEnergy` accumulates −ΔK over every instance and `kConserved = E + K + kThermostatEnergy`. CUDA: two kernels per step, no host sync, graph-capturable, single GPU; `conserved` is assembled from the step's `energy`, so it is meaningful on the steps whose energy is evaluated (thermo / recorder cadence). Unit tests: noise moments, α² limits, group/bias/DOF, canonical K sampling (CPU); CUDA vs CPU one-to-25-step parity incl. three COM-biased species groups; pytest CPU ⇄ CUDA parity through `MD`. The SHAKE mixture uses an analytic bond-length reference and group temperatures because LAMMPS draws different noise [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/csvr-equilibrium) |
| DPD thermostat | ✓ | ✓ | Ordinary pairs on one GPU. FP64 CPU and CUDA matched across 65,536 tag-keyed draws. LAMMPS 20250722 drag, noise and 32-replica temperature checks passed. See [`forcefield/dpd/REFERENCE.md`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/forcefield/dpd/REFERENCE.md). |
| Adaptive timestep | ✓ | ○ | [evidence](../../python/tests/test_md_adaptive_timestep.py) |
| NVELimit | ✓ | ✓ | Displacement cap after each half-kick. Python `NVELimit(dt, xmax)` on CPU only, without the MPI launcher. Checked against LAMMPS 22 Jul 2025. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/nve-limit) |
| Linear momentum removal (LAMMPS `fix momentum N linear 1 1 1`) | ✓ | ✓ | `ZeroMomentum(every)`; CPU removes it when the MD step is a multiple of `every` (LAMMPS `ntimestep % nevery`) and rejects `every <= 0`. Python `md.ZeroMomentum` (CPU) and the CPU MPI launcher (wire ID 44); CUDA is C++ only. Unit tests: CPU cadence, CUDA momentum zeroing |
| Linear viscous drag (LAMMPS fix viscous) | ✓ | ○ | Single-rank Verlet with FixViscous, optional type scales and continued runs. LAMMPS 20250722 replay. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/viscous) |
| Line force projection (LAMMPS fix lineforce) | ✓ | ○ | FixLineForce in single-rank Verlet, all atoms or current type. LAMMPS 20250722 startup and continuation. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/force-projection) |
| Plane force projection (LAMMPS fix planeforce) | ✓ | ○ | FixPlaneForce in single-rank Verlet, all atoms or current type. LAMMPS 20250722 startup and continuation. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/force-projection) |
| Constant force replacement (LAMMPS fix setforce) | ✓ | ○ | FixSetForce in single-rank Verlet with incoming force totals and optional type selection. [evidence](../../tests/cpu/dynamics/test_fix_setforce.cpp) |
| Recenter an unwrapped center of mass (FixRecenter) | ✓ | ○ | Local Verlet with static measured and shift groups. Cartesian run units, initial coordinates or disabled axes. [evidence](../../python/tests/test_md_recenter.py) |
| Group force averaging (LAMMPS fix aveforce) | ✓ | ○ | FixAveForce in single-rank Verlet with constant offsets, all atoms or one current type. LAMMPS 20250722. [evidence](../../tests/cpu/dynamics/test_fix_aveforce.cpp) |
| Fifth-order Gear predictor–corrector | ✓ | ✓ | `GearPC(dt)` advances (r, v) with six Nordsieck values per variable and one predicted-state force evaluation per step. The derivative history retains five samples. The value correction uses the six-sample Adams–Moulton weight 95/288. Both backends continue history on unchanged inputs and restart after edits. Single rank or GPU, no holonomic constraints. Python `md.integrator.GearPC(dt, thermostat, device=…)`, absent from the task wire. [`md/gear`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/gear) checks constant acceleration and 40 steps of Born dynamics with separate LAMMPS 22 Jul 2025 pins for predicted-state and corrected-frame energy, forces and virial. |
| Gaussian isokinetic / flow / transverse thermostats | ✓ | ✓ | `GaussThermostat{kind, T, axis}` inside `GearPC` (Petravic & Delhommelle, JCP 118, 7477 (2003), eqs. 9–11): v̇ = F/m − α w, α = Σ m w·a / Σ m w² with the total force (an applied field included); `Kinetic` barycentric (3N − 3 dof), `Flow` species-peculiar along the field axis (3N − 2 − n_species), `Transverse` field axis free (2N − 2); the corrector's truncation drift is projected out and published (`constraint_drift`). The public Gear case in [`md/gear`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/gear) covers all three axes, multiplier, drift, excluded modes, constrained temperature (1e−12 relative), zero kinetic energy rejection and the eight-species CUDA Flow limit. Python `md.thermostat.GaussThermostat`. |
| Configurational Nosé–Hoover thermostat | ✓ | ✓ | `ConfigurationalThermostat{T0, Q}` inside `GearPC`, Braga & Travis (JCP 123, 134101 (2005)): ṙ = v + ξF, ξ̇ = (Σ\|F\|² − k_B T0 Σ∇²U)/Q (sums, never their instantaneous ratio; Q in energy³·time²/length⁴), Laplacian from the curvature protocol. Unit tests: positions, velocities and ξ step for step against the core Gear law on a curvature-supplying tether, also through a negative Laplacian sum. `md.nacl-ewald` `liquid-paper-config`: 2000 + 2000 steps stable, ⟨N⟩/(k_B⟨D⟩) = 1498 K for a 1500 K target. Python `md.thermostat.ConfigurationalThermostat` (pytest: 64-ion melt to 700 K within 10 %). [`md/gear`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/gear) checks ξ and position feedback against field-free LAMMPS forces and analytic Born curvature with both feedback signs and negative Laplacian. The equilibrium T_conf = T_kin gate remains open. |

## 2. Barostats and ensembles

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| NVE / NVT / NPT | ✓ | ✓ | |
| NPH (LAMMPS `fix nph`) | ✓ | ✓ | `NoseHooverNH` with `tau_T = 0` (CUDA: orthorhombic; t0 read once at build, then graph-capturable): FixNH without the atom thermostat, barostat chain at the starting temperature (or `T_target` as `ptemp`); takes an outside thermostat (`fix nph` + `fix temp/csvr`). Steps match LAMMPS `fix nph iso` in lj, real and metal units ([units parity](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/benchmarks/compare/lammps-units/lammps_units.cpp)) [evidence](../../python/tests/test_nph.py) [evidence](../../tests/cpu/dynamics/test_md.cpp) |
| MTK NPT (diagonal) | ✓ | ✓ | `NoseHooverNH` (LAMMPS `fix npt`); CUDA orthorhombic, with PME or Ewald reciprocal virial [record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/npt/mtk.jsonl) |
| Parrinello–Rahman NPT (full cell) | ✓ | ○ | CPU full-cell LJ regression; general-cell neighbor lists and spatial decomposition |
| Surface-tension NPT | ✓ | ○ | Semi-isotropic |
| Berendsen barostat | ✓ | ✓ | Protocol reproduction — not for sampling (CPU isotropic relaxation in LJ and metal units checked against LAMMPS 22 Jul 2025). [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/berendsen) |
| Temperature ramp | ✓ | ✓ | |
| Configurational temperature in equilibrium | ✓ | ○ | ConfigurationalTemperature observer on a smooth periodic Born liquid. Canonical replicas compare the ratio of mean squared net force to mean Laplacian with kinetic temperature. The independent trimer checks force cross terms and sampling across runs. [evidence](../../python/tests/test_md_configurational_temperature.py) The [cutoff Lennard-Jones comparison](../../regressions/test_ensemble.py) includes a budget for the force jump. The [trimer test](../../python/tests/test_md_configurational_temperature.py) `test_lj_cut_drives_gear_and_observer` exercises PairLJCut with GearPC and ConfigurationalThermostat. |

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
(unwrapped transport, `FixEfield` energy). A rejected MC move and a
rejected line-search trial restore the images they changed. Each image component is an
`ImageInt` (int32) on both backends, so a run may cross the cell ±2³¹ times
per axis; LAMMPS data files and molpy frames carry `ix/iy/iz` in and out
exactly.

On CUDA a plan whose integrator tilts the cell (SLLOD yz/xz/xy) dispatches the
general-cell pair, neighbor and mask kernels from the first step. Both
backends decide a Verlet rebuild with LAMMPS `Neighbor::check_distance`'s box
check: the half-skin trigger shrinks by the motion of the cell corners since
the last build (`core/neighbor_check.h`), and a cell change that alone
consumes the skin rebuilds; on CUDA the decision is the device skin gate, so a
deforming cell does not rebuild every step.

CPU MD uses one Runtime rebuild sequence and explicit periodic ghost rows for
both serial and MPI execution. Frame owns row extents; neighbor consumers
declare interaction coverage independently of skin and communication reach.
The [LJ CPU benchmark](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/benchmarks/compare/lj-lammps/README.md) compared
the same input against LAMMPS at 10,648 and 103,823 atoms (Apple M4,
2026-10-19): the tested loop meets the performance target, while communication category
parity remains open. This does not establish parity for other potentials or
cluster hardware.

## 3. Constraints and virtual sites

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| SHAKE / RATTLE | ✓ | ✓ | Force-level SHAKE rechecks the upcoming Verlet drift after velocity rescaling. The deterministic dimer reference includes a periodic bond ([`dynamics/shake-csvr/REFERENCE.md`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/shake-csvr/REFERENCE.md)). The [100-step NVT and isotropic NPT comparison](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/shake-nose-hoover/REFERENCE.md) found smaller peak drift than LAMMPS on CPU and CUDA for direct, periodic and face-crossing bonds. Tag 1 crosses at step 42 in both ensembles. After Nosé–Hoover scaling and the half-kick, SHAKE predicts the actual drift using both half-remaps and the next periodic cell. Across all 606 samples, FP64 CUDA matched CPU to 1e-9 relative for potential energy and every force and configurational virial component. Position/velocity RATTLE and SHAKE support bond and 1–3 distance constraints, DOF removal and six-component constraint virial (including initialization); RATTLE adds tangent-velocity projection. MPI on CPU, graph capture on single-GPU CUDA. C++ and Python `MD.set_observer` [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/rattle) CPU RATTLE projects open paths of four or more edges by a tridiagonal solve. The 600-bond arc passes setup and four steps at 1e-12. CUDA RATTLE uses iterative velocity sweeps for long chains and may need more iterations. Both backends use iterative position corrections. |
| SETTLE | ✓ | ✓ | Three-site rigid water; one thread per water on CUDA (single GPU) in C++ on both backends. Local CPU Python `MD.set_observer(FixSettle)` matches LAMMPS RATTLE positions and velocities through step 100. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/constraints) |
| Freeze atoms by type | ✓ | ✓ | C++ `MD.set_observer(FixFreeze{type_id})` restores positions by tag, clears forces and velocities, and removes three degrees of freedom per frozen atom. Single-rank CPU and single-GPU FP64 wall and mobile trajectories checked against LAMMPS through step 100 ([`dynamics/freeze/REFERENCE.md`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/freeze/REFERENCE.md)). |
| LINCS | ✓ | ✓ | `FixLincs(dt, tolerance, max_iter, order)`: the SHAKE/RATTLE rule set (bonds, 1–3 distances), cluster table, DOF removal, six-component virial and MPI route, with RATTLE's position and velocity stages solved by the matrix expansion of Hess et al., J. Comput. Chem. 18, 1463 (1997), iterated to the tolerance; a cluster whose expansion does not converge throws. C++ on CPU and single-GPU CUDA. CPU task wire ID 43 and Python `MD.set_observer`. Unit tests: held distances, momentum, tangent velocities, converged positions/velocities/virial equal to RATTLE, run-zero virial in every unit style. FP64 orders 1, 4 and 8 match OpenMM Reference 8.6.1 pins for a chain, periodic image, ring and 1–3 constraint plus an analytic rotating square in [`dynamics/lincs`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/lincs). Multi-rank runs untested |
| Virtual sites | ✓ | ✓ | Weighted3 (TIP4P) and OutOfPlane3 (TIP5P) with independent massless sites, periodic placement and redistributed virial. CPU and single-GPU FP64 Velocity Verlet checked against OpenMM Reference 8.6.1 snapshots in [`md/virtual-sites`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/virtual-sites). |
| External loads on virtual sites | ✓ | ✓ | C++ and Python MD redistribute field and fixed wall loads before distance constraints. LAMMPS TIP4P and LJ 9-3 and 12-6 wall pins cover initial forces and the replay checks continuation. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/virtual-sites-force-order) Single-GPU FP64 Python MD matches CPU for both site geometries, including combined loads, reactions and all six virial components. |
| General rigid bodies | ◐ | ○ | Single-rank 3D fixed-cell RigidNVT for point masses with separate translational and rotational chains. Mixed dimer and trimer pinned to LAMMPS 22 Jul 2025. Other ensembles and constraint virials remain open. [evidence](../../python/tests/test_md_rigid_nvt.py) |
| Fixed specular walls (wall/reflect) | ✓ | ○ | [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/wall-reflect) |
| Harmonic sphere and infinite cylinder walls | ✓ | ○ | Fixed Cartesian surfaces, inside or outside, single rank. Optional group bits and vector reaction. [evidence](../../python/tests/test_wall_region.py) |

## 4. Nonequilibrium

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| Oscillating E-field | ✓ | ✓ | C++ `FixOscillatingEfield` applies a uniform cosine field at setup and after Verlet drift. [LAMMPS variable-field pins](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/electric-fields/REFERENCE.md) cover orthorhombic CPU and FP64 CUDA runs with signed images, periodic crossings and continued trajectories. On CPU (C++ and local Python MD) the first kick follows schedule edits; on CUDA mount the term again after an edit. Python is CPU only. No AC rRESPA. |
| Linearly moving LJ 9-3 wall | ✓ | ○ | [evidence](../../python/tests/test_wall_lj93_moving.py) |
| Prescribed rotation about a fixed axis | ✓ | ○ | Right-handed rigid rotation for one atom type in full-frame Verlet, with projected forces and tag-based unwrapped origins. [evidence](../../python/tests/test_md_fix_move_rotate.py) |
| Sinusoidal cell deformation (wiggle, flip-free) | ✓ | ○ | [evidence](../../python/tests/test_deform_wiggle.py) |
| Constant E-field | ✓ | ✓ | `FixEfield` (LAMMPS `fix efield`, constant path): \(F = qE\), field in V/Å; \(U = -\sum q\,E\cdot r^u\) through the image flags (orthorhombic and triclinic), no virial (LAMMPS `fix_modify virial` default off). CUDA `cuda::md::FixEfield`: device-only, graph-capturable; unit tests vs analytic and CPU on a charged pair. Python `Evaluate.set_evaluator` matches [LAMMPS single points](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/forcefield/evaluate-mirrors/REFERENCE.md) in LJ and metal units with nonzero image flags on CPU and CUDA. Wire ID 38. Python MD uses `MD.set_evaluator`. CPU and CUDA Verlet [switched bias](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/force-epoch/REFERENCE.md) matches LAMMPS across continued runs CPU rRESPA accepts `efield` at any level through either field registration. [evidence](../../python/tests/test_units_lammps_styles.py) |
| Constant-force pull | ✓ | ✓ | C++ `md::FixAddForce` in Evaluate and Verlet, orthorhombic cells, signed image flags and no bias virial. [LAMMPS constant-force pins](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/addforce/REFERENCE.md). CPU and CUDA Verlet [switched bias](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/force-epoch/REFERENCE.md) matches LAMMPS across continued runs CPU Evaluate and Verlet support signed images in general cells and an optional force-first virial through C++ and atv.md.FixAddForce. CUDA C++ supports orthorhombic cells without the bias virial. [evidence](../../python/tests/test_md_addforce.py) CPU rRESPA assigns the load with `RespaTerm::addforce`. [evidence](../../tests/cpu/dynamics/test_md.cpp) |
| Constant-velocity pull (prescribed motion) | ✓ | ✓ | C++ `cpu::md::FixMove` and `cuda::md::FixMove` prescribe three velocity components for one atom type and zero its forces. Full-frame Verlet matches [LAMMPS move linear and setforce](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/move/REFERENCE.md) across periodic crossings, neighbor rebuilds and split runs. No pulling spring. On CPU, Python `atv.md.FixMove` uses the integrator clock and excludes driven types from both Verlet kicks. [evidence](../../python/tests/test_md_fix_move.py) |
| NVT p-SLLOD (laboratory velocity coupling) | ✓ | ○ | [evidence](../../python/tests/test_md_psllod.py) |
| Uniaxial Deform | ✓ | ✓ | C++ `Deform` and Python `MD.set_deform(mode, rate, dt, axis=0)` on both backends support `erate` and `trate` with remap x. The selected cell row and coordinates scale together, preserving fractional coordinates in tilted cells. See [`md/deform`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/deform) for LAMMPS pins on all three axes. The Python replay checks both backends against LAMMPS and each other. |
| Uniform gravity | ✓ | ○ | Local MD FixGravity applies a constant vector field to all masses. Energy uses stored positions. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/gravity) |
| NVT SLLOD (`fix nvt/sllod` + `fix deform erate`, remap v) | ✓ | ◐ | `NvtSllod`, one direction per run (x y z yz xz xy), constant engineering rate, upper-triangular cell, Nosé–Hoover chain of length `tchain` (default 1, the LAMMPS `fix nvt/sllod` default; FixNH order with the carried peculiar temperature), LAMMPS `flip yes` box flip when a tilt passes half its box length (decided at end_of_step, executed at the next pre_exchange with `Domain::image_flip`; on CUDA both on the device). Same scalar laws on both backends (`core/sllod_flow.h`); unit tests: the chain against a transcription of `FixNH::nhc_temp_integrate`, CUDA vs CPU one step and an eight-step `tchain = 3` run (chain variables, unwrapped state), the flip on both backends, and an LJ shear across the flip whose per-step energy and forces equal a freshly built list (CPU) and the CPU run (CUDA). `PressureSeries` writes the six-component −P (lab-frame kinetic, LAMMPS default thermo) for one continuous run. Python: `NvtSllod(..., tchain=1)` + `MD.set_pressure_series` (CUDA). The same Python recorder is available on CPU, including continued runs on the same Frame. [evidence](../../python/tests/test_md_sllod.py) |
| Per-atom springs (LAMMPS fix spring/self) | ✓ | ✓ | C++ and Python `FixSpringSelf` for constant stiffness, Cartesian axes, optional type selection and continued single-rank Verlet runs. See the [LAMMPS spring/self comparison](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/spring-self/REFERENCE.md). |
| Linear stiffness ramp for per-atom springs | ✓ | ○ | [evidence](../../python/tests/test_md_spring_self.py) |
| Steered dynamics (LAMMPS fix smd cvel tether) | ✓ | ○ | FixSMD steers the unwrapped center of mass of a Frame group, one type or all atoms during single-rank Verlet integration. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/smd-cvel) |
| Steered dynamics (LAMMPS fix smd cvel couple) | ✓ | ○ | FixSMD couples two unwrapped group centers with fixed, automatic or mixed directions in single-rank Verlet. [evidence](../../python/tests/test_md_smd_couple.py) |
| Fixed-point center-of-mass spring tether | ✓ | ○ | [evidence](../../python/tests/test_md_spring_tether.py) |
| Coupled group centers of mass with a harmonic spring | ✓ | ○ | [evidence](../../python/tests/test_md_spring_couple.py) |
| NVT SLLOD xy shear through a box flip | ✓ | ✓ | [LAMMPS 22 Jul 2025 comparison](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/dynamics/sllod/REFERENCE.md) through public C++ MD on CPU and CUDA covers positive and negative xy shear, an exact half-length tilt and a boundary crossing on the flip step. For crossings one and two steps before the flip, CPU with neighbor list reuse and CUDA both match the LAMMPS trajectory rebuilt every step and preserve the peculiar velocity across the wrap. |
| Lees–Edwards / heat flux | ○ | ○ | |

## 5. Ab initio MD

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| HF BOMD | ✓ | ◐ | CUDA: STO-3G s/p RHF only |
| KS BOMD (Gaussian) | ✓ | ○ | |
| GPW BOMD | ✓ | ○ | Γ pinned; multi-k / UKS / smear reachable, not separately pinned |
| PW BOMD | ✓ | ○ | Foothold |
| AM1 BOMD | ✓ | ○ | Python AM1 water NVE at two time steps, energies and forces at 42 samples against OpenMOPAC 23.2.5 [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/am1) |
| DFTB / xTB MD | ◐ | ○ | Isolated NVE trajectories for [mio-1-1 SCC-DFTB2](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb2) vs DFTB+ 26.1 and neutral closed-shell CHNO IPEA-xTB vs xtb 6.8.0. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/ipea-xtb) |
| CPMD (GPW) | ✓ | ○ | eNH; multi-k / UKS |
| Second-gen CPMD | ✓ | ○ | ASPC + partial SCF; OT variants |
| XL-BOMD | ✓ | ○ | Incl. linearized F/σ |

## 6. Nuclear quantum / nonadiabatic

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| PIMD skeleton | ✓ | ✓ | Ring springs and IdentityReplication. Exact free and per-bead harmonic modes, equal masses, centroid positions and finite-P squared gyration radius. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/path/pimd) |
| Periodic Lennard-Jones RPMD | ✓ | ○ | One or several types, bonded terms and the mesh Coulomb sum (`Rpmd::set_evaluator` takes any evaluator). Fixed orthorhombic cell; explicit images or unambiguous shortest links. [evidence](../../python/tests/test_rpmd.py) [evidence](../../tests/cpu/path/test_rpmd.cpp) Also supports fixed fully periodic triclinic cells. Inferred Cartesian links must close without winding. |
| RPMD / PILE / contraction | ✓ | ○ | `Pimd`: local PILE for equal-mass free and harmonically trapped modes. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/path/pimd) `Rpmd`: microcanonical, for free or trapped particles or, without a trap, any evaluator; `set_slow_evaluator` contracts an evaluator to an odd number of beads. No thermostat. This is the default. For canonical sampling with fast or slow evaluators, `Rpmd.set_local_pile` thermostats all physical modes with unequal masses, including during contraction. [evidence](../../python/tests/test_rpmd.py) |
| Prescribed-path nonadiabatic state propagation | ✓ | ○ | Real singlet TDA or fixed-basis model, prescribed velocities [evidence](../../python/tests/test_adiabatic_propagation.py) |
| FSSH / Ehrenfest | ○ | ○ | NAC vectors ship; no dynamics consumer |

## 7. Vibrations

| Capability | CPU | CUDA | Notes |
| ---------- | :-: | :--: | ----- |
| [Harmonic-bond FD Hessian and projected normal modes](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/vibrations/REFERENCE.md#finite-differences-and-projected-modes-harmonic-bonds) | ✓ | ✓ | Metal units, 0.001 Å displacements. OpenMM Reference forces and analytic curvature and mode subspaces. |
| Fixed-environment partial Hessian and normal modes | ✓ | ○ | [evidence](../../python/tests/test_vibration_partial.py) |
| Harmonic infrared intensities | ✓ | ○ | [evidence](../../python/tests/test_ir_intensities.py) |
| FD Hessian (`cpu::vib::Hessian`, `cuda::vib::Hessian`) | ✓ | ✓ | [FP64 checks](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/vibrations/REFERENCE.md#general-forces-and-projected-molecular-modes) cover harmonic bonds and angles, LJ, mixed exclusions and neutral direct Ewald in metal units. Both drivers evaluate 6N central displacements and the reference geometry on a private Frame. OpenMM energy, force and virial checks plus closed-form curvature. |
| Normal modes | ✓ | ✓ | Mass-weighted modes with rigid motions projected out. CPU and CUDA eigenspaces checked against PySCF for bent molecules, LJ and fixed-cell Ewald. CUDA uses FP64 QR and a reduced symmetric eigensolve. H–O stretch, unstable mode, isolated atom and tetrahedral eigenspaces checked. Python `Hessian.run_from_cartesian` reproduces signed frequencies and mass-weighted eigenspaces for seven analytic spring cases on CPU. [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/vibrations) The same Python call accepts supplied matrices on CUDA, including refined OpenMM curvature checked against PySCF in both atom orders. CPU uses IUPAC 2013 weights for Z = 1–42, 44–60, 62–83 and 90–92. Finite differences and supplied Hessians reproduce analytic stretches of Fe, Cu, Br, I and Au dimers. [evidence](../../python/tests/test_vib.py) |
| Normal-mode reduced masses and harmonic force constants | ✓ | ○ | Unit Cartesian displacements for supplied and finite-difference molecular Hessians. Signed curvatures and reduced masses pinned to analytic springs. [evidence](../../python/tests/test_vib.py) |
| [RRHO thermochemistry](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/vibrations/REFERENCE.md#rrho-corrections-on-quadratic-springs) | ✓ | ✓ | PySCF 2.15.1 on five fixed geometries, including an atom and an unstable stretch. |
| RRHO heat capacities | ✓ | ○ | Ideal-gas Cv and Cp from projected molecular modes [evidence](../../python/tests/test_vib.py) |
| Method analytic Hessian | — | — | See [HF](hartree-fock.md) / [DFT](dft.md); not this generic path |
| FD phonons / DFPT | — | — | See [DFT §5](dft.md#5-periodic-response-and-analysis) |
