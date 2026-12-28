# minimizer/cell-relax

FP64 acceptance for the public replay is 1e-9 relative per nonzero box, coordinate, pressure, residual, energy, force and virial component. Zeros and unchanged axes must match exactly.

## Public FP64 replay

Compile `replay.cpp` as a standalone C++20 executable linked to
`atomiverse` with MINIMIZER, POTENTIALS and NEIGHBOR enabled. From this
directory run `OMP_NUM_THREADS=1 ./cell_replay | python check.py`
with shell pipefail enabled. Each line contains the case, completed count,
convergence flag, energy, mean pressure, residual, three box lengths,
position and force triples in tag order, then xx, yy, zz, xy, xz, yz.
At budget zero the initial force evaluation populates the Frame. The
optimizer's two pressure accessors remain at their reset values until a step.

### Public Python replay

With matching molpy and Atomiverse packages, run from the repository root
in Bash. Keep diagnostics separate from the data rows.

```bash
set -o pipefail
case_dir=regressions/minimizer/cell-relax
ATV_LOG_LEVEL=warn OMP_NUM_THREADS=1 python "$case_dir/replay.py" | python "$case_dir/check.py"
```

The replay calls `Minimize.run(frame, budget)` with fresh periodic Frames.
It reads the count and verdict from the result and derives pressure and
residual from the returned extensive stress and volume as described below.
Only the zero-budget rows use the reset pressure convention. The joint,
zero and uphill cases require both pressure and force convergence. The
binary-exact reduced step uses the default force criterion alone. It
reaches zero force, virial and energy at x = 0.984375 and 3.515625,
y = z = 1.125. Its displacement and first energy change prevent convergence.
The replay checks this endpoint and the masked equilibrium separately,
then supplies the same 13 rows and FP64 bounds to the checker as C++.

For joint relaxation alone use the same Python packages and enable
shell pipefail. The CUDA selection also replays each input on CPU and
checks termination, tag-ordered components and the binary-exact step.

```bash
case_dir=regressions/minimizer/cell-relax
OMP_NUM_THREADS=1 ATV_LOG_LEVEL=warn timeout 30 python "$case_dir/replay.py" --joint cuda |
  python "$case_dir/check.py" --joint
```

Select `--joint cpu` for CPU alone. At equilibrium pressure passes on
step one while the energy change still blocks the force vote. Changing
only the criterion target to 1 bar keeps pressure outside tolerance even
after the force vote passes. Either vote alone would stop too soon.
Dropping the scale on the atomic displacement misses the binary-exact
endpoint. The large budget checks bounded submission as described below.

For the bulk comparison, install OpenMM alongside the packages and run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ATV_LOG_LEVEL=warn python benchmarks/compare/joint-relax-openmm/compare.py
```

The initial density is 0.05 atoms/Å³. Each of 24,576 independent periodic
springs starts at 2.7–3.3 Å with a random orientation. Each endpoint has
one partner, so the sum of minimum-image separation and endpoint force
outer products gives the full virial in linear time. OpenMM Reference
supplies energies and forces at the initial and eight updated geometries.
The comparison applies the same joint update and checks the maximum force
norm, maximum absolute displacement component, both RMS values over 3N
components and the absolute energy change for convergence. It compares
the final geometry, forces, energy, pressure and virial before accepting
each time. Construction and the first comparison are outside the five
alternating measurements. Add `--device both` to alternate CPU and CUDA
without importing OpenMM. Use `--device cuda` for profiling alone.
The bonded CUDA path uses the same resident cell update as C++ and
requires local periodic harmonic bonds without fixed atoms.

### Python anisotropic replay

From the repository root with the matching Atomiverse and molpy packages,
run the following in Bash. The filter removes bracketed runtime diagnostics.

```bash
set -o pipefail
case_dir=regressions/minimizer/cell-relax
for device in cpu cuda; do
  OMP_NUM_THREADS=1 timeout 30 python "$case_dir/replay_python.py" --device "$device" |
    grep -v '^\[' | python "$case_dir/check.py" --python || exit 1
done
```

The default device is CPU. The CUDA replay also compares every row with
a fresh CPU run before continuing. Both use the same public parameter
objects. CUDA keeps the strain update and stopping test on the device.
For a negative control invert the x relaxation flag in the CUDA binding.
The periodic dimer must fail the unchanged checker.

Each call starts with a fresh Frame. The Python rows add the stop reason
(`-` for none) after the convergence flag and six intensive stresses at
the end. Read the extensive virial W from `frame.meta["stress"]` and use
the returned box volume V to compute σ = cW/V, mean tr(σ)/3 and the largest
absolute diagonal error on the checked axes. Use c = 1602176.634 for
`metal` (bar), or c = 1 for `lj` (reduced pressure). Leave the bulk modulus
at its style default. Both dimers use the same numerical geometry and
spring parameters. After one step both have energy 1.9313582128068807
in run units and remain unconverged.

At budget zero the three bonds give 0.75 eV and diagonal W = (2, −2, 4) eV.
The Frame already gives a residual, but no verdict. At every positive
budget listed below, the first step leaves only the z reaction, with
forces −2 and +2 eV/Å on the last pair. The x and y residual is exactly
zero and passes the strict test residual < 1e−12 bar. Expect
`stress_converged` at iteration 1. The control keeps `relax_z=False`
and changes only `check_z=True`. It must exhaust one iteration without
convergence at the same geometry. For a checker control insert
`awk '$1=="aniso" {$5=2} {print}' |`
before the checker. The altered energy must fail at component 0.

### Matched OpenMM CPU comparison

With OpenMM installed, run from the repository root.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/compare/cell-aniso-openmm/compare.py \
  --atoms 32768 --steps 100 --repeat 5
```

With the same arguments, append `--device both` to alternate CPU and CUDA
without importing OpenMM. Each pair checks the endpoint at the FP64 bound.
Use `--device cuda` for isolated profiling or `--device cpu` for a CPU run.
Every mode rejects nonfinite coordinates, forces, energy, virial, box
lengths or pressure residuals after timing each device.

The default 256 Å periodic cube holds a connected
32 × 32 × 32 grid with 95,232 nearest-neighbor springs at 8 Å spacing.
For other atom counts (at least 27), fill the smallest enclosing cubic
grid in row order. Shift the first plane of each axis across the periodic
face. Starting with the first link, rest lengths alternate between
9.25 and 7.25 Å along x, 8.75 and 6.75 Å along y, and 9.5 and 7.5 Å
along z. Both paths use the dimer target and cap with gain 0.04 for the
stiffer network and hold z fixed. OpenMM supplies energy and forces
together via `Context.getState`. Summing unwrapped positions times net
forces counts each bond once by action and reaction. Axial springs give
zero shear. The comparison applies the diagonal strain below in linear
time. It excludes setup and initial resets, warms both paths, then
alternates five runs each including final readout. The 100 updates imply
101 force evaluations including the initial one, with no line
search. The CPU count follows from the completed iterations. The OpenMM
loop makes one state request per evaluation. Each pair must agree on the
box, coordinates, forces, energy, virial and termination before recording
its times.

### CUDA replay

Compile the same source as CUDA C++20 with `CELL_CUDA` defined. Keep
diagnostics separate from the data rows and pass both runs through
`check.py`. Compare matching CPU and CUDA rows component by component
with the same tolerance, including the first stopping iteration and verdict
as exact integers.

The CUDA replay also checks an exactly representable joint step against
CPU in each precision mode. The bond reaches (2 + 2 × 0.125) × 1.125 =
2.53125. At equilibrium, both a component stop and an energy-only NaN
guard must override pressure convergence at step 1 of a 2⁴⁰ budget.
Run `./cell_replay --combined-only` for these checks alone.

The device computes the pressure from the current extensive virial.
Each trial uses the CPU displacement formula below. A CUB block reduction
measures the maximum component and sum of squares while checking the
candidate coordinates. Each block contributes one atomic maximum and one
atomic sum. A scalar kernel checks the result before any thread writes a
coordinate. Recomputing the displacement avoids a second position buffer.
The same reduction on force norms supplies the joint step length and
force criteria. Work is O(N) with O(1) global scratch per run.

The shared minimizer combines pressure, stress and force votes on device.
All requirements must pass together and stop guards take precedence.
The first terminal vote disables further moves, force evaluations and
output. At most two 32-step chunks are in flight. A pinned completion
word and stream callback retire each chunk. Components with host side
effects use one outstanding step to preserve their launch count.

The replay checks terminal cases at budgets 0, 1, 8, 31, 32, 33, 64, 65
and 2⁴⁰. The masked and isotropic equilibria stop at step 1. The joint
equilibrium needs step 2 because the first energy change is 1e30.
As a submission control, replace the chunk count with the entire remaining
budget. The first 2⁴⁰ run then fails to return within the replay timeout.

### External force and energy pins

From the repository root run
`python tools/openmm_oracle/pin_cell_relax.py tools/openmm_oracle/inputs/cell_relax.json`.
The seven lines of `openmm.jsonl` are the full output of OpenMM Reference
8.6.1.dev-b399af4 (b399af4725573963b46d6c1083fdcf7a37615857).
The deck prescribes each geometry independently. No relaxation is performed
by OpenMM. Under `platforms/reference/src/SimTKReference/`, the relevant
routines are `ReferenceHarmonicBondIxn::calculateBondIxn`,
`ReferenceLJCoulombIxn::calculatePairIxn` and `calculateOneIxn`, and
`ReferenceForce::getDeltaRPeriodic`.

Use 96.48533212331002 kJ/mol per eV and 0.1 nm per Å. The periodic spring
has energy K(r−r₀)² with K = 2 eV/Å² and r₀ = 4 Å unless specified below.
OpenMM takes twice K in kJ/mol/nm². The initial energy on line 1 is
1.999999999999995 eV. The LJ pair uses ε = 0.25 eV, σ = 3.2 Å, no charge,
switch, energy shift or dispersion correction. With q = (σ/r)⁶ the
energy inside the cutoff is 4ε(q²−q). The cutoff stays below half the
shortest edge.

### Analytic pressure and geometry pins

Start at (15,5,6) and (1,4,4) Å in a 16 Å cube. For minimum-image
d = (−2,1,2) Å, r = 3 Å. A homogeneous strain E at fixed fractional
coordinates gives δU = −F₁·E d, including the strained periodic image.
For central forces the extensive compression-positive virial is therefore
W = d ⊗ F₁, once per pair. The spring gives F₁ = −2K(r−r₀)d/r and LJ
gives F₁ = 24εq(2q−1)d/r². The initial spring W is
(16,4,16,−8,−16,8)/3 eV. The checker uses the printed forces for the
external cases. This takes six products per pair and avoids any finite
strain step. The optimizer consumes the accumulated W in constant time
and remaps the owned coordinates in linear time.

Set Pᵢ = c Wᵢᵢ/V and P to the mean of all three. In metal, c = 1602176.634
bar per eV/Å³ and B = 1602176.634 bar. The reduced case assigns unit
energy and length scales of 1 eV and 1 Å to the same numbers, with c = B = 1.
Apply s = 1 + clamp(α(P−target)/B, −m, m) to positions and box. Recompute
|P−target| from the final geometry. For diagonal updates substitute Pᵢ
on active axes, keep masked scales at unity and use the largest active
absolute residual. The pressure and stress tolerances are 1e−12 in run units.

- **iso** uses α = 256, m = 1/8 and zero target. The initial excess
  saturates the cap, giving s = 9/8. **minimum** sets r₀ = 3.375 Å
  and α = 512, so this same step lands exactly at zero pressure.
- **aniso** and **reduced** use α = 12, m = 0.05 and target c/4096.
  Substituting the initial diagonal gives scales (1+13/1024, 1+1/1024, 1).
  A separate three-bond check starts with lengths 2 Å along x, y and z.
  Rest lengths (2.25, 1.75, 2.5) Å, α = 512, m = 1/8 and zero target
  give edges (18,14,16) Å in one step. The masked z bond contributes
  0.5 eV and Wzz = 4 eV without blocking convergence.
- **joint** uses the iso settings. Before scaling, move each atom by
  0.15 Fᵢ/maxⱼ|Fⱼ| Å, giving r′ = (3+0.30)·9/8. **zero** uses r₀ = 3 Å,
  so neither atom moves. Pressure and force criteria both hold on step
  two after the first energy-change sentinel of 1e30. **uphill** uses
  α = 0 and step 1.25 Å, giving r′ = 5.5 Å and 4.5 eV without rollback.
- **two** and **four** use target −10⁶ bar, α = 512 and m = 1/8.
  The tensile target keeps every update capped, so the cumulative
  factor is (9/8)ⁿ. **lj** and **outside** check the initial and first
  expanded pair at cutoff 3.2 Å. **inside** uses target +10⁶ bar,
  m = 1/4 and cutoff 2.6 Å. The separation drops from beyond cutoff
  plus 0.3 Å skin to 2.25 Å, requiring a new neighbor pair.

The client also requires unchanged geometry on rejection of either fixed
column, invalid scale or nonfinite target, a zero-length edge at Box
construction and an empty axis mask. As a negative control omit the factor
s on the joint force displacement. The joint energy must fail comparison.

## Historical cases (retired harness)


### Reference — isotropic cell relaxation (LJ dimer)

#### Method

0 K isotropic volume relaxation: scale cubic cell and affine atom positions
using virial pressure \(P=\mathrm{tr}(\sigma)/(3V)\) from cut-and-shifted LJ
(`PairLJCut` with `set_compute_stress(true)`).

Target \(P=0\). Positive (compressive) virial ⇒ expand.

#### Parameters

| Quantity | Value |
|---|---|
| ε | 0.0104 eV |
| σ | 3.4 Å |
| r_c | 2.5 σ |
| L₀ | 6.0 Å (compressed) |

#### Pass

- L₁ > L₀ + 0.05 Å
- |P₁| < 5×10⁻² eV/Å³ (skeleton; not full EOS equilibrium)


### Reference — joint atom+cell LJ dimer at P=0

Analytic LJ 12-6 minimum: \(r_{\min}=2^{1/6}\sigma\).

Gate: |r/r_min − 1| < 0.05 after joint isotropic SD.
