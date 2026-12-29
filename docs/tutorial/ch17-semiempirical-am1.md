# Semiempirical Models

Status tables: [Semiempirical roadmap](../roadmap/semiempirical.md).

A less expensive electronic model can be valuable when its domain is clear.
Semiempirical methods simplify parts of an electronic Hamiltonian and fit
selected terms to reference data. They save effort by making an explicit
trade between generality and cost, not by avoiding physical assumptions.

**Learning goals.** Explain the role of parameterization, distinguish energy
conventions, and use AM1 for a controlled exploratory geometry calculation.

**Before you begin.** The electronic mean-field picture in
[Hartree–Fock Theory](ch02-rhf.md).

## An approximate electronic Hamiltonian

AM1 belongs to the NDDO family. It uses a minimal valence description,
selected electronic interactions, and parameterized core terms. Its SCF
algebra resembles HF, but it solves a different approximate Hamiltonian.
Increasing a Gaussian basis is not a systematic AM1 improvement procedure.
Parameter availability also does not establish accuracy for every charge,
bonding pattern, or environment of that element.

A model total energy differs from a reported heat of formation. The latter
uses atomic reference quantities, schematically

$$\Delta H_f^{\mathrm{model}}=E_{\mathrm{mol}}^{\mathrm{model}}
-\sum_A E_A^{\mathrm{model}}+\sum_A\Delta H_{f,A}^{\mathrm{ref}}.$$

Record the convention before comparing programs. Neither value should be
subtracted indiscriminately from an ab initio energy with a different zero.

Forces must differentiate the actual parameterized energy. CPU and CUDA AM1/RM1
use analytic pair-integral derivatives within their supported element envelopes.
Electronic stationarity is essential: both the density and energy convergence
tolerances must be satisfied before forces are published.
On CPU the SCF diagonalizes a Pulay-DIIS extrapolation of the Fock matrix
(residual F P − P F, six vectors) while convergence is judged on the
unextrapolated density and energy changes, so DIIS changes the path, not the
converged answer. Once the commutator is below 0.05 eV, the full
eigensolver is replaced by a BLAS-3 pseudo-diagonalization (first-order
occupied–virtual rotation of the previous orbitals, re-orthonormalized),
again without changing the self-consistent result. Geometries with atoms closer than 0.6 × their covalent-radius
sum are refused before the SCF, naming the pairs.

## What the NDDO methods compute

| Quantity | Units | Where |
|----------|-------|--------|
| Total energy \(E_\mathrm{elec}+E_\mathrm{nuc}\) | eV | `frame.meta.get(kEnergy)` |
| Heat of formation \(\Delta H_f\) (MOPAC-style) | kcal/mol in C++, Frame energy unit in Python | `last_result().heat_of_formation_kcal_mol` / `last_heat_of_formation()` |
| Mulliken-like charges | e | `kAtom_charge` |
| Nuclear forces | eV/Å | `kAtom_fx/fy/fz` when the phase requests forces |

Heat of formation follows the OpenMOPAC convention:

\[
\Delta H_f = (E_\mathrm{tot} - \sum_A e_\mathrm{isol}(A))\cdot c_{\mathrm{eV}\to\mathrm{kcal/mol}}
  + \sum_A E_\mathrm{atom}(A)
\]

with \(e_\mathrm{isol}\) from the selected method's parameter table,
\(E_\mathrm{atom}\) the experimental gas-phase atomic heats at 298 K, and
the repository's shared eV-to-kcal/mol conversion. Keep this convention and
the reference program's printed precision with any numerical comparison.

Forces use **three-direction analytic differentiation** of the same pair
integrals and core–core repulsion as the energy. The derivatives are contracted
with a force density derived from the first converged SCF solution. For
AM1, RM1, MNDO and PM3, `calc_forces(frame)` corrects the residual mixing between
occupied and virtual orbitals before this contraction. The correction leaves
the reported SCF iteration count, energy, charges and warm start unchanged.
If the orbital gap is below 0.5 eV or the correction fails to settle within
24 rotations, the contraction uses the original SCF density. Check force
sensitivity to the SCF tolerances for small gaps.

For AM1, RM1, MNDO and PM3 above 512 orbitals, CUDA divides the Fock
matrix into blocks and diagonalizes pairs of blocks together on the device.
Use the same `calc_energy(frame)` and `calc_forces(frame)` calls. The extra workspace
grows quadratically with the number of orbitals. The block sweeps are
internal to one diagonalization and do not count toward `max_iter`.

At electronic stationarity the orbital-response term vanishes. NDDO treats its
secular orbital basis as orthonormal, so no overlap Pulay term is needed.
Finite SCF tolerances still affect force accuracy; CPU AM1/RM1 require both
`density_tol` and `energy_tol` to be met. The method parameters are unchanged.

Each pair contributes equal-and-opposite forces, giving zero net force to
round-off. Independent CPU/CUDA full-vector checks use executed OpenMOPAC 23.2.5
outputs for distorted H₂O, tilted CO and NH₃, for both AM1 and RM1. The
oracle numerical-gradient error is qualified separately from Atomiverse.
These fixtures cover CHNO molecules; broader elements require their own
external evidence. The [fixture record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/tb_oracle/inputs/mopac/live-23.2.5/README.md)
contains the exact inputs, outputs and oracle gradient qualification. The
vibrational Hessian remains a finite difference of forces.

## Model selection

- Cost and accuracy depend on the system, parameter coverage and convergence.
  Measure complete calls at the required accuracy before choosing a backend.
- CPU AM1/RM1 mount directly in Evaluate, MD and Minimize
  ([Comparing Models](ch15-cross-method.md)). CUDA analytic forces and Evaluate
  are verified in the CHNO envelope. Both CUDA methods also pass short MD
  continuation and three-step steepest-descent checks. The examples below use CPU.
- For metals and covalent solids prefer many-body classical potentials
  ([Many-Body Potentials](ch16-many-body-potentials.md)) or GPW/PW DFT.

DFTB/xTB stay out of the NDDO family by design.

## Backend and method boundaries

AM1 defaults to a singlet. For an isolated radical, pass the spin multiplicity
$2S+1$ to standalone AM1. The electron count after subtracting the charge must
allow integer alpha and beta occupations within the valence basis. For example,
a hydrogen atom has one alpha electron and an empty beta space.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
atoms = molpy.Block()
for axis in ("x", "y", "z"):
    atoms.insert(axis, np.zeros(1))
atoms.insert("atomic_number", np.array([1], dtype=np.uint32))
atoms.insert("mass", np.array([1.008]))
frame["atoms"] = atoms
frame.meta["units_style"] = "electronic"
method = atv.semiempirical.AM1(multiplicity=2)
method.set_convergence(1e-8, 1e-12)  # density, energy [eV]
method.calc_energy(frame)
print(method.last_energy())  # -11.396427 eV
print(method.calc_forces(frame))  # eV/Å
```

The second call reuses the converged spin densities. Both spins and the total
density must meet the requested tolerance or 1e-13, whichever is tighter.
If the SCF runs out of iterations, raise the limit with `method.set_max_iter()` and retry.
A failed trial never supplies a new warm start. Use `device="cuda"` for
neutral isolated CHNO radicals in FP64 with at most 32 valence orbitals.
Keep open shells on the standalone AM1 entry points.

CPU AM1 also accepts charged molecules. RM1's
shipped table covers H/C/N/O/P/S; a parameter row is not evidence that every
chemical environment has been externally validated. The independent complete
force fixtures currently cover CHNO. A wrapping box can be used to unwrap one
isolated CPU fragment; it does not introduce periodic electronic interactions.
There is no NDDO lattice stress or solvent model.

The C++ CUDA types are `cuda::semiempirical::AM1` and `RM1`. They provide total
energy, Mulliken charges, heat of formation and analytic forces for **neutral
closed-shell CHNO isolated molecules in FP64**. `calc_energy(frame)` writes energy and charges while
preserving existing forces. `calc_energy(const Frame&)` updates only the method result.
`calc_forces(frame)` overwrites energy, charges and forces. An explicit
`last_result()` after a nested solve can download charges and requested forces.
Stress, non-CHNO species, nonzero charge and periodic cells are
rejected. CUDA Evaluate mounts the method directly and accumulates requested
energy/force contributions; its results and failure/retry behavior are checked
against standalone calls. Both CUDA methods pass initial-force preparation,
2+2 versus four-step MD continuation and CPU/CUDA four-step agreement at
`dt = 0.01 fs`. Three steepest-descent steps lower energy; this is not a
converged optimization result. Trial evaluations stage electronic history;
only a successful complete parent step accepts it. Between chunks, changes to
coordinates, velocities, elements or atom count invalidate affected state before
force preparation. Unsupported cell changes raise an error and can be corrected
on the same object. Consult the roadmap for method-specific numerical,
longer-NVE and performance evidence.

These methods implement NDDO scientific models using Atomiverse's own Driver,
workspace and derivative flow. They do not provide the whole SQM method set or
its input-file format. MNDO and PM3 use their own fitted CHNO parameter tables
with the same native NDDO integral, SCF and derivative machinery; their initial
public envelope is neutral closed-shell molecules on both backends. They do not
inherit AM1's broader element or charged-system support. PM6/PM7 and additional
SQM facilities remain separate work; acceptance is recorded per method in the
roadmap.

## Practice plan

Begin with neutral water at a slightly distorted geometry. Check electron
and charge counts, then compare force components with reconverged energy
differences. Zero net force is useful but not sufficient if translation
invariance has been enforced by construction.

Optimize with explicit force and displacement criteria. Compare bond lengths
and angle with another method, and re-evaluate both geometries using one
common reference Hamiltonian. This separates geometry changes from energy
convention changes. Semiempirical screening is most useful when the later
verification stage is planned from the beginning.

## Evaluator integration

```text
Preset (Evaluate / MD / Minimize / Hessian)
  └── AM1  :  NddoMethod = cpu::Driver<nddo::Phase>   (nested loop node)
         └── internal NDDO engine                    (Hamiltonian, density, forces)
```

The method itself is mounted in the outer loop; it runs its SCF on the
parent's Runtime. Mounted calls accumulate energy and requested forces, and
write the method's atomic charges. There is no evaluator wrapper. Successful
normal calls retain the accepted density as the next guess; initialization,
trial evaluations and failed solves do not advance that accepted history.

For standalone C++ calls, `calc_energy(Frame&)` overwrites energy and charges while
preserving forces; `calc_forces(Frame&)` overwrites all three. `calc_energy(const Frame&)`
updates the method result without writing the Frame. First use builds the
workspace automatically; `build(reference)` is available for explicit setup.
`last_result()` exposes `ATV::semiempirical::NDDOResult` through the existing
method result alias. Numerical tolerances and iteration limits can be changed
between C++ solves; exhausting the budget raises an error rather than publishing
a successful result.

For CUDA AM1, RM1, MNDO and PM3, register extra C++ criteria before
building the parent. Stop guards can reject the first iteration. Every
required criterion must agree with the density and energy thresholds on
the same iteration. Supply a `device_policy()` for each extra criterion
so the GPU can combine all votes. CUDA NDDO rejects host-only criteria
during setup. Nested force failures suppress publication and are reported
through the parent’s force fault record. The parent prepares both SCF
and force graphs at setup and refreshes them on input replacement.
Register extra phase components after the physical Check stage (positive
order). Check observers receive host metrics in iteration order from a
stream callback after the solve. They must be passive and cannot call CUDA.
To stop at the first matching iteration, register a guard with
`method.add_criterion_ref(guard)` and implement its `device_policy()`.
A host stop request from an observer raises an error at retrieval. Rebuild the parent if a Check observer needs
a larger iteration buffer. Read the nested verdict and iteration count
after parent retrieval. A failed evaluation leaves no downloadable forces
and preserves the last accepted density.

## Python method ownership

`AM1`, `RM1`, `MNDO` and `PM3` have the same Python call shape. Choose the
backend at construction; a mounted method retains its own controls and accepted
electronic state. The parent borrows that same native object.

```python
import atomiverse as atv

import molpy
import numpy as np

frame, atoms = molpy.Frame(), molpy.Block()
frame.meta["units_style"] = "metal"  # Å, eV
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.array([0.0, 0.96, -0.24]))
atoms.insert("y", np.array([0.0, 0.0, 0.93]))
atoms.insert("z", np.array([0.0, 0.0, 0.10]))
frame["atoms"] = atoms

method = atv.semiempirical.AM1(device="cuda")
method.set_convergence(density_tol=1e-10, energy_tol=1e-12)
method.set_max_iter(1000)
force = method.calc_forces(frame)  # owned (N, 3) array; also writes E/q/F to frame
result = method.calc_energy(frame)  # energy_ha, converged, iterations; overwrites E/q, preserves frame forces
energy_ev = frame.meta["energy"]

evaluation = atv.Evaluate(device="cuda", units="metal").set_evaluator(method)
evaluation.run(frame)
```

Python CUDA composition currently exposes VelocityVerlet MD and steepest
descent Minimize. The native C++ CUDA path also provides LBFGS. Unsupported
Python optimizer or MPI-launcher combinations reject explicitly. Continue a
Python CUDA MD run with the same Frame object; mutate its input columns between
chunks. Replacing that Python object is not a continuation operation.

## Example code

```cpp
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/core/stage.h"

cpu::Frame frame = /* water: type = Z, positions (Å) */;

cpu::Evaluate eval;
eval.on(evaluate::Phase::evaluate)
    .add(cpu::semiempirical::AM1{});
eval.build();
eval.run(frame);

double E_eV = frame.meta.get(ATV::kEnergy);
// charges in kAtom_charge; forces in kAtom_fx/fy/fz
```

Like Gaussian SCF, bind it with `.on(phase).add(...)` (or `set_evaluator`).

## A short AM1 water trajectory

Use the same Frame, evaluator and driver for each interval. In metal units,
a 0.1 fs step takes 0.0001 ps and a velocity of 0.01 Å/fs becomes 10 Å/ps.
This isolated water molecule starts with zero total momentum.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.array([8, 1, 1], dtype=np.uint32),
            "mass": np.array([16.0, 1.0, 1.0]),
            "x": np.array([0.0, 0.96, -0.24]),
            "y": np.array([0.0, 0.0, 0.93]),
            "z": np.array([0.0, 0.0, 0.1]),
            "vx": np.array([-7.0 / 16, 10.0, -3.0]),
            "vy": np.array([-10.0 / 16, 2.0, 8.0]),
            "vz": np.array([-1.0 / 16, 0.0, 1.0]),
        }
    }
)
frame.meta["units_style"] = "metal"
method = atv.semiempirical.AM1(device="cpu")
method.set_convergence(density_tol=1e-10, energy_tol=1e-12)
method.set_max_iter(400)
md = atv.md.MD(device="cpu", units="metal")
md.set_evaluator(method)
md.set_integrator(atv.md.integrator.VelocityVerlet(0.1 / 1000))
for sample in range(21):
    md.run(frame, 0 if sample == 0 else 5)
    print(sample * 0.5, frame.meta["energy"] + frame.meta["kinetic"])
```

The first call prepares the forces. The columns give time in fs and total
energy in eV. Halve the step and take ten steps per interval to check the
drift over the same 10 fs. For an independent check, compare the
potential changes and forces at each sample with OpenMOPAC 23.2.5 single
points. The [water replay](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/am1/REFERENCE.md)
uses this convention because native AM1 evaluates analytic Slater overlaps.
AmberTools SQM uses an STO-6G expansion and gives different water forces
even at the starting geometry. To propagate with the SQM Hamiltonian,
construct the method with
`atv.semiempirical.AM1(device="cpu", sto6g=True)`.
This local option accepts closed-shell molecules containing H, C, N and O.
It changes both overlaps and electrostatic constants. Compare single points
at identical coordinates because the two trajectories will separate.

## Geometry optimization

Same `Minimize` preset as classical or RHF — only the force component changes:

```cpp
cpu::minimizer::Minimize opt;
opt.set_optimizer(cpu::minimizer::LBFGS{5, 0.02, 8});
opt.add_criterion(cpu::ForceConverged{/*max_f*/0.2, /*rms_f*/0.1,
                                      /*max_d*/0.1, /*rms_d*/0.05, /*dE*/1e-3});
opt.on(minimizer::Phase::force)
   .add(cpu::semiempirical::AM1{});
opt.build();
opt.run(frame, 50);
```

## Validation and performance evidence

Use the executed OpenMOPAC fixtures for reproducible numerical targets, rather
than mixing experimental heat of formation with a model total energy. The
AM1 regression checks energy, heat of formation, charges and complete CPU
force vectors for both AM1 and RM1 on CPU and CUDA, using the same six molecular
fixtures. The numerical-gradient
oracle's error budget is documented independently of Atomiverse's analytic
implementation.

The [standing force benchmark](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/perf/semiempirical/nddo_forces/README.md)
records CPU complete-call timings and measured C++ allocation counts. The
[energy benchmark](https://github.com/MolCrafts/Atomiverse/blob/dev/benchmarks/perf/semiempirical/nddo_energy/README.md) separates
CPU/CUDA host-Frame calls from nested resident CUDA solves. Benchmark source
alone establishes neither device residency nor a speedup; follow the current
validation status in the roadmap before relying on a backend.

## Questions for reflection

Which atomic reference terms cancel between isomers of the same composition? Why should an inexpensive optimized geometry be checked before using it in a different electronic method?
