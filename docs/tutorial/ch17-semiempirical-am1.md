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
| Heat of formation \(\Delta H_f\) (MOPAC-style) | kcal/mol, or Frame energy unit | `last_result().heat_of_formation_kcal_mol` (C++), or `last_heat_of_formation()` |
| Mulliken-like charges | e | `kAtom_charge` |
| Molecular dipole | Debye (D) | `dipole_debye` (x, y, z) and `dipole_norm_debye` on the result |
| Orbital energies and HOMO–LUMO gap | eV | `result.orbital_energies_ev`, `result.homo_lumo_gap_ev` |
| Electrons per orbital | e | `result.occupations` |
| Nuclear forces | eV/Å | `kAtom_fx/fy/fz` when the phase requests forces |

To read the levels, use `result = method.calc_energy(frame)`. A final
diagonalization of the physical Fock matrix at the accepted density gives
all occupied and virtual energies in ascending order. In the orthogonal
NDDO basis this is an ordinary symmetric eigenproblem. For $n$ orbitals,
reducing the matrix to tridiagonal form costs $O(n^3)$ per spin channel.
Only eigenvalues are needed. The solve reuses the SCF workspace and leaves
the density used for the next calculation unchanged.

For a closed shell, the first $k$ levels each hold two electrons. With
zero-based indices the gap is $\epsilon_k - \epsilon_{k-1}$ when $0 < k < n$.
This difference between orbital energies does not predict an optical
excitation energy. See [Reading NDDO orbitals](../user-guide/methods.md#reading-nddo-orbitals)
for array lifetimes and units.

Heat of formation follows the OpenMOPAC convention:

\[
\Delta H_f = (E_\mathrm{tot} - \sum_A e_\mathrm{isol}(A))\cdot c_{\mathrm{eV}\to\mathrm{kcal/mol}}
  + \sum_A E_\mathrm{atom}(A)
\]

with \(e_\mathrm{isol}\) from the selected method's parameter table,
and \(E_\mathrm{atom}\) the experimental gas-phase atomic heats at 298 K. Keep this convention and
the reference program's printed precision with any numerical comparison.

For AM1, RM1, MNDO and PM3, a molecular dipole includes both the net atomic
charges and the displacement of electron density within each atom. In the
s,p basis the component along axis \(j\) is

\[
\mu_j = F \sum_A \left[q_A R_{Aj} - 2 a_0 d_A P_{s_A,p_{Aj}}\right].
\]

Here \(P\) is the converged spin-summed density, \(d_A\) is the on-site
s–p position integral in Bohr, \(a_0\) converts Bohr to Å, and
\(F \approx 4.8032\) D/(e Å). Both symmetric density entries contribute.
Atoms with only an s orbital contribute just the charge term. Add the
vectors before taking the norm. In CO the two contributions nearly cancel.

The origin is (0, 0, 0) in the unwrapped input coordinates. A translation
by \(\mathbf t\) Å changes the dipole by \(F Q\mathbf t\) for net charge
\(Q\) in e. For ions, account for this shift when comparing with an ordinary
OpenMOPAC single point, which uses the center of mass. The
[roadmap](../roadmap/semiempirical.md#1-nddo) lists backend support.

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
Finite SCF tolerances still affect force accuracy.

Each pair contributes equal-and-opposite forces, giving zero net force to
round-off. The AM1 and RM1 forces were compared with OpenMOPAC 23.2.5
for distorted H₂O, tilted CO and NH₃. These molecules cover CHNO only; check
other elements yourself. The [fixture record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/tb_oracle/inputs/mopac/live-23.2.5/README.md)
contains the inputs, the outputs and the error of the OpenMOPAC numerical gradient. The
vibrational Hessian is a finite difference of forces.

## Model selection

- Cost and accuracy depend on the system, parameter coverage and convergence.
  Measure complete calls at the required accuracy before choosing a backend.
- CPU and CUDA AM1/RM1/MNDO/PM3 mount directly in Evaluate, MD and Minimize
  ([Comparing Models](ch15-cross-method.md)). The examples below use CPU unless
  they set `device="cuda"`.
- For metals and covalent solids prefer many-body classical potentials
  ([Many-Body Potentials](ch16-many-body-potentials.md)) or GPW/PW DFT.

## Backend and method boundaries

AM1 defaults to a singlet. For an isolated radical, pass the spin multiplicity
$2S+1$ to AM1. The electron count after subtracting the charge must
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
result = method.calc_energy(frame)
print(result.alpha_orbital_energies_ev, result.beta_orbital_energies_ev)  # eV
print(result.alpha_occupations, result.beta_occupations)  # [1.] [0.] in electrons
print(result.n_alpha, result.n_beta)  # 1 and 0 valence electrons
print(result.spin_populations)  # [1.] in electrons
print(result.spin_squared)  # 0.75 in units of ℏ²
assert np.isnan(result.alpha_homo_lumo_gap_ev)  # no empty alpha orbital
assert np.isnan(result.beta_homo_lumo_gap_ev)  # no occupied beta orbital
print(method.last_energy())  # -11.396427 eV
print(method.calc_forces(frame))  # eV/Å
```

Each entry of `spin_populations` is the alpha population minus the beta
population on that atom, in Frame order. Negative values indicate excess
beta spin. The sum equals `n_alpha - n_beta` in electrons.

For an unrestricted determinant in the orthonormal NDDO basis,
$\langle S^2\rangle = S(S+1) + N_\beta - \mathrm{Tr}(P_\alpha P_\beta)$
in units of $\hbar^2$, with $S=(N_\alpha-N_\beta)/2$.
Subtract $S(S+1)$ from `spin_squared` to measure spin contamination.
For a pure doublet the expectation is 0.75 and for a pure triplet it is 2.
After `calc_forces(frame)`, read the same fields from `method.last_result()`.
If the diagnostics are unavailable, including after a failed evaluation,
the counts and expectation are `None` and the array is empty.

The unprefixed orbital arrays are empty for this doublet. Each spin has its
own spectrum. The second call reuses the converged spin densities. Both spins and the total
density must meet the requested tolerance or 1e-13, whichever is tighter.
If the SCF runs out of iterations, raise the limit with `method.set_max_iter()` and retry.
A failed trial never supplies a new warm start.

To use the same doublet in a single point with forces, mount the method
on the driver. The method keeps both spin densities between accepted steps.

```python
driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(2.0, 0.3))  # cutoff and skin in Å
driver.set_evaluator(method).run(frame)
result = method.last_result()
print(result.total_energy_ev, result.mulliken_charges)  # eV, e
```

Use the same `set_neighbor` and `set_evaluator` calls for velocity Verlet dynamics or
steepest descent. With metal units, for example, use
`atv.minimizer.SteepestDescent(1e-7, device="cpu")` for a step coefficient
of 1e-7 ps². Supply masses for mobile atoms and velocities for dynamics.
See the [NDDO roadmap](../roadmap/semiempirical.md#1-nddo) for device limits.

For AM1 ions, set the signed molecular charge in elementary charges.
For example, on a water molecule without a cell, use
`atv.semiempirical.AM1(charge=1, multiplicity=2, device="cuda").calc_forces(frame)`.
This removes one electron, leaving four alpha and three beta electrons.
The Mulliken charges in `frame["atoms"]["charge"]` sum to +1 e.
Keep ions and radicals on the standalone CUDA AM1 entry points, with
isolated CHNO in FP64 and at most 32 valence orbitals. The native AM1
overlaps are analytic for ions and neutral molecules alike.

RM1's table covers H/C/N/O/P/S; a parameter row does not show that the method is accurate in every
chemical environment. A box serves only to join one
isolated fragment that was wrapped; it does not introduce periodic electronic interactions.
There is no NDDO lattice stress or solvent model.

The C++ CUDA types are `cuda::semiempirical::AM1`, `RM1`, `MNDO` and `PM3`. They provide total
energy, Mulliken charges, heat of formation and analytic forces for **neutral
closed-shell CHNO isolated molecules in FP64**. `calc_energy(frame)` writes energy and charges while
preserving existing forces. `calc_energy(const Frame&)` updates only the method result.
`calc_forces(frame)` overwrites energy, charges and forces. An explicit
`last_result()` after a nested solve gives the molecular dipole in Debye,
charges and any requested forces.
Stress, non-CHNO species and periodic cells are rejected.
Mounted calculations require neutral singlets. In a driver, trial evaluations stage the electronic history;
only a successful complete parent step accepts it. Between chunks, changes to
coordinates, velocities, elements or atom count are picked up before the
forces are prepared. Unsupported cell changes raise an error and can be corrected
on the same object.

## MNDO and PM3 ions

For an isolated molecule, set `charge` to the signed molecular charge in units
of the elementary charge. A positive charge removes electrons. A negative
charge adds them. Keep `multiplicity=1`. Count 1, 4, 5 and 6 valence electrons
for H, C, N and O, respectively, then subtract the charge. The result must be
positive and even, with at most two electrons per orbital. H supplies one
orbital and C, N and O each supply four. Ammonium (NH₄⁺) has 8 electrons in
8 orbitals. Methanoate (HCOO⁻) has 18 electrons in 13 orbitals.

This example calculates the forces on methanoate and checks its net charge.
See the [roadmap](../roadmap/semiempirical.md) for backend limits.

```python
import atomiverse as atv
import molpy
import numpy as np

frame, atoms = molpy.Frame(), molpy.Block()
frame.meta["units_style"] = "metal"
atoms.insert("atomic_number", np.array([6, 8, 8, 1], dtype=np.uint32))
atoms.insert("x", np.array([0.0, 1.22, -0.61, -0.58]))  # Å
atoms.insert("y", np.array([0.0, 0.08, 1.12, -0.94]))
atoms.insert("z", np.array([0.0, 0.03, -0.04, 0.08]))
frame["atoms"] = atoms

for model in (atv.semiempirical.MNDO, atv.semiempirical.PM3):
    method = model(charge=-1, multiplicity=1)
    forces = method.calc_forces(frame)  # eV/Å in input atom order
    assert abs(sum(method.last_charges()) + 1) < 1e-8
    print(model.__name__, "energy (eV)", method.last_energy())
    print("Heat of formation (eV)", method.last_heat_of_formation())
```

Both methods keep their own fitted parameters and core charges. Neutral
molecules use analytic Slater overlaps. Ions use the STO-6G approximation
and the rounded integral constants 27.21 eV per Hartree and 0.529177249 Å
per bohr. The two conventions can affect energy differences between charge
states. For an ion, the heat of formation in eV equals the total SCF energy
minus the isolated atomic electronic energies plus the experimental atomic
heats converted at 23.061 kcal/mol per eV. The Mulliken charges sum to
the specified charge before rounding.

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
write the method's atomic charges. Successful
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

method = atv.semiempirical.AM1()
result = method.calc_energy(frame)
print("Dipole (D)", result.dipole_debye, "Magnitude (D)", result.dipole_norm_debye)
forces = method.calc_forces(frame)
print("Dipole after forces (D)", method.last_result().dipole_debye)
```

Python returns a snapshot from `calc_energy` and `last_result()`. The
latter also gives the result after a nested evaluation. Each vector is an
owned NumPy copy.

If Python rejects a Frame or the native solve fails, `last_result()`
reports `converged` as `False` and both dipole properties as `None`.
Snapshots returned by earlier successful calls keep their values.

Both properties are also `None` when the dipole is unavailable, including
on the AM1 MPI energy task. A zero dipole has three zero components and
magnitude zero.

In C++, `dipole_debye` and `dipole_norm_debye()` are optional. Copy the
result to keep it across evaluations. Forces use the same SCF dipole even when the
gradient uses a corrected density.

To run a CUDA evaluation with the same Frame, continue with this example.

```python
method = atv.semiempirical.AM1(device="cuda")
method.set_convergence(density_tol=1e-10, energy_tol=1e-12)
method.set_max_iter(1000)
force = method.calc_forces(frame)  # owned (N, 3) array; also writes E/q/F to frame
snapshot = method.last_result()
print("Dipole (D)", snapshot.dipole_debye, "Magnitude (D)", snapshot.dipole_norm_debye)
result = method.calc_energy(frame)  # energy_ha, converged, iterations; overwrites E/q, preserves frame forces
energy_ev = frame.meta["energy"]

evaluation = atv.Evaluate(device="cuda", units="metal").set_evaluator(method)
evaluation.run(frame)
```

Python CUDA `Minimize` accepts these methods with `SteepestDescent` only; other
optimizers raise. In C++ the CUDA driver also takes LBFGS. Continue a
Python CUDA MD run with the same Frame object; mutate its input columns between
chunks. Replacing that Python object is not a continuation operation.

## Molecular neighbor coverage

AM1, RM1, MNDO, PM3 and PDDG/PM3 use every atom pair, including distant pairs.
Standalone `calc_energy` and `calc_forces` prepare a full neighbor list
for the current molecule. For a method mounted on a CPU driver, call
`set_neighbor` with a cutoff covering the largest separation in the
unwrapped molecule in the driver's length units. Allow for motion,
line-search trials and Hessian displacements. The skin is extra space
for list reuse. It does not extend the cutoff.

The driver requests full rows. Each periodic image refers back to its
own atom, so a pair contributes once to the core Hamiltonian, Fock
matrix and analytic force. Missing or incomplete coverage raises an
error before the SCF. A rejected trial leaves the accepted density
available for the next solve.

## Example code

```cpp
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/core/stage.h"

cpu::Frame frame(3);  // water: kAtom_atomic_number = 8, 1, 1 and positions in Å

cpu::Evaluate eval;
eval.set_units("metal");                       // Å, eV
eval.set_neighbor(cpu::NeighborList<>{3.0, 0.3});  // cutoff and skin in Å
eval.on(evaluate::Phase::evaluate)
    .add(cpu::semiempirical::AM1{});
eval.build();
eval.run(frame);

double E_eV = frame.meta.get(kEnergy);
// charges in kAtom_charge; forces in kAtom_fx/fy/fz
```

Like Gaussian SCF, bind it with `.on(phase).add(...)` or `set_evaluator`.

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
md.set_neighbor(atv.neighbor.NeighborList(3.0, 0.3))  # cutoff and skin in Å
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
opt.set_units("metal");
opt.set_neighbor(cpu::NeighborList<>{3.0, 0.3});  // cutoff and skin in Å
opt.set_optimizer(cpu::minimizer::LBFGS{5, 0.02, 8});
opt.add_criterion(cpu::ForceConverged{/*max_f*/0.2, /*rms_f*/0.1,
                                      /*max_d*/0.1, /*rms_d*/0.05, /*dE*/1e-3});
opt.on(minimizer::Phase::force)
   .add(cpu::semiempirical::AM1{});
opt.build();
opt.run(frame, 50);
```

## Validation and performance

Run the semiempirical Python tests from the repository root with
`python -m pytest python/tests/semiempirical`.

`regressions/test_force.py` checks that the AM1 and RM1 forces are the derivative of
the energy, and `python/tests/semiempirical/test_nddo_sqm.py` compares energies and charges with
reference programs. The [linked record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/am1/REFERENCE.md)
compares energy, heat of formation, charges and all force components with OpenMOPAC.
Do not mix an experimental heat of formation with a model total energy.

The [force benchmark](https://github.com/MolCrafts/Atomiverse/blob/master/benchmarks/perf/semiempirical/nddo_forces/README.md)
times complete calls and counts C++ allocations. The
[energy benchmark](https://github.com/MolCrafts/Atomiverse/blob/master/benchmarks/perf/semiempirical/nddo_energy/README.md) separates
CPU and CUDA calls with a host Frame from nested CUDA solves.

## Questions for reflection

Which atomic reference terms cancel between isomers of the same composition? Why should an inexpensive optimized geometry be checked before using it in a different electronic method?
