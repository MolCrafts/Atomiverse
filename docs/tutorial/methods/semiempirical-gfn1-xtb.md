# GFN1-xTB

GFN1-xTB (Grimme, Bannwarth, Shushkov, *J. Chem. Theory Comput.* **13**, 1989
(2017)) is first-generation extended tight binding on a Stewart STO-\(n\)G
valence basis: EHT \(H^0\) from overlap, shell-resolved Klopman–Ohno SCC,
on-site third-order \(\Gamma q^3\), exponential pair repulsion and D3(BJ) with
the GFN1 damping set. GFN-xTB is **not** DFTB3: the Hamiltonian and the tables
differ.
For isolated calculations the xtb 6.8.0 convention limits coordination
and repulsion to 25 Bohr. Dispersion switches smoothly to zero between
49.95 and 50 Bohr. The long-range shell Coulomb interaction remains active
beyond both distances. These limits also apply to the analytic forces.

For a molecule, `calc_energy`, `calc_forces` and `single_point` register a
full neighbor list. When mounting the method on a CPU driver, call
`set_neighbor` with a cutoff larger than the longest distance between
atoms throughout the run, including any displacements for a Hessian.
Measure distances on the unwrapped molecule in the driver's length unit.
The skin is extra space for motion. Missing partners cause an error before
the method writes energy, charges or forces.

## Phosphorus and sulfur

For an isolated molecule, pass atomic numbers and Cartesian coordinates in Å.
This distorted phosphine sulfide has 14 valence electrons and 24 orbitals.
The [roadmap](../../roadmap/semiempirical.md) lists element coverage by backend.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(30.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([15, 16, 1, 1, 1], dtype=np.uint32))
xyz = np.array([[0, 0, 0], [0.12, -0.08, 1.94], [1.31, 0.03, -0.53], [-0.62, 1.18, -0.44], [-0.71, -1.11, -0.48]])
for key, column in zip("xyz", xyz.T, strict=True):
    atoms.insert(key, column.copy())
frame["atoms"] = atoms
method = atv.semiempirical.GFN1(electronic_temperature=300, device="cpu")
method.set_convergence(2e-9)
method.set_max_iter(500)
forces = method.calc_forces(frame)  # eV/Å
print(method.last_energy(), method.last_charges())  # eV, e
```

P and S each supply one 3s, three 3p and five real 3d orbitals.
Their neutral shell populations are \((2,3,0)\) and \((2,4,0)\).
The empty d shell still uses valence scaling and participates in the
self-consistent charge calculation. For an energy and charge calculation
alone, call `method.calc_energy(frame)`.

## Molecular dipole

After `calc_energy(frame)` or `calc_forces(frame)`, read a copy of the
Cartesian dipole in e Bohr, independent of the Frame units.

```python
mu_x, mu_y, mu_z = method.last_dipole()
```

The dipole includes both the Mulliken charge contribution and the atomic
dipoles of the converged density. It uses the same input origin as
`set_electric_field`. Translating all atoms by \(\mathbf d\) Bohr changes the
dipole by \(Q\mathbf d\) e Bohr for net charge \(Q\) in elementary charges.
For a neutral molecule the dipole stays the same.

A lattice has no molecular dipole. The getter raises `RuntimeError` for a
lattice, before the first successful calculation, after a failed evaluation
or when a change of settings clears the result.

## Molecular GBSA

To put the molecule above in water, select a fitted solvent before the
force calculation. The example uses the electronic unit style.

```python
vacuum = method.last_energy()
method.set_solvation(atv.semiempirical.GBSA("water"))
forces = method.calc_forces(frame)  # eV/Å
print(method.last_energy() - vacuum)  # eV, including electronic relaxation
print(method.last_solvation_energy())  # eV, at the solution density
print(method.last_charges())  # Mulliken charges in e
method.set_solvation(None)  # restore vacuum
```

At each SCC iteration, the Still reaction field and hydrogen bonding
act on CM5 charges derived from the Mulliken populations. Forces include
the derivatives of the CM5 correction, Born radii and solvent-accessible
surface. The solvent energy includes a fitted shift for equal volumes of
gas and solution (1 mol/L in each phase).

Choose `water`, `acetone`, `acetonitrile`, `benzene`, `ch2cl2`, `chcl3`,
`cs2`, `dmso`, `ether`, `methanol`, `thf` or `toluene`. Read
`method.solvation.probe_radius` for the GFN1 probe radius in Å.
To switch to ALPB, pass `atv.semiempirical.ALPB("water")` instead.
Both models require an isolated molecule containing only H, C, N, O, P
and S. Standalone calls register the full neighbor list. In a driver,
supply a full list spanning the molecule.

## Save and restore a solvent

GFN1 starts in vacuum. The read-only `method.solvation` property returns
an independent copy of the ALPB or GBSA model, or `None` for vacuum. You can save that value
and pass it back to `set_solvation` after changing or clearing the solvent.

```python
import atomiverse as atv

method = atv.semiempirical.GFN1(electronic_temperature=300, device="cpu")
method.set_solvation(atv.semiempirical.ALPB("water"))
saved = method.solvation
method.set_solvation(atv.semiempirical.ALPB("acetone"))
assert method.solvation.solvent == "acetone"
method.set_solvation(None)
assert method.solvation is None
assert saved.solvent == "water"
method.set_solvation(saved)
assert method.solvation.solvent == "water"
```

You can switch solvents between standalone `calc_energy` or `calc_forces`
calls. Changing the solvent clears the previous results. When using a driver,
choose the solvent before the driver builds the method and register a full
neighbor list spanning the molecule. See the GFN1 ALPB row in the
[backend roadmap](../../roadmap/semiempirical.md#3-extended-tight-binding-xtb).

## Boron and silicon in vacuum

Use atomic numbers 5 for B and 14 for Si in the Frame. Keep the default
cluster boundary and vacuum. A neutral B atom contributes three electrons
in 2s and 2p with populations \((2,1)\). A neutral Si atom contributes four
electrons in 3s, 3p and 3d with populations \((2,2,0)\). The five empty
3d orbitals allow polarization and use the same scaling as those of P and S.
At 300 K, call `atv.semiempirical.GFN1(electronic_temperature=300)` and
use `calc_forces(frame)` for both the energy and forces.

## Fluorine and chlorine in vacuum

Each F or Cl atom contributes seven valence electrons. F has four spatial
orbitals (2s, 2p) with neutral shell populations \((2,5)\). Cl has nine
(3s, 3p, 3d) with populations \((2,5,0)\). Its five empty 3d orbitals use
valence scaling and enter the charge calculation.

This isolated chlorofluoromethane molecule has 20 valence electrons. The spectrum
includes all 21 spatial levels, even the unoccupied ones.

```python
import atomiverse as atv
import molpy
import numpy as np

molecule = molpy.Frame()
molecule.meta["units_style"] = "electronic"
molecule.box = molpy.Box.cube(30.0)
sites = molpy.Block()
sites.insert("atomic_number", np.array([6, 17, 9, 1, 1], dtype=np.uint32))
positions = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.07, -0.05, 1.82],
        [1.30, 0.05, -0.46],
        [-0.52, 0.90, -0.33],
        [-0.49, -0.88, -0.40],
    ]
)  # Å
for axis, values in zip("xyz", positions.T, strict=True):
    sites.insert(axis, values.copy())
molecule["atoms"] = sites

gfn = atv.semiempirical.GFN1(0, 1, 300, device="cpu")
gfn.set_convergence(2e-9)
gfn.set_max_iter(500)
print(gfn.calc_forces(molecule))  # eV/Å
print(gfn.last_energy(), gfn.last_charges())  # eV, e
print(gfn.last_orbital_energies())  # eV
```

Keep the default cluster boundary and vacuum for all halogens. Selecting a
lattice, ALPB or GBSA for these atoms raises `ValueError` on evaluation.
See the [GFN1 roadmap](../../roadmap/semiempirical.md#3-extended-tight-binding-xtb)
for backend coverage.

## Uniform molecular electric field

For an isolated water molecule, set the Cartesian field in Hartree per
elementary charge per Bohr. Keep the same input coordinates when comparing
two fields. This example uses a water Frame in electronic units.

```python
import atomiverse as atv
import molpy
import numpy as np

water = molpy.Frame()
water.meta["units_style"] = "electronic"
water.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
xyz = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.10]])  # Å
for key, column in zip("xyz", xyz.T, strict=True):
    atoms.insert(key, column.copy())
water["atoms"] = atoms

method = atv.semiempirical.GFN1(device="cuda")
method.calc_energy(water)
zero = method.last_energy()
method.set_electric_field((0.002, 0.0, 0.0))
forces = method.calc_forces(water)  # eV/Å
print(method.electric_field, method.last_energy() - zero)  # atomic units, eV
method.set_electric_field((0.0, 0.0, 0.0))
```

The potential vanishes at the input origin. Each SCC iteration includes
the field in the shell potentials. The site contribution is
\(-\sum_A Q_A \mathbf F \cdot \mathbf R_A\), with Mulliken charges
\(Q_A\) in elementary charges and positions in Bohr. The Hamiltonian
also couples the field to the first moment of each orbital product about
its midpoint. Translating an ion
of charge \(Q\) by \(\mathbf d\) changes its energy by
\(-Q\mathbf F\cdot\mathbf d\) Hartree. The net force is \(Q\mathbf F\).
Changing the field clears the previous results. Setting it to zero restores
the field-free calculation.

When running GFN1 in a driver, register a neighbor list that covers every
pair in the molecule. The charge interaction has no distance cutoff. Standalone `calc_energy` and `calc_forces`
calls register the list automatically.

## Bromine and iodine in vacuum

Br (atomic number 35) and I (53) each contribute seven valence electrons
and nine spatial orbitals. The shells are 4s, 4p, 4d for Br and 5s, 5p,
5d for I. Both have neutral populations \((2,5,0)\). For example, replace
Cl and F in the preceding example to calculate bromoiodomethane, CH₂BrI.

```python
sites["atomic_number"] = np.array([6, 53, 35, 1, 1], dtype=np.uint32)
positions[1:3] = [[0.07, -0.05, 2.15], [1.83, 0.02, -0.66]]  # Å
for axis, values in zip("xyz", positions.T, strict=True):
    sites[axis] = values.copy()
molecule["atoms"] = sites
method = atv.semiempirical.GFN1(electronic_temperature=300)
forces = method.calc_forces(molecule)  # eV/Å
print(method.last_energy(), method.last_charges())  # eV, e
```

The default cluster boundary and vacuum are required. With an N, O, P or S
acceptor, the nearest atom to Br or I defines the halogen-bond direction.
The energy and forces include the directional correction for acceptors
within 20 Bohr. Standalone calls register the required neighbor list.
In a driver, register a full list spanning the molecule.

## Electronic temperature

Use `cpu::semiempirical::GFN1{charge, multiplicity, electronic_temperature}`
for an isolated molecule in vacuum. The defaults are 0, 1 and
0 K. The temperature must be finite and nonnegative. At or below 0.1 K the
occupations are integers. Above that threshold the chemical
potential adjusts at every SCC iteration to conserve electron count.
The solver measures it relative to the highest occupied orbital in units
of \(k_B T\), so degenerate levels can share electrons even just above 0.1 K.
If CPU SCC exhausts `max_iter`, the exception reports the maximum shell
charge residual and `tol` in scientific notation (electrons).

For weakly coupled groups of atoms, CPU GFN1 can estimate the initial
charges with smaller orbital solves. These steps count toward
`last_scc_iterations()` and use at most half of `max_iter`, capped at 16.
Only a full molecular solve can satisfy `tol`. Atom ordering can
affect which groups the predictor finds and how many iterations it takes.

For a large closed-shell calculation on CUDA below about 1300 K, the first
charge estimates can use trace-correcting density matrix purification. These estimates
count toward `last_scc_iterations()` and use at most 32 iterations and at
most half of `max_iter`. Single precision estimates the initial projector
and its changes around a double precision reference. Only a full double
precision diagonalization with the requested electronic temperature can
pass the charge tolerance or supply orbital energies and forces.

Between full solves with thermal occupations, large closed shells on CUDA
predict the charges from the first-order response of the occupations and
orbitals. A prediction never passes the charge tolerance either, so every
accepted result comes from a full solve.

### Open shells

Set `multiplicity` to one plus the number of unpaired electrons
(xtb's `--uhf` argument). For example, removing one electron from water
leaves seven valence electrons in a doublet.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.array([0.0, 0.96, -0.24]))
atoms.insert("y", np.array([0.0, 0.0, 0.93]))
atoms.insert("z", np.zeros(3))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(30.0)
method = atv.semiempirical.GFN1(charge=1, multiplicity=2, device="cpu")
forces = method.calc_forces(frame)
print(method.last_occupations())  # 2 2 2 1 0 0 0 0
levels = method.last_orbital_energies()
print(levels)  # eight spatial levels, in eV
print(method.last_homo_lumo_gap())  # levels[4] - levels[3], in eV
```

### Orbital spectrum and gap

For neutral water, use the same Frame with a singlet calculation. At
10000 K some electrons occupy the fifth level. The fourth and fifth
levels still define the gap.

```python
method = atv.semiempirical.GFN1(device="cuda", electronic_temperature=10000)
method.calc_energy(frame)
levels = method.last_orbital_energies()
print(levels, method.last_homo_lumo_gap())  # eV
```

The spectrum contains every eigenvalue of the last converged SCC Hamiltonian
in ascending order. Each entry corresponds to the occupation at the same
index. Repeated levels and empty orbitals are included. The gap uses the
integer alpha count `h = (N + u) // 2` and equals `levels[h] - levels[h - 1]`.
Heating can give the LUMO a small occupation without changing this index.
Both results use eV in every Frame unit style.

Read the results after `calc_energy`, `calc_forces` or a run of `Evaluate` that
borrows the method. Python returns an independent array. The C++ span lasts
until the next evaluation or a change of SCC controls. With zero or all
alpha levels filled, the spectrum is available but the gap is NaN.
Before the first successful calculation, after a failure or after a change
to an SCC control, the spectrum is empty and the gap is NaN.

On CPU, a failed SCC solve or a change to the convergence tolerance, mixing
fraction or iteration limit resets the method to its initial result state.
The orbital energies, occupations and charges are empty. The gap, free energy
and internal energy are NaN. The electron count, entropy, SCC iteration count
and residual are zero. Setting a control to its current value or passing a
value the setter rejects preserves the previous result. A failed
`calc_energy` or `calc_forces` call leaves the Frame unchanged.

Subtract the molecular charge from the neutral valence count to get N.
At or below 0.1 K with u unpaired electrons, (N − u)/2 orbitals hold pairs, followed by u
singly occupied orbitals. Both counts must be nonnegative integers and
their sum must fit the basis. The two spins share one orbital spectrum
and one charge density. There is no spin polarization term. Above 0.1 K two chemical potentials keep
(N + u)/2 alpha and (N − u)/2 beta electrons. The returned occupations
sum the two channels. Open shells use the xtb 6.8.0 Boltzmann constant
(3.166808578545117 × 10⁻⁶ Ha/K) for both filling and free energy.
Singlets retain the run-independent CODATA 2018 constant.

For the same water ion, use `device="cuda"` to evaluate the forces on a GPU.
The forces are the negative gradient of the electronic free energy. Read
`last_entropy()` in units of the Boltzmann constant and `last_occupations()`
in electrons per spatial orbital.

```python
hot = atv.semiempirical.GFN1(charge=1, multiplicity=2, electronic_temperature=20000, device="cuda")
forces = hot.calc_forces(frame)
print(hot.last_entropy(), hot.last_occupations())
```

### Thermal singlets

In Python, choose `device="cuda"` for the CUDA solver or omit the device
argument for CPU. This water example uses Å and eV. The occupation and
charge arrays are independent copies.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.array([0.0, 0.96, -0.24]))
atoms.insert("y", np.array([0.0, 0.0, 0.93]))
atoms.insert("z", np.zeros(3))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(30.0)
method = atv.semiempirical.GFN1(electronic_temperature=10000, device="cuda")
forces = method.calc_forces(frame)
print(frame.meta["energy"], forces, method.last_occupations())
orders = method.last_bond_orders()
print(orders[0, 1], orders[0, 2])  # O-H bond orders
```

To mount the same instance, continue with the same device and Å/eV units.
The driver retains the method and requests its analytic forces. After an SCC
failure, correct the controls and rerun the same evaluation.

```python
frame.meta["units_style"] = "metal"
evaluation = atv.Evaluate(device=method.device, units="metal").set_evaluator(method)
evaluation.run(frame)
print(method.last_charges(), method.last_scc_residual())
```

For a single point, `calc_energy`, `calc_forces` and CUDA `Evaluate` use the original
Frame coordinates even in single precision. Reusing the Frame preserves
that geometry. In dynamics, GFN1 reads the current device coordinates
at the integration precision.

This example stretches hydrogen to 2.35 Å. At 10000 K the lowest two
orbitals contain about 1.348 and 0.652 electrons.

```cpp
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include <iostream>

int main() {
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(30);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = i * 2.35;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
    }
    cpu::semiempirical::GFN1 method{0, 1, 10000};
    method.calc_forces(frame);
    std::cout << frame.meta.get(kEnergy) << " eV\n";
    for (double n : method.last_occupations())
        std::cout << n << " electrons\n";
}
```

Use `method.calc_energy(frame)` for energy alone. It leaves existing forces intact.
`method.calc_forces(frame)` replaces them and also writes the free energy. Both
calls use Frame units (Å and eV by default). A driver asks an attached method
for forces unless the step needs the energy alone, as a Monte Carlo trial does.

For a CUDA translation unit replace the GFN1 header with
`atomiverse/cuda/semiempirical/gfn1.cuh` and use
`cuda::semiempirical::GFN1`. Keep the host `cpu::Frame`. The device eigensolver
needs dense matrices that fit device memory and 32-bit indexing.
Count two orbitals per H and four per C, N
or O. The driver reports invalid overlap and failed SCC on retrieval.
Read diagnostics only after a successful return.

The Frame receives Helmholtz free energy \(A=U-TS\) and the requested
forces \(-\nabla A\) in run units. After a successful evaluation,
`last_energy()` and `last_internal_energy()` report A and U in the same unit,
`last_entropy()` gives S in units of the Boltzmann constant, and
`last_electron_count()` gives the density trace. `last_charges()` returns
Mulliken charges in Frame order, positive for electron loss. Copy charge
and occupation spans before running the method again.

After either energy or force evaluation, `last_bond_orders()` returns the
dimensionless Wiberg matrix. Both axes follow the Frame atom order. For a
closed shell the entry for distinct atoms \(A,B\) is
\(\sum_{\mu\in A,\nu\in B}(PS)_{\mu\nu}(PS)_{\nu\mu}\), where \(S\) is the
overlap and \(P\) includes the converged occupations at the chosen temperature.
The matrix is symmetric with a zero diagonal. It retains even small entries
between distant atoms. Python returns an independent NumPy array with shape
`(N, N)`, or `(0, 0)` before a successful call and after a failed calculation.
This includes a Frame rejected by `Evaluate.run` before the calculation starts.
A successful retry supplies a new matrix.

## Method

Internal energy on the public surface (internals in Hartree / Bohr):

\[
E = E_{H^0} + E_{\gamma} + E_{\Gamma} + E_{\mathrm{rep}} + E_{\mathrm{D3}} + E_{\mathrm{XB}}
  = \mathrm{Tr}(P H_0)
  + \tfrac12 q\,\gamma\,q
  + \tfrac13 \Gamma q^3
  + E_{\mathrm{rep}}
  + E_{\mathrm{D3}} + E_{\mathrm{XB}}.
\]

| Term | Role |
| ---- | ---- |
| \(E_{H^0}=\mathrm{Tr}(P H_0)\) | Occupied density on a CN-shifted EHT Hamiltonian; \(S\) from Stewart STO-\(n\)G |
| \(E_\gamma=\tfrac12 q\,\gamma\,q\) | Shell-resolved Klopman–Ohno SCC (\(g_{\exp}=2\), harmonic-mean hardness) |
| \(E_\Gamma=\tfrac13\sum_A\Gamma_A q_A^3\) | On-site third-order; frozen-\(q\) \(\partial E_\Gamma/\partial R=0\) |
| \(E_{\mathrm{rep}}\) | Classical pair \(Z^{\mathrm{eff}}_A Z^{\mathrm{eff}}_B\,e^{-\sqrt{\alpha_A\alpha_B}\,r^{1.5}}/r\) |
| \(E_{\mathrm{D3}}\) | Molecular D3(BJ); GFN1 set \(s_6=1\), \(s_8=2.4\), \(a_1=0.63\), \(a_2=5.0\) (xtb \(s_9=0\)) |
| \(E_{\mathrm{XB}}\) | Directional halogen-bond correction for Br and I donors |

1. **Basis / overlap.** Per-element STO-\(n\)G primitives
   (Stewart and Pietro coefficients). H: 1s (4G, valence) + 2s (3G,
   polarization, Gram–Schmidt against 1s), i.e. hydrogen is double-ζ.
   B/C/N/O/F use 2s and 2p (6G). Si/P/S/Cl use 3s and 3p (6G) and 3d (4G).
   Br and I use the same contraction sizes for shells 4 and 5, respectively.
   For a Gaussian pair with exponents \(a,b\), let \(v=1/[2(a+b)]\).
   The angular average of two solid harmonics at the product centre is
   \(fg+v\nabla f\cdot\nabla g+(v^2/2)\nabla^2 f:\nabla^2 g\),
   where the last term contracts the two Hessians. Traces vanish and
   polynomials through d have no higher derivatives. Grouping terms by
   powers of the centre offsets lets all orbital pairs share three radial
   sums. Differentiating those sums and the angular factors gives the
   overlap gradient with the same primitive screening.
2. **EHT \(H^0\).** On-site \(h_l - k_{\mathrm{CN},l}\,\mathrm{CN}_A\) with D3
   exponential coordination numbers (Pyykkö \(r_{\mathrm{cov}}\), \(k_1=16\)).
   Both B levels have zero coordination shift.
   Off-site
   \[
   H^0_{\mu\nu}
     = \tfrac12(h_\mu+h_\nu)\,k_{\mu\nu}
       \bigl(1+k_{\mathrm{poly},\mu}\sqrt{R/(r_\mu+r_\nu)}\bigr)
       \bigl(1+k_{\mathrm{poly},\nu}\sqrt{R/(r_\mu+r_\nu)}\bigr)
       S_{\mu\nu},
   \]
   \(k_{\mu\nu}\) from \(k_s=1.85\), \(k_p=2.25\), \(k_d=2.00\), \(k_{sp}=2.08\),
   \(k_{\mathrm{diff}}=2.85\) (polarization) and \(k_{\mathrm{EN}}=-7\times10^{-3}\) on
   \((\Delta\chi)^2\). The valence pair factors are 0.96 for H-H,
   0.95 for B-H, 1.04 for N-H, 0.97 for B-P and 1.01 for Si-N.
   Mixed pairs with d use the arithmetic mean of
   the shell factors, including \(k_{\mathrm{diff}}\) for hydrogen 2s.
3. **SCC.** Shell charges \(q_i = n_i^0 - n_i\) (Mulliken). Klopman–Ohno
   \(\gamma_{ij}\) with \(g_{\exp}=2\) and harmonic-mean shell hardness.
   On-site third-order \(E_{\Gamma}=\frac13\sum_A\Gamma_A q_A^3\). Anderson
   mixing uses the fraction `mix_beta`. For \(M\) shells, both backends retain up
   to \(\min(16, \max(6, \lfloor\sqrt{M}\rfloor))\) residuals.
   For open shells above 0.1 K with at most 512 spatial orbitals, CUDA
   uses a Newton step. It differentiates the Mulliken populations at fixed
   alpha and beta counts. Each spin has its own Fermi level shift. Their
   responses add to give the shell charge Jacobian, including the derivative
   of the on-site third-order potential. A second solve with that Jacobian
   corrects for curvature along the Newton direction when the correction
   is smaller than the step. Near convergence the solver can reuse the
   last Jacobian for one step. If the residual stops decreasing,
   the solver returns to Anderson mixing. Larger systems use Anderson mixing
   throughout to limit the memory needed for orbital transitions.
   Each convergence check and the final density use a full diagonalization.
   Both backends require \(\max|\Delta q_{\mathrm{shell}}| <
   \texttt{tol}\). Equality requires another iteration. A negative or
   nonfinite residual stops the calculation with an error before results
   are published. Use spin-summed occupations in both the density and energy-weighted density.
4. **Repulsion.**
   \[
   E_{\mathrm{rep}}
     = \sum_{A<B}
       \frac{Z_A^{\mathrm{eff}} Z_B^{\mathrm{eff}}}{R}
       \exp\bigl(-\sqrt{\alpha_A\alpha_B}\,R^{1.5}\bigr).
   \]
5. **Dispersion.** Molecular D3(BJ), GFN1 set above.

Parameter path: static tables → D3 exponential CN → shifted atomic levels
\(\varepsilon_{A\ell}\) → \(H/S\) → generalized eigen → Mulliken shell \(q\) →
shell SCC → repulsion/D3 → \(E/F\), with static parameters in
`basis_data/gfn1_tables.h`. Unsupported \(Z\) throws.

| Path | Role |
| ---- | ---- |
| `gfn1.h` | Public `GFN1` |
| `basis_data/gfn1_tables.h` | GFN1 element rows, pair factors and global scales |
| `src/cpu/semiempirical/gfn1.cpp`, `gfn1_build.cpp` | Model selection and workspace setup |
| `src/cpu/semiempirical/gfn1_scc.cpp`, `gfn1_geometry.cpp` | Shell shifts, energy and analytic forces |
| `basis_data/gfn1_gbsa.h`, `src/cpu/semiempirical/gfn_born.cpp` | GBSA fits, Born radii and solvent-accessible surfaces |

## Oracle

The [reference record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/gfn1-xtb/REFERENCE.md)
compares energies, forces, occupations and charges with **xtb 6.8.0** for
methane, water, stretched hydrogen and formamide at 0, 300, 10000 and 20000 K.
For P and S the 300 K singlet tests compare H₃PS with formamide, P₂H₄
and H₂S₂ against xtb 6.8.0 at accuracy 0.0001. The absolute limits are
0.00001 eV per molecule, 0.000001 e per charge and 0.0001 eV/Å per force
component. The shell residual limit is 2 × 10⁻⁹ e, applied to the maximum
here and the RMS in the reference.

For HF, CH₃Cl and CH₂FCl, the 300 K singlet tests use xtb 6.8.0
at accuracy 0.0001. Absolute error limits are 0.0001 eV for the molecular
free energy and each spatial level, 0.0001 e for each Mulliken charge and
0.001 eV/Å for each force component.

CH₃Br, CH₃I, CH₂BrI and CH₃I with water use the same 300 K settings and
limits for free energies, Mulliken charges and signed force components.

The sections below use **xtb 6.7.1** (`OMP_NUM_THREADS=1`, `--acc 0.01`, SCF
\(10^{-8}\) Eh). Energies convert with
\(E[\mathrm{eV}] = E[\mathrm{Ha}] \times 27.211386245988\)
(`units::kHartreeInEv`).

```text
oracle: xtb
oracle_version: 6.7.1
```

Build with `ATV_BUILD_SEMIEMPIRICAL`, and `ATV_BUILD_EVALUATE` for
`cpu::Evaluate`.

## Limitations

- Vacuum clusters accept H, B, C, N, O, F, Si, P, S, Cl, Br and I.
  Lattice and solvent calculations accept H, C, N, O, P and S.
- Only Br and I have fitted halogen-bond donor terms in this set.
- No CPCM-X/ddCOSMO, spin polarization or sTDA. GFN-FF is
  classical and outside this method.

Sibling methods: GFN0 is [`gfn0-xtb-forces`](semiempirical-gfn0-xtb.md#gfn0-xtb-forces);
GFN2 forces [`gfn2-xtb-forces`](semiempirical-gfn2-xtb.md#gfn2-xtb-forces); AES-in-Fock
[`gfn2-aes-fock`](semiempirical-gfn2-xtb.md#gfn2-aes-fock); GFN1/2 Hessian
[`gfn-xtb-analytic-hessian`](semiempirical-gfn2-xtb.md#gfn-xtb-analytic-hessian).
IPEA energy / \(G\) / FD Hessian / VIP/VEA are [`ipea-xtb-small`](semiempirical-ipea-xtb.md#ipea-xtb-small) /
[`ipea-xtb-forces`](semiempirical-ipea-xtb.md#ipea-xtb-forces) /
[`ipea-xtb-analytic-hessian`](semiempirical-ipea-xtb.md#ipea-xtb-analytic-hessian) /
[`ipea-xtb-vip`](semiempirical-ipea-xtb.md#ipea-xtb-vip).

## References

- S. Grimme, C. Bannwarth, P. Shushkov, *J. Chem. Theory Comput.* **13**,
  1989 (2017), DOI [10.1021/acs.jctc.7b00118](https://doi.org/10.1021/acs.jctc.7b00118)
- C. Bannwarth, E. Caldeweyher, S. Ehlert, A. Hansen, P. Pracht, J. Seibert,
  S. Spicher, S. Grimme, *WIREs Comput. Mol. Sci.* **11**, e01493 (2021) (xtb)
- xtb inputs and outputs: [`tools/tb_oracle/inputs/xtb`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/tb_oracle/inputs/xtb)

## gfn1-xtb-organic — CH₄ organic energy {#gfn1-xtb-organic}

### Summary

GFN1-xTB total energy for isolated methane. xtb 6.7.1 gives −4.274232224875 Ha
= −116.30778398 eV, and the zero-temperature xtb 6.8.0 value is
−116.30778402676677 eV. Atomiverse agrees with the latter within
2 × 10⁻¹¹ eV at `tol = 1e-11`.

### System and settings

| Item | Setting |
| ---- | ------- |
| System | CH₄, tetrahedral, C at origin; H at \(\pm s,\pm s,\pm s\) with \(s=1.09/\sqrt{3}\), \(r(\mathrm{C{-}H})=1.09\) Å |
| Spin / charge | Closed-shell (`--uhf 0`, `multiplicity = 1`), charge 0 (`--chrg 0`) |
| Cell | cubic 20 Å (xtb: molecular) |
| Basis | 12 AOs (C 2s2p + 4×H 1s2s), 10 shells, 8 electrons |
| Forces | not requested (`calc_energy`) |
| SCC | `tol = 1e-8`, `max_iter = 80` |

Occupation is integer: the CH₄ HOMO–LUMO gap is ~10 eV, so xtb's 300 K Fermi
fill is integer here.

```cpp
cpu::Frame frame(5);                      // C at origin, H at (±s, ±s, ±s), s = 1.09 / std::sqrt(3.0)
frame.box = cpu::Box::cubic(20.0);
cpu::semiempirical::GFN1 gfn1;
gfn1.set_convergence(1e-8);
gfn1.set_max_iter(80);
gfn1.calc_energy(frame);
const double e_eV = frame.meta.get(kEnergy);  // [eV]
```

### Validation (vs xtb)

Command: `xtb mol.xyz --gfn 1 --chrg 0 --uhf 0 --acc 0.01`.

**xtb energy decomposition (Ha):**

| Term | Ha |
| ---- | --: |
| SCC (electronic) | −4.340066348203 |
| → electrostatic | 0.000089060808 |
| repulsion | 0.066288872935 |
| dispersion | −0.000454749608 |
| halogen | 0 |
| **Total** | **−4.274232224875** |

xtb needs 9 SCC iterations. The molecule is tiny: xtb takes about 0.02 s and
`Evaluate` 0.01 s with one thread.

## gfn1-xtb-forces — analytic nuclear forces, off-eq H₂O {#gfn1-xtb-forces}

### Summary

Closed-form nuclear gradient of GFN1-xTB on off-equilibrium water. After one
shell-resolved Klopman–Ohno SCC solve, forces are \(\mathbf{F}=-\nabla E\) at
that density — Hellmann–Feynman + Pulay on \(\partial S\), CN/shell-polynomial
chains, \(\partial\gamma/\partial R\), pair repulsion, and D3(BJ) — written to
`frame.span(kAtom_f*)` in eV/Å. This is the quantity of xtb `--gfn 1 --grad`,
**not** a \(6N\) energy finite-difference.

### Ionic forces

The gradient is taken at the frozen SCC density. xtb prints \(\nabla E\)
[Eh/\(a_0\)]; Atomiverse stores \(\mathbf{F}=-\nabla E\) [eV/Å]:

\[
\mathbf{F}_A = -\frac{\partial E}{\partial\mathbf{R}_A}
=
\mathbf{F}_A^{H_0+\mathrm{Pulay}}
+ \mathbf{F}_A^{\mathrm{CN}}
+ \mathbf{F}_A^{\gamma}
+ \mathbf{F}_A^{\mathrm{rep}}
+ \mathbf{F}_A^{\mathrm{D3}},
\]

with pairwise accumulation (antisymmetrized bond contributions) plus CN
chains:

| Term | Contraction (schematic) |
| ---- | ----------------------- |
| Electronic \(H_0\) + Pulay | \(2\,\mathrm{Tr}\!\bigl((P\odot H_0'-W)\,\partial S/\partial R + P\,\partial\Pi/\partial R\,S\bigr)\) plus SCC shift \(V_i=\sum_j\gamma_{ij}q_j\) on \(S\); \(W=\sum_i n_i\varepsilon_i\,c_ic_i^\top\) |
| CN / shell-poly chain | \(\sum_\ell(\partial E/\partial h_\ell)\,(-k_{\mathrm{CN},\ell}\,\partial\mathrm{CN}/\partial R)\) plus \(\partial\Pi/\partial R\) of the EHT polynomial |
| SCC \(\gamma\) (frozen \(q\)) | \(q_i q_j\,(\partial\gamma_{ij}/\partial R)\) from Klopman–Ohno \(\partial\gamma/\partial r\) |
| Third-order \(\Gamma\) | on-site; frozen-\(q\) contribution is identically 0 |
| Repulsive | \(\partial E_{\mathrm{rep}}/\partial R\) of the \(e^{-\sqrt{\alpha_A\alpha_B}\,r^{1.5}}/r\) pair |
| D3 | Analytic two-body D3(BJ) forces (`gpw::D3MolecularWorkspace`, GFN1 damping) |

### System and settings

Isolated H₂O, **off-equilibrium** so \(\|F\|\neq 0\), closed shell,
`charge = 0`, cubic 20 Å cell. SCC at class defaults `tol = 1e-8`,
`max_iter = 250`.

| Atom | \(Z\) | \(x\) [Å] | \(y\) [Å] | \(z\) [Å] |
| ---- | ----: | ----: | ----: | ----: |
| O | 8 | 0.00 | 0.00 | 0.00 |
| H1 | 1 | 0.96 | 0.00 | 0.00 |
| H2 | 1 | −0.24 | 0.93 | 0.00 |

```cpp
cpu::semiempirical::GFN1 gfn1;       // charge 0, multiplicity 1
cpu::Evaluate eval;
eval.set_units("metal");             // Å, eV
eval.set_neighbor(cpu::NeighborList<>{3.0, 0.3});  // cutoff and skin in Å
eval.on(evaluate::Phase::evaluate).add_ref(gfn1);
eval.build();
eval.run(frame);
// Energy: frame.meta.get(kEnergy) [eV]; forces: kAtom_fx / fy / fz [eV/Å]
```

### Validation (xtb)

Command: `xtb mol.xyz --gfn 1 --chrg 0 --uhf 0 --acc 0.01 --grad`. Conversion
\(F=-\nabla E\times\) `units::kHartreePerBohrInEvPerAngstrom`.

**xtb \(\nabla E\) [Eh/\(a_0\)]**:

| Atom | \(\partial E/\partial x\) | \(\partial E/\partial y\) | \(\partial E/\partial z\) |
| ---- | ------------------------: | ------------------------: | ------------------------: |
| O | −3.4089559688772×10⁻³ | −1.1077217607051×10⁻³ | ~0 |
| H1 | +6.9083433839239×10⁻⁴ | −7.6331225483940×10⁻⁴ | ~0 |
| H2 | +2.7181216304849×10⁻³ | +1.8710340155445×10⁻³ | ~0 |

xtb also printed TOTAL ENERGY **−5.768641651774 Eh** and
\(\|\nabla E\|=0.004979646520\) Eh/\(a_0\).

**xtb energy decomposition (Eh):**

| Term | Eh |
| ---- | --: |
| SCC (electronic) | −5.805633868132 |
| → electrostatic | 0.050104282812 |
| repulsion | 0.037129798770 |
| dispersion | −0.000137582413 |
| halogen | 0 |
| **Total** | **−5.768641651774** |

| Quantity | xtb 6.7.1 | Difference of Atomiverse |
| -------- | --------: | -----------------------: |
| \(E\) | **−5.768641651774 Eh** | \(1.2\times10^{-7}\) eV |
| \(F_{O,x}\) | **+0.175295563850 eV/Å** | \(6\times10^{-8}\) eV/Å |
| \(F_{H2,y}\) | **−0.096212437395 eV/Å** | \(4\times10^{-8}\) eV/Å |

The analytic forces agree with central differences of the energy
(\(h=10^{-4}\) Å) within \(6.1\times10^{-7}\) eV/Å. The two xtb versions give
different oxygen y gradients for this geometry; Atomiverse agrees with 6.8.0
within 0.0001 eV/Å on every component.

### Performance

The analytic path is one SCC + one gradient; a \(6N\) FD would need 18 energy
solves. With one thread xtb takes about 0.004 s and Atomiverse
6.4×10⁻⁴ s.
