# Plane Waves

Status tables: [DFT roadmap](../roadmap/dft.md).

A crystal can be modeled by a unit cell repeated through space. Translational
symmetry then becomes a computational advantage: the orbitals can be
organized by their phase change from one cell to the next.

**Learning goals.** Interpret Bloch states, distinguish basis cutoff from
Brillouin-zone sampling, and define a reproducible silicon calculation.

**Before you begin.** [Density Functional Theory](ch05-kohn-sham-dft.md) and
the eigenproblem in [Mathematical Tools](mathematical-tools.md).

## Symmetry and reciprocal space

For a periodic potential, Bloch's theorem permits
$\psi_{n\mathbf k}(\mathbf r)=e^{i\mathbf k\cdot\mathbf r}u_{n\mathbf k}(\mathbf r)$,
where $u$ has lattice periodicity. The band index $n$ labels states and
$\mathbf k$ describes phase change between cells. Reciprocal vectors
$\mathbf G$ satisfy $e^{i\mathbf G\cdot\mathbf T}=1$ for lattice translations
$\mathbf T$. Expanding the periodic part in these vectors gives plane waves
with wavevectors $\mathbf k+\mathbf G$.

In atomic units the cutoff retains
$|\mathbf k+\mathbf G|^2/2\le E_{\mathrm{cut}}$. It controls spatial
resolution. A mesh of $\mathbf k$ points approximates a different object:
an integral over the Brillouin zone. Refining one does not replace refining
the other. Hartree and Rydberg are different units, with $1\,E_h=2$ Ry.

## Cores and electrostatics

Pseudopotentials replace selected core effects by a smoother valence
interaction. They must match element, valence partition, and functional.
Cutoff convergence solves that pseudopotential problem more accurately;
it does not recover a different all-electron Hamiltonian.

For nonzero reciprocal vector, Poisson's equation gives
$V_H(\mathbf G)=4\pi\rho(\mathbf G)/G^2$ in atomic units. The zero component
requires consistent neutrality and potential-reference conventions.
Charged periodic cells may need a compensating background and finite-size
corrections. Setting a coefficient to zero does not turn them into isolated ions.

## Periodic orbital expansions

For a molecule in a large box, localised Gaussians are efficient: a handful per
atom. For a periodic crystal the wavefunction extends over the whole lattice,
and a plane-wave expansion

\[
\psi_{n\mathbf{k}}(\mathbf{r}) =
\sum_{\mathbf{G}} c_{n\mathbf{k}}(\mathbf{G})\,
e^{i(\mathbf{k}+\mathbf{G})\cdot\mathbf{r}}
\]

is natural because:

1. **Bloch's theorem** is satisfied automatically — each **k**-point labels an
   irreducible representation of the translation group.
2. **Systematic convergence** — raising the kinetic-energy cutoff
   $E_{\mathrm{cut}}$ adds more plane waves and converges the basis toward
   completeness. There is no basis-set superposition error.
3. **FFT acceleration** — switching between reciprocal space (where kinetic
   energy and the Hartree potential are diagonal) and real space (where the
   exchange-correlation potential is local) costs only
   $\mathcal{O}(N\log N)$.

The price: plane waves are inefficient for tightly bound core electrons. The Si
$1s$ orbital oscillates on the scale of 0.1 Å and would demand an enormous
cutoff. That is why we use pseudopotentials.

## Pseudopotentials

A **norm-conserving pseudopotential** replaces the bare nuclear Coulomb
potential with a softer effective potential that, outside a core radius
$r_c$, matches the all-electron potential, while inside $r_c$ it
produces nodeless, norm-conserving pseudo valence wavefunctions with the correct
scattering properties.

The norm-conserving PW path consumes an immutable `electronic::NormConservingPotential`.
`cpu::pw::UpfPseudopotential(path)` reads scalar norm-conserving UPF data once;
`cpu::pw::GthPseudopotential(element, name)` supplies published analytic GTH
parameters. Both use the same local and Kleinman–Bylander operator path.
A UPF file supplies the valence charge $Z_{\mathrm{val}}$, radial local
potential, nonlocal projectors, optional reference atomic density and an
optional nonlinear core correction (XML `PP_NLCC`). USPP, PAW and spin-orbit
payloads, and core corrections in positional UPF v1, reject at admission. A silicon LDA
pseudopotential ships with the repository at
`tests/data/pw/Si_lda_nc.upf` (for Si,
$Z_{\mathrm{val}} = 4$).

### Bare nuclei in a periodic cell

Use `atv.pw.CoulombIon(atomic_number=1)` to treat hydrogen as a proton.
For $1 \le Z \le 118$ the nucleus contributes $Z$ electrons and the potential
$-Z/r$ in atomic units. The potential is singular at the origin. There is no
radial table, frozen core or nonlocal projector. Choose the provider directly
for a neutral 3D periodic cell. The radial UPF reader still requires smooth
local data. A mixture can include smooth norm-conserving species.

For cell volume $\Omega$ and $g=|\mathbf G|>0$, Poisson's equation gives
$v(g)=-4\pi Z/(\Omega g^2)$ and $dv/dg=-2v/g$. Both are set to zero at
$\mathbf G=0$ because the finite remainder $r(rV+Z)$ vanishes. The usual
ionic Ewald self and background terms remain. The public results give totals.
They do not separate the zero mode, projector and Ewald contributions or
decompose stress by operator.

This displaced hydrogen pair uses positions and box lengths in Å, cutoffs in
Ry and a fixed FFT grid. The three calls share a converged solution.

```python
import atomiverse as atv
import molpy
import numpy as np

bohr = 1 / 1.8897261245650618  # Å
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(8 * bohr)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([1, 1], dtype=np.uint32))
atoms.insert("mass", np.full(2, 1.008))
xyz = np.array([[3.12, 3.41, 3.72], [4.46, 3.88, 4.07]])
for axis, column in zip("xyz", xyz.T, strict=True):
    atoms.insert(axis, column * bohr)
frame["atoms"] = atoms
pw = atv.pw.PW(potentials=[atv.pw.CoulombIon(1)], ecut_ry=30, ecutrho_ry=120, xc="PBE", rounded_pw92=True)
pw.set_grid((48, 48, 48))
pw.set_mixing(0.35)
pw.set_max_iter(250)
pw.set_convergence(1e-10)
result = pw.calc_energy(frame)
if not result.converged:
    raise RuntimeError("PW did not converge")
print(result.energy_ha)  # Ha
print(pw.calc_forces(frame))  # eV/Å
print(pw.calc_stress(frame))  # eV/Å³, compression positive, xx yy zz xy xz yz
```

For closed-shell PBE, `rounded_pw92=True` also uses the local limit for
exchange and correlation wherever the squared total density gradient
$|\nabla\rho|^2 \le 10^{-10}\,\mathrm{bohr}^{-8}$. This choice can affect
the total energy when a cell contains many low-density regions. The default
keeps the gradient correction at those points.

The nuclear cusp slows plane-wave convergence, especially at larger $Z$.
For this pair increasing the cutoffs from 30/120 to 60/240 Ry lowers the
energy by about 0.0141 Ha. Check both cutoffs and the grid for each observable.

### Nonlinear core correction in Python

For a scalar norm-conserving XML UPF, `core_correction="T"` must accompany
one `PP_NLCC` density on the radial mesh. The provider reads it automatically.
Exchange and correlation see the combined core and valence density. The
Hartree term and the electron count still use only the valence density.

Run this displaced silicon example from the repository root with PW enabled.

```python
import molpy
import numpy as np
from atomiverse.pw import PW, UpfPseudopotential

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box(molpy.core.Cell.matrix([[5.7, 0.3, 0.2], [0, 5.5, 0.1], [0, 0, 5.3]]))
atoms = molpy.Block()
atoms.insert("atomic_number", np.full(2, 14, dtype=np.uint32))
atoms.insert("mass", np.full(2, 28.0855))
atoms.insert("x", np.array([1.4, 3.2]))
atoms.insert("y", np.array([1.25, 2.45]))
atoms.insert("z", np.array([1.1, 2.1]))
frame["atoms"] = atoms

si = UpfPseudopotential("tests/data/pw/Si_nlcc.upf")
pw = PW(potentials=[si], ecut_ry=12, xc="PBE", ecutrho_ry=72)
pw.set_grid([48] * 3)
pw.set_mixing(0.25)
pw.set_convergence(1e-9)
pw.set_max_iter(250)
pw.set_smearing("fermi_dirac", width_ry=0.02)
pw.set_extra_bands(3)
forces = pw.calc_forces(frame)
if not pw.last_result.converged:
    raise RuntimeError("Si SCF did not converge")
stress = pw.calc_stress(frame)
print(pw.last_result.energy_ha, pw.last_result.e_entropy / 2)
print(forces, stress)
```

Here the 12 Ry orbital basis stays fixed while the density cutoff rises
from the default 48 Ry to 72 Ry. To check density convergence, vary
`ecutrho_ry` and compare the forces and stress. An explicit `set_grid`
must fit the new density sphere on every axis. Omit that call
to let PW size the mesh and pad the XC quadrature automatically.

The first line gives the free energy and its −TS contribution in Hartree.
Keep the same method and geometry for both derivatives to reuse the SCF
state. Forces are in eV/Å. Compression-positive stress is in eV/Å³ in
`xx, yy, zz, xy, xz, yz` order. For fixed collinear occupations, replace
the smearing call with `pw.set_spin(True, multiplicity=3)`.
This gives five spin-up and three spin-down electrons.

## Basis cutoff

For lattice vectors $\mathbf{a}_i$ the reciprocal lattice is
$\mathbf{G} = \sum_i n_i \mathbf{b}_i$ with
$\mathbf{b}_i\cdot\mathbf{a}_j = 2\pi\delta_{ij}$. The basis is truncated by
keeping the $\mathbf{G}$ that satisfy

\[
\tfrac{1}{2}\,|\mathbf{k}+\mathbf{G}|^2 \le E_{\mathrm{cut}}.
\]

The number of plane waves scales as
$N_G \propto E_{\mathrm{cut}}^{3/2}\,\Omega$ ($\Omega$ = cell volume).
A typical cutoff for silicon is 30 Ry (~10³ plane waves for the 2-atom cell);
`examples/cpp/09_pw.cpp` uses a smaller 15 Ry so it finishes in seconds.

## k-point sampling

Physical quantities are integrals over the Brillouin zone, approximated by a
weighted sum over a discrete **Monkhorst-Pack mesh**:

\[
\frac{1}{\Omega_{\mathrm{BZ}}}\int_{\mathrm{BZ}} f(\mathbf{k})\,d\mathbf{k}
\approx \sum_i w_i\, f(\mathbf{k}_i).
\]

A converged silicon calculation uses a $4\times4\times4$ mesh or finer; the
example uses $2\times2\times2$ for speed. The default is Γ alone. `set_k_points` takes a `MonkhorstPack`,
whose `gamma_centered` keeps Γ on an even mesh. By default the mesh is folded by
time reversal: one point of each pair ±k carries the weight of both, with the
same energy, forces and stress.

For independent origins, use three half-step flags $s_d$ with positive
mesh dimensions $N_d$. The fractional coordinate on each reciprocal axis is

\[
\kappa_d = (i_d + s_d/2)/N_d, \qquad i_d=0,\ldots,N_d-1.
\]

A zero flag includes the origin. A one shifts by half a mesh step, even
on an odd axis. A shifted singleton samples the zone boundary. Leave
`gamma_centered` false when setting flags. Omitting them preserves the
usual Monkhorst–Pack order.

```python
import atomiverse as atv

mesh = atv.pw.MonkhorstPack((2, 2, 3), offsets=(1, 0, 1))
points, weights = mesh.sample()
assert len(points) == 6 and abs(sum(weights) - 1) < 1e-12
```

The third index varies fastest. Inversion pairs each index with
$(-i_d-s_d)\bmod N_d$ on all axes, so a single pass over the grid
suffices. A self-paired point keeps its original weight. Under strain
the fractional points and weights stay fixed while the Cartesian
vectors become $2\pi H^{-T}\boldsymbol{\kappa}$ for the new cell $H$.

## The plane-wave SCF cycle

The self-consistent loop has the same *shape* as every other SCF in Atomiverse —
build an effective Hamiltonian, diagonalize, rebuild the density, check
convergence — but the ingredients are different. The method `cpu::pw::PW` is a
`cpu::Driver<pw::Phase>` and owns the loop. Its stages run in the order `veff`
(items 1–3 below), `diagonalize`, `density`, `mix`, `check`.

**1. Hartree potential (Poisson, reciprocal space).** Solve
$V_{\mathrm{H}}(\mathbf{G}) = 4\pi\,\rho(\mathbf{G})/G^2$ for
$\mathbf{G}\neq 0$. The $\mathbf{G}=0$ term needs a consistent potential
reference and neutrality convention. Ionic and electronic contributions
must be combined consistently; a charged cell requires an explicitly
defined background and finite-size treatment, not just deletion of a coefficient.

**2. Exchange-correlation (real space, via FFT).**
$\rho(\mathbf{r}) = \mathrm{FFT}^{-1}[\rho(\mathbf{G})]$, evaluate
$V_{\mathrm{xc}}(\mathbf{r}) = \delta E_{\mathrm{xc}}/\delta\rho$
pointwise (the same LDA functional family as [Density Functional Theory](ch05-kohn-sham-dft.md)), then FFT back to
$V_{\mathrm{xc}}(\mathbf{G})$.

**3. Effective potential.**
$V_{\mathrm{eff}}(\mathbf{G}) = V_{\mathrm{loc}}(\mathbf{G}) +
V_{\mathrm{H}}(\mathbf{G}) + V_{\mathrm{xc}}(\mathbf{G})$. The kinetic term
$T(\mathbf{G}) = \tfrac{1}{2}|\mathbf{k}+\mathbf{G}|^2$ is diagonal and
constant across the SCF.

**4. Diagonalize (Davidson).** The Hamiltonian is $N_G \times N_G$ with
$N_G\sim 10^3$, and we only need the lowest few bands. The **Davidson
method** is a matrix-free iterative diagonalizer: it never forms the full
matrix, applying $H\psi = (T + V_{\mathrm{eff}})\psi$ with FFTs to switch
between the diagonal-kinetic (reciprocal) and local-potential (real) spaces.

**5. Density + mixing.** Build $\rho_{\mathrm{out}}$ from the occupied
states. Feeding it straight back diverges, so **Pulay mixing** (DIIS in density
space) extrapolates from the history of input/output densities; `PW`
takes the mixed fraction and the length of the history in `set_mixing`.

For spin-restricted smearing with norm-conserving potentials, the CPU
solver damps long-wavelength charge oscillations before Pulay mixing.
It multiplies each nonzero Fourier component of the density difference
by the Kerker factor $G^2/(G^2+q^2)$ with $q=0.5$ Bohr$^{-1}$. The
mean charge passes through unchanged. The convergence test still uses
the full density difference before screening.

**6. Convergence.** Measured by the L2 norm of the change in density before
mixing, $\lVert\rho_{\mathrm{out}}-\rho_{\mathrm{in}}\rVert_2$. A sweep counts only
when its bands were solved to their final tolerance.

For spin-restricted smearing with norm-conserving potentials, the solver
can reuse orbitals and their Hamiltonian images at each k point. Before
using a partially refined block to predict the next density, it reduces
the sum of squared band residuals by at least half. This includes empty
bands because their occupations can change at the next iteration.

### Forces with an initially empty spin channel

A multiplicity of two starts one H atom with an empty minority channel.
With first-order Methfessel–Paxton (MP1) smearing, both spin spectra share
a chemical potential and the final moment can change. MP1 permits negative
occupations. Request three extra bands to solve four per spin, including
the nominally empty states.

```python
import molpy
import numpy as np
from atomiverse.pw import GthPseudopotential, PW

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box(molpy.core.Cell.matrix([[4.21, 0.3, 0.2], [0.0, 4.0, 0.1], [0.0, 0.0, 3.8]]))
atoms = molpy.Block()
for key, value in zip("xyz", (1.2, 1.1, 1.0)):
    atoms.insert(key, np.array([value]))
atoms.insert("mass", np.array([1.008]))
atoms.insert("atomic_number", np.array([1], dtype=np.uint32))
frame["atoms"] = atoms

pw = PW(potentials=[GthPseudopotential(1, "GTH-PBE-q1")], ecut_ry=6.0, xc="PBE")
pw.set_spin(True, multiplicity=2)
pw.set_smearing("methfessel_paxton", width_ry=0.04)  # Ry
pw.set_extra_bands(3)
pw.set_grid([72, 72, 72])
pw.set_mixing(0.35)
pw.set_max_iter(250)
pw.set_convergence(1e-9)
forces = pw.calc_forces(frame)  # eV/Å
result = pw.last_result
print(result.converged, result.energy_ha, result.magnetization, forces)
```

The force calculation starts each spin and k point from its own SCF
orbitals and independent trial vectors. It checks every requested orbital
against the final Hamiltonian. Check `result.converged` separately.

For collinear MP1 the far tails follow Quantum ESPRESSO 7.6. Even a
minority population too small to change the printed magnetization can
contain negative weights. A fully polarized starting guess does not fix
the final spin. See the [periodic DFT roadmap](../roadmap/dft.md) for the
validated cases and stress limits.

## Ewald summation and the total energy

The ion-ion Coulomb sum is only conditionally convergent. The **3D Ewald
method** splits it into absolutely convergent real-space, reciprocal-space, and
self-energy pieces. The total energy per cell is

\[
E_{\mathrm{total}} =
\sum_n^{\mathrm{occ}} f_n\varepsilon_n
- E_{\mathrm{H}}[\rho]
- \int V_{\mathrm{xc}}\rho\,d\mathbf{r}
+ E_{\mathrm{xc}}[\rho]
+ E_{\mathrm{ewald}},
\]

i.e. the band-structure energy (sum of occupied eigenvalues), the
double-counting corrections to the effective potential, and the Ewald ion-ion
energy.

## Build and run the example

The plane-wave path needs FFTW3 at build time. Configure with
`-DATV_BUILD_PW=ON -DATV_BUILD_EXAMPLES=ON` and build the target `09_pw`.

The example builds the 2-atom silicon diamond cell, configures `PW`
(15 Ry, $2\times2\times2$ mesh), runs it through `cpu::single_point`, and prints the
total energy in Ry, Hartree, and eV.

## Practice plan

Use diamond silicon with explicit lattice vectors and fractional or Cartesian
coordinates. Record the pseudopotential file and checksum, valence electrons,
functional, cutoff units, mesh, and occupation convention.

Converge the cutoff at fixed mesh, then the mesh at fixed cutoff. Inspect
energy per atom and stress before constructing a volume–energy curve. Cell
changes alter the finite plane-wave space, so stress may need tighter
convergence than energy. A cutoff suggested for another system is
not a substitute for this study.

## Selecting Perdew–Zunger correlation

Choose `xc="PZ81"` in Python or `cpu::xc::XCType::PZ81` in C++ for Slater
exchange with the original Perdew–Zunger fit. The `LSDA` name selects VWN5.
The potential filename does not select the functional.

`xc="PW92"` in Python, or `cpu::xc::XCType::SlaterPW92` in C++, combines
Slater exchange with the original Perdew–Wang correlation on the CPU.
The molecular name `PW92` is the correlation alone. Analytic stress needs
fixed or Fermi–Dirac occupations.

This isolated hydrogen example uses fixed occupations. A doublet has one
alpha electron, an empty beta channel and zero smearing entropy.

```python
import molpy
import numpy as np
from atomiverse.pw import GthPseudopotential, PW

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
for axis in ("x", "y", "z"):
    atoms.insert(axis, np.zeros(1))
atoms.insert("mass", np.array([1.008]))
atoms.insert("atomic_number", np.array([1], dtype=np.uint32))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(6.0)

pw = PW(potentials=[GthPseudopotential(1, "GTH-PBE-q1")], ecut_ry=5.0, xc="PZ81")
pw.set_spin(True, multiplicity=2)
pw.set_mixing(0.5)
pw.set_max_iter(60)
pw.build(frame)
result = pw.calc_energy(frame)
assert result.converged
print(result.energy_ha, result.magnetization)
```

For a metal, call `pw.set_smearing("fermi_dirac", width_ry=0.02)`
and add empty bands with `pw.set_extra_bands`. Both spin channels
share a chemical potential. The reported energy includes the entropy term.
On CUDA the whole SCF runs on the device for fixed and Fermi–Dirac filling.
See the [DFT roadmap](../roadmap/dft.md) for backend coverage.

### Adding periodic dispersion

To include Grimme D2, pass the model when constructing the method.
For example, reuse the hydrogen frame above with PBE. There is just one
atom, so its periodic images contribute energy and stress without a net
D2 force on the atom.

```python
from atomiverse.pw import D2, GthPseudopotential, PW

pw = PW(potentials=[GthPseudopotential(1, "GTH-PBE-q1")], ecut_ry=5.0, xc="PBE", dispersion=D2())
pw.set_spin(True, multiplicity=2)
pw.set_mixing(0.5)
pw.set_max_iter(60)
forces = pw.calc_forces(frame)
assert pw.last_result.converged
print(pw.last_result.energy_ha, forces, pw.calc_stress(frame))
```

`D2()` uses the PBE scale of 0.75 and a 200 Bohr image cutoff.
For a shorter cutoff and custom C6 (Ry Bohr⁶) and radius (Bohr), see the
[SiC example](../user-guide/python.md#periodic-grimme-d2).

## Silicon example

The user-facing entry point is the concrete method `cpu::pw::PW` itself — a
`Driver<pw::Phase>` node that a hosting driver mounts directly. It writes the
total energy to `frame.meta.get(kEnergy)` in eV (the Rydberg / Hartree
breakdown stays on `last_result()`). Run it through the one-pass
`cpu::Evaluate` driver, most concisely via the `cpu::single_point` helper:

```cpp
#include "atomiverse/cpu/evaluate/single_point.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/planewave/pw.h"

cpu::pw::PW pw{{std::make_shared<cpu::pw::UpfPseudopotential>("tests/data/pw/Si_lda_nc.upf")},
               30.0,       // wavefunction cutoff [Ry]
               cpu::xc::XCType::LSDA}; // match the LDA potential; the default is PBE
pw.set_k_points({{4, 4, 4}, /*gamma_centered=*/true});
pw.set_convergence(1e-6);  // SCF tolerance on the density change

cpu::single_point(frame, pw);           // frame.meta.get(kEnergy) (eV)

const auto& r = pw.last_result();
// r.energy [Ry], r.energy_ha (Hartree), r.converged, r.iterations
```

By default PW selects a unique NC provider for each atomic number.
For a file-free silicon calculation, put
`std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::Si, "GTH-PBE-q4")`
in that list and keep the PBE default.
For different scalar NC physics, derive `NormConservingPotential` and supply
immutable radial tables plus the batched local value/derivative operation.
PW owns all transforms, force contractions and electronic iteration. The
[independent installed project](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/extensions/nc/README.md)
demonstrates that extension without a new Driver or a copied solver.

### Two providers for the same element

Set `atoms.pw_species` to a `uint64` column of zero-based indices into
`potentials`. Each selected provider must match the row's `atomic_number`.
Its valence determines the ionic charge and contribution to the electron
count. Keep the slots with their rows when sorting atoms. If you reorder
providers, remap the slots too. The force-field `type_id` has no effect.

Run this example from the repository root. It uses two silicon UPFs, with
and without f projectors:

```python
from pathlib import Path
import molpy
import numpy as np
from atomiverse.pw import PW, UpfPseudopotential

root = Path("tests/data/pw")
providers = [UpfPseudopotential(str(root / name)) for name in ("Si_f.upf", "Si_no_f.upf")]
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
a = 5.43
frame.box = molpy.Box(molpy.core.Cell.matrix(((np.ones((3, 3)) - np.eye(3)) * a / 2).tolist()))
atoms = molpy.Block()
for axis in "xyz":
    atoms.insert(axis, np.array([0.0, a / 4 + (0.08 if axis == "x" else 0.0)]))
atoms.insert("atomic_number", np.array([14, 14], dtype=np.uint32))
atoms.insert("pw_species", np.array([0, 1], dtype=np.uint64))
frame["atoms"] = atoms
pw = PW(potentials=providers, ecut_ry=26, xc="PBE")
print(pw.calc_energy(frame).energy_ha)
```

In C++, include `atomiverse/core/pw_species.h` and insert the dynamic
integer field `ATV::kAtomPwSpecies` before filling its span. An absent
column requests lookup by atomic number. An all-zero column selects the
first provider for every atom.

## Self-consistent TS dispersion

Use `ATV::pw::TS{1e-8}` as the fourth PW constructor argument. The number
is the absolute image-shell energy threshold in Hartree. Use PBE and a
norm-conserving UPF with an atomic density for each element (H through Ar).
For `PW`, choose fixed or Fermi–Dirac occupations on any supported k mesh,
with restricted or collinear spin. Gaussian and Methfessel–Paxton
smearing are unavailable with TS.

TS supports only ground-state PW solves. `Bands`, `Dos` and `DfptPhonon`
reject a PW method configured with TS. On CUDA, use CUDA 12.4 or later
and keep the built-in resident plan with a positive iteration budget.
Adding components or supplying a custom convergence criterion disables
that plan and causes the TS solve to fail. CUDA TS runs only as a
standalone method. A parent driver rejects it during setup because
rebuilding the periodic grid for moving ions requires a host wait.

Each sweep sums the occupied densities with their k-point weights.
TS uses the total valence density, excluding the nonlinear core correction.
Its local potential $U$ enters both spin Hamiltonians equally. To avoid
counting the potential twice, the energy replaces the band contribution
$\int n U\,d^3r$ with the explicit TS energy. For Fermi–Dirac occupations,
the entropy contribution remains separate in `e_entropy` (Ry).

The Hirshfeld weights include all periodic images within the free-atom
cutoff, including multiple images of a site in a small cell. The stress
includes the strain response of pairs of a site with its own images.
A minimum-image reference can therefore give different volumes and stress.
The [silicon comparison](../roadmap/dft.md#3-dispersion-and-nonlocal-correlation)
uses a compact free-atom density so the image conventions agree.

The explicit correction in `last_result().ts_energy_ha` is already included in the total energy.
`ts_volumes` gives effective volumes in Bohr³ in atom order and
`ts_ratios` divides them by the corresponding free-atom volumes.

In Python, pass `dispersion=TS(shell_tolerance_ha=1e-8)` to
`atomiverse.pw.PW` or `atomiverse.pw.CudaPW`. The same three fields are
read-only on the result of `calc_energy(frame)` and on `solver.last_result`.
Without TS the correction is zero and both site lists are empty.
From the source root, run a collinear calculation with two k points and a
common chemical potential. The triplet multiplicity seeds the initial spin
density. The final magnetization can change during SCF.

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box(molpy.core.Cell.matrix([[5.7, 0.3, 0.2], [0, 5.5, 0.1], [0, 0, 5.3]]))
xyz = np.array([[1.4, 1.25, 1.1], [3.2, 2.45, 2.1], [2.19, 3.93, 3.72]])
atoms = molpy.Block()
atoms.insert("atomic_number", np.full(3, 14, dtype=np.uint32))
atoms.insert("mass", np.full(3, 28.0855))
for axis, column in zip("xyz", xyz.T):
    atoms.insert(axis, column.copy())
frame["atoms"] = atoms

pw = atv.pw.PW(
    potentials=[atv.pw.UpfPseudopotential("tests/data/pw/Si_nlcc.upf")],
    ecut_ry=12,
    xc="PBE",
    dispersion=atv.pw.TS(shell_tolerance_ha=1e-8),
)
pw.set_grid([48] * 3)
pw.set_k_points(atv.pw.MonkhorstPack((2, 1, 1), gamma_centered=True, time_reversal=False))
pw.set_spin(True, multiplicity=3)
pw.set_smearing("fermi_dirac", width_ry=0.02)
pw.set_extra_bands(4)
pw.set_mixing(0.25)
pw.set_convergence(1e-10)
pw.set_max_iter(250)
forces = pw.calc_forces(frame)
print(pw.last_result.energy_ha, pw.last_result.ts_energy_ha, forces)
```

For fixed occupations, omit `set_smearing` and `set_extra_bands`. The
multiplicity then fixes the spin populations. With fixed spin occupations
and `rounded_pw92=True`, PBE retains signed samples and clips the local
polarization. An empty minority channel can still contain signed samples
of the Fourier-truncated nonlinear core density.
For `atv.pw.CudaPW` with TS,
omit `set_k_points` and `set_spin` and keep Fermi–Dirac occupations.

## Implementation outline

```
immutable NC provider + cpu::Frame (Si diamond, 2 atoms) + PW
  → PW::build(frame)         // validate identity and snapshot physical data
  → PW::calc_energy(frame):          // geometry-dependent setup rebuilt each run:
      Ewald sum, G-vectors, FFT plans, V_loc, KB projectors
      SCF loop (stages of pw::Phase):
        veff        → V_H(G), V_xc(G) via FFT, V_eff = V_loc + V_H + V_xc
        diagonalize → Davidson: lowest bands per k-point
        density     → ρ_out(G) and the residual ||ρ_out − ρ_in||
        mix         → Pulay mixing
        check       → residual < tol
  → PWResult{energy [Ry], energy_ha, converged, iterations}
```

The provider parses or constructs its data once. The geometry-dependent structures are
rebuilt inside each `calc_energy()`, so the same solver handles a moving geometry (AIMD,
optimization). Under MPI the solver distributes k-points round-robin across
`MPI_COMM_WORLD` and Allreduces the density and band-energy accumulations.

A GPU path exists as the same method shape: `cuda::pw::PW` has the same constructor and `set_*` functions as `cpu::pw::PW` plus `build(reference)` / `calc_energy(frame)` /
`last_result()`, and returns the same `PWResult`. Both halves of the SCF
iteration are device-resident: the Davidson hot path (cuFFT for $H\psi$,
cuBLAS for the subspace algebra) and the whole density side — $\rho(G) \to
V_H \to V_{xc} \to V_\mathrm{eff}(r)$, Pulay mixing and the energy/residual
reductions. With fixed or Fermi–Dirac occupations the loop is one conditional
device graph: nothing crosses PCIe until the host reads the converged result.
Gaussian and Methfessel–Paxton smearing, and runs with an added component or
criterion, are stepped by the host, which then reads the eigenvalues and a few
scalars each iteration. The host keeps the geometry work: problem assembly and
the per-k tables.

```cpp
ATV::cuda::pw::PW pw{{std::make_shared<cpu::pw::UpfPseudopotential>("Si_lda_nc.upf")}, 15.0, cpu::xc::XCType::LSDA};
pw.set_k_points({{2, 2, 2}, /*gamma_centered=*/true});
pw.build(frame);
const auto& r = pw.calc_energy(frame);    // r.energy [Ry], r.energy_ha [Ha]
```

CUDA accepts builtin GTH and scalar NC-UPF providers in the same list. The
SCF supports LSDA and the semilocal PBE family, with restricted or collinear
spin and fixed or smeared occupations. Each CUDA rank computes the full k mesh
and reports `n_kpts_local == n_kpts`. CPU PW distributes k-points across MPI
ranks.

CPU and CUDA silicon energies at identical settings are compared in this
[record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/rks).

## Fixed triplet hydrogen on a k mesh

For two electrons, multiplicity three puts both electrons in the alpha
channel. The two occupied bands at each of eight equally weighted k points
give a magnetization of two. Supply the cell vectors as **columns**.
The following example uses a 6 Ry wavefunction cutoff and a 72³ density
and XC grid. These small cutoffs are for reproducing the example.

```python
import molpy
import numpy as np
from atomiverse.pw import GthPseudopotential, MonkhorstPack, PW

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("x", np.array([1.2, 2.8]))
atoms.insert("y", np.array([1.1, 1.9]))
atoms.insert("z", np.array([1.0, 1.6]))
atoms.insert("mass", np.full(2, 1.008))
atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
frame["atoms"] = atoms
frame.box = molpy.Box(molpy.core.Cell.matrix([[4.2, 0.3, 0.2], [0.0, 4.0, 0.1], [0.0, 0.0, 3.8]]))
pw = PW(potentials=[GthPseudopotential(1, "GTH-PBE-q1")], ecut_ry=6, xc="PBE")
pw.set_k_points(MonkhorstPack((2, 2, 2), gamma_centered=True))
pw.set_spin(True, multiplicity=3)
pw.set_grid((72, 72, 72))
pw.set_convergence(1e-9)
pw.set_mixing(0.35)
pw.set_max_iter(250)
forces = np.asarray(pw.calc_forces(frame)) * 0.529177210903 / 27.211386245988
result = pw.last_result
assert result.converged and result.magnetization == 2
print(result.energy_ha, forces)  # Ha and Ha/Bohr
```

When comparing to Quantum ESPRESSO, record the initial spin density as
well as the fixed magnetization. PW starts with zero beta density for
this triplet. Use `starting_magnetization(1)=1.0` in QE 7.6 to match
that initial polarization. The result agrees within 1e-5 Ha and 1e-4 Ha/Bohr.
With that input omitted, QE reports convergence but prints a large SCF
force correction and misses both limits. The two inputs in
[`pw/empty-spin/pins`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/empty-spin/pins) are `pbe-mesh-polarized` and `pbe-mesh`.
The comparison covers unstrained energy and forces only.

## Reference results: Silicon Diamond

Settings: \(a = 5.43\) Å, `Si_lda_nc.upf`, LSDA, **ecut = 15 Ry**, Γ-centred
**2×2×2 k points** (seconds, not production):

| | Atomiverse |
|---|---:|
| Converged | yes (5 iters) |
| \(E_\mathrm{total}\) | **−15.671384 Ry** |
| | **−7.835692 Ha** |
| | **−213.220040 eV** |

For reference, the PseudoDojo deltafactor **converged** \(E_\mathrm{min}\) for
this exact UPF is −16.916 Ry (−230.158 eV per cell at \(a_0\approx 5.47\) Å) —
not the same ecut/k-mesh as the tutorial. Absolute PW energies shift with basis
completeness, so compare an **equation of state**
(\(a_0\), \(B_0\)) between programs rather than the raw total energy.

```cpp
cpu::pw::PW pw{{std::make_shared<cpu::pw::UpfPseudopotential>("tests/data/pw/Si_lda_nc.upf")}, 15.0, cpu::xc::XCType::LSDA};
pw.set_k_points({{2, 2, 2}, /*gamma_centered=*/true});
cpu::single_point(frame, pw);           // frame.meta.get(kEnergy) (eV)
auto res = pw.last_result();            // Ry / Ha on the result object
```

## Source references

1. `include/atomiverse/cpu/planewave/pw.h` — `PW` (the user-facing method), `PWResult`
2. `include/atomiverse/cpu/planewave/stages/` and `internal/` — the stages and numerics

## References

1. M. C. Payne *et al.*, *Rev. Mod. Phys.* **64**, 1045 (1992).
2. D. R. Hamann, *Phys. Rev. B* **88**, 085117 (2013).
3. M. Schlipf and F. Gygi, *Comput. Phys. Commun.* **196**, 36 (2015).
4. E. R. Davidson, *J. Comput. Phys.* **17**, 87 (1975).
5. P. Pulay, *Chem. Phys. Lett.* **73**, 393 (1980).

## Questions for reflection

Which approximation changes when only the k mesh is refined? Why can a large periodic box still differ from a genuinely isolated electrostatic calculation?

## Projector augmented waves

Use `PawPseudopotential` for a scalar PBE UPF version 2 file with a logarithmic
radial mesh, full all-electron (AE) and pseudo (PS) partial waves, and
angular-momentum-resolved augmentation functions. Supply a PAW dataset for
each species. The following example runs from the repository root with the
helium dataset generated from the atomic input embedded in its header.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box(molpy.core.Cell.matrix((np.eye(3) * (4.5 / 1.8897261245650618)).tolist()))
atoms = molpy.Block()
for axis in "xyz":
    atoms.insert(axis, np.zeros(1))
atoms.insert("atomic_number", np.array([2], dtype=np.uint32))
frame["atoms"] = atoms
he = atv.pw.PawPseudopotential("tests/data/pw/He.paw.UPF")
pw = atv.pw.PW(potentials=[he], ecut_ry=64, ecutrho_ry=600, xc="PBE", rounded_pw92=True)
pw.set_grid([40] * 3)
pw.set_mixing(0.25, 8)
pw.set_convergence(1e-8)
pw.set_max_iter(250)
result = pw.calc_energy(frame)
assert result.converged
print(result.energy_ha, result.paw_terms_ha, result.paw_residual)
```

The default fills each occupied band with two electrons. For a metal use
`pw.set_smearing("fermi_dirac", width_ry=0.02)` and converge the number of
empty bands with `pw.set_extra_bands(12)`. The reported energy then includes
the entropy term. It excludes the frozen-core constant. The Frame receives
the same energy in its run units. Check convergence with respect to both
cutoffs and the FFT grid. The density cutoff must be at least four times
the orbital cutoff and often needs to be much larger. For an explicit PAW
grid each dimension must be even and at least `2(1 + max |h|)`, where
`h` runs over the retained density Fourier indices along that axis. In the
example above the largest absolute index is 17. The minimum is 36 points,
while the automatic grid includes a guard cell on each side and uses 38.

Following Blöchl (Phys. Rev. B **50**, 17953, 1994) and Kresse and Joubert
(Phys. Rev. B **59**, 1758, 1999), the orbitals are orthonormal in the
overlap metric `I + B q B†`. The augmentation density and its potential
projection use the same pair functions. The one-centre correction to the
band expression subtracts the contraction of the on-site density with
its potential to avoid double counting.

`paw_terms_ha` lists the AE Hartree, negative PS Hartree, AE XC and negative
PS XC energies in Hartree. Their sum is `paw_energy_ha`. Each entry of
`paw_density` corresponds to one atom in Frame order. For a dataset with
N projector components it holds N(N+1)/2 entries of the upper triangle
in row order, with doubled off-diagonal entries. Shells follow file order
and components follow m = 0, +1, −1, +2, −2, … (cosine then sine with the
Condon–Shortley phase). `paw_residual` is the Euclidean norm of the unmixed
change in these entries. The SCF density check uses the larger of this norm
and the unmixed Fourier density residual norm. Both must fall below the
working threshold. With fixed occupations and an explicit grid this is
`min(tol, max(2e-14, 1e-4 * tol))`.

Use restricted PBE without dispersion. The spin and smearing setters reject
incompatible choices immediately and preserve the previous settings. Spin polarization, spin–orbit data,
other occupations, mixed NC and PAW providers, forces, stress, phonons and
frozen-Hamiltonian analyses are unsupported. MD requires a force source,
so it rejects a PAW-only evaluator at build time, before the first SCF.
