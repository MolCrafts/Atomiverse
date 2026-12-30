# Finite-displacement crystal phonons

Finite-displacement (FD) crystal phonons assemble Cartesian interatomic force
constants (IFCs) \(\Phi\) on a periodic supercell by central differences of
forces, mass-weight them into a dynamical matrix, and diagonalize it to
phonon wavenumbers in cm⁻¹. Two public products share the FD loop:
`cpu::vib::Phonon` (a preset over `Driver<vib::Phase>`, ctor `Phonon(na, nb, nc, acoustic_sum_rule=false)`)
returns the full \(3N\) spectrum at the
**supercell Γ point** on a `cpu::vib::PhononResult`; `cpu::vib::PhononDispersion`
(`set_qfrac(points)`, `compute(hessian, unit, na, nb, nc)`) Fourier-transforms
those supercell IFCs onto the **unit-cell** dynamical matrix at arbitrary
fractional \(\mathbf{q}\) and returns a `cpu::vib::PhononDispersionResult`
(phonopy-style IFC Fourier, not a second force loop and not finite-\(q\) DFPT).
`cpu::vib::expand_supercell` builds the supercell Frame.

Force engines are **user-bound** on `vib::Phase::force` (classical
`Potential`, PW, GPW, …) — the same composition rule as AIMD and molecular
vibrations. The sections below pin the classical Stillinger–Weber (SW) force
engine on diamond Si on the CPU backend: the Γ spectrum of a 64-atom supercell
(`fd-phonon-supercell`) and the Γ → X → L dispersion from the same IFCs
(`phonon-dispersion-si`). The archived case also has a `gpw-fd-phonon-si` section
(Si₂ FD spectrum with GPW analytic forces). Analytic Γ and finite-\(q\) DFPT live on
[response-dfpt.md](response-dfpt.md#dfpt-phonon-si).

## Crystal phonons in Python

Build with VIB, POTENTIALS and NEIGHBOR enabled. This example uses one
Lennard-Jones interaction for carbon and silicon in an alternating chain.
The large spacing keeps the finite displacement small compared with the bond.
The transverse box edges and four repeats along x keep the interaction
range below half the shortest supercell edge.

```python
import atomiverse as atv
import molpy
import numpy as np
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import LJCut

unit = molpy.Frame()
unit.meta["units_style"] = "metal"
unit.box = molpy.Box.ortho([128.0, 256.0, 256.0])
atoms = molpy.Block()
atoms.insert("x", np.array([0.0, 64.0]))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.zeros(2))
atoms.insert("atomic_number", np.array([6, 14], dtype=np.uint32))
atoms.insert("mass", np.array([12.011, 28.085]))
unit["atoms"] = atoms

driver = atv.vibration.Phonon(na=4, acoustic_sum_rule=True)
driver.set_evaluator(LJCut(1.0, 64.0 / 1.2, 96.0))
driver.set_neighbor(NeighborList(96.0, 0.3))
result = driver.run(unit)

path = atv.vibration.PhononDispersion()
path.set_qfrac([[q, 0, 0] for q in (0, 1 / 8, 1 / 4, 1 / 2)])
bands = path.compute(result, unit, with_modes=True)
print(bands.frequencies_cm)
D, V = bands.dynamical_matrices, bands.polarizations
print(D.shape, V.shape)  # both (4, 6, 6)
# At q = (1/4, 0, 0), check that the mode columns diagonalize D.
diagonal = V[2].conj().T @ D[2] @ V[2]
np.testing.assert_allclose(diagonal, np.diag(diagonal.diagonal()), atol=1e-14)

# Supplied IFCs for the same basis in a two-cell periodic spring ring.
row = [4.5, -2.0, 0.0, -2.0]
ifcs = np.kron([np.roll(row, i) for i in range(4)], np.eye(3))
ring = atv.vibration.Phonon(na=2, acoustic_sum_rule=True)
modes = ring.run_from_cartesian(unit, ifcs)
print(modes.hessian[0, ::3])  # [4.375, -2.125, -0.125, -2.125]
print(path.compute(modes, unit).frequencies_cm)
```

Configure the driver before the first run. Repeats default to one on each
axis. The chain uses `LJCut` (ε in eV, σ and cutoff in Å).
Both the supercell and the dispersion use isotope-averaged IUPAC 2013
weights from `atomic_number` (Z = 1–42, 44–60, 62–83 or 90–92).
They ignore `mass`. An unsupported number raises `ValueError`. Check that
the evaluator also has parameters for the elements in the unit cell.
The input frame stays unchanged. Pass the same unit cell and atom order to
`compute` each time you reuse the force constants.

To use existing Cartesian force constants, call
`run_from_cartesian(frame, hessian_ev_ang2)` with the **unit cell** and a finite,
exactly symmetric float64 matrix in eV/Å². The supplied path needs only VIB
and leaves the force plan unbuilt. The matrix must have shape `(3*N, 3*N)`.
Both axes run over cell indices `ia, ib, ic`, then unit atoms in frame order,
then x, y, z. The last index varies fastest. A matrix carries no atom
labels, so the caller must match that order. The input matrix stays unchanged.

For n atoms per unit cell and N atoms after replication, `PhononResult`
holds `frequencies` of shape `(3*N,)` in cm⁻¹, `hessian` in eV/Å² and
`normal_modes` as columns, both of shape `(3*N, 3*N)`. Translations remain
in the spectrum. `PhononDispersionResult` holds `qfrac` of shape `(Q, 3)`
and `frequencies_cm` of shape `(Q, 3*n)`. Arrays are independent copies.
The example prints six branches per point, including three near-zero
translations at Γ. Call `set_qfrac` to change the path, or use
`path.set_diamond_path(4)` for Γ–X–W–L–Γ–K, the default for an empty path.

Each q is fractional in the unit reciprocal lattice. Between supercell grid
points, the Fourier phase uses the signed lattice translation giving the
shortest separation between the two basis sites. Equally short images
share the force constant equally. A finite supercell cannot distinguish
more distant copies, so check convergence by increasing the repeats.

### Complex polarizations along a path

By default, `path.compute(result, unit)` returns frequencies and leaves
`dynamical_matrices` and `polarizations` as `None`. With `with_modes=True`,
both are independent `complex128` arrays of shape `(Q, 3*n, 3*n)`.
At each point `i`, `D[i]` is the Hermitian mass-weighted dynamical matrix
in Hartree/Bohr²/amu. Rows follow unit atoms in frame order, then x, y, z.
The dimensionless columns `V[i, :, j]` are orthonormal and correspond to
`frequencies_cm[i, j]` in ascending order. Negative wavenumbers indicate
negative eigenvalues. This ordering can change the character of branch
`j` at a crossing.

The phase is \(\exp(+2\pi i\,\mathbf q\cdot\mathbf R)\) for integer
cell translation \(\mathbf R\), with no basis offset in the exponent.
For a Cartesian displacement pattern, divide each atom's three components
by the square root of its mass in amu, multiply by the cell phase and take
the real part. An overall phase is arbitrary. Within a degenerate group,
compare the projector \(V_g V_g^\dagger\) formed from all its columns,
since any unitary rotation of them describes the same modes.

The solver diagonalizes the Hermitian part of the Fourier sum once for
each distinct pair \(\{\mathbf q,-\mathbf q\}\). Real force constants
give \(D(-\mathbf q)=D(\mathbf q)^*\), where the star denotes elementwise
complex conjugation. The opposite point therefore has the same frequencies
and conjugate polarizations. Only exact matches share a solve, and the
results follow the input order, including repeated points.
Requesting both arrays adds \(2Q(3n)^2\) complex numbers to the result.
The ordinary path omits the nonanalytic LO–TO term. For polar insulators
see [Directional limits at Gamma](#directional-limits-at-gamma).

### Harmonic crystal thermodynamics

Use a Brillouin-zone integration mesh with weights for the full zone.
The default diamond path samples symmetry lines for plotting and has no
integration weights. For the spring ring above, the four equally spaced
points along the chain reduce to three because \(q_x=\pm1/4\) have the
same frequencies. Reuse `modes` and `unit` from the example.

```python
mesh = atv.vibration.PhononDispersion()
mesh.set_qfrac([[0, 0, 0], [0.25, 0, 0], [0.5, 0, 0]])
bands = mesh.compute(modes, unit)
free_energy_ev, cv_ev_per_k = atv.vibration.phonon_thermodynamics(
    bands.frequencies_cm,
    bands.qfrac,
    [1, 2, 1],
    [0, 10, 300, 1200],
    gamma_tolerance_cm=1e-3,
)
print(free_energy_ev, cv_ev_per_k)
```

For each wavenumber \(s\) in cm⁻¹, let \(E=100hcs\) in joules and
\(x=E/(k_BT)\). The partition function \(Z=1/[2\sinh(x/2)]\) gives

\[
F_s = E/2 + k_BT\ln(1-e^{-x}), \qquad
C_{V,s}=k_B\left[\frac{x e^{-x/2}}{1-e^{-x}}\right]^2 .
\]

At 0 K use \(F_s=E/2\) and \(C_{V,s}=0\). Sum the branches at each
point, then average those sums with \(w_q/\sum_q w_q\). Dividing by
the elementary charge gives eV/cell and eV/(cell K) for the input
basis, in temperature order. These are purely vibrational contributions
at fixed volume. They exclude the static lattice energy, gas translation
and rotation, and pressure corrections.

Pass finite real arrays of shapes `(Q, 3N)`, `(Q, 3)`, `(Q,)` and `(P,)`
for N basis atoms, Q points and P temperatures in kelvin. Temperatures
and weights must be nonnegative with at least one positive weight.
By default every mode must be positive, including at Γ and at points
of zero weight. This keeps the modes of a pinned crystal.

Set `gamma_tolerance_cm` only when three modes at each Γ represent
free translations. Frequencies alone cannot establish that assignment.
At each point within 1e−12 of integers in all fractional coordinates,
exactly three absolute wavenumbers must be at or below this finite
nonnegative tolerance. Only these three are omitted, without changing
the weights. All other modes must be positive, including soft modes
away from Γ. A monatomic Γ-only mesh with translations removed gives
zero for both quantities. Check mesh convergence before interpreting
a finite-grid result.

### Enforcing translational invariance

`Phonon(na=1, nb=1, nc=1, *, acoustic_sum_rule=False)` keeps the raw
symmetric matrix by default. Use this default to measure the residual
force from a rigid displacement, or when external pinning is physical.
Set the read-only option at construction to enforce zero restoring force
for translations along x, y and z. This preserves all \(3N\) modes and
does not impose rotational invariance or change DFPT.

For \(T_{i\alpha,\beta}=\delta_{\alpha\beta}/\sqrt N\), the columns of
\(T\) are orthonormal. With \(P=I-TT^\top\), the corrected matrix is
\(\Phi'=P\Phi P\). In a basis starting with those three columns, the
projection zeros just the corresponding rows and columns. This gives the
smallest Frobenius change to the symmetric input. The implementation uses
block means \(R_i=\sum_j\Phi_{ij}/N\) and \(G=\sum_i R_i/N\) to evaluate
\(\Phi'_{ij}=\Phi_{ij}-R_i-R_j^\top+G\) in \(O(N^2)\) work with \(O(N)\)
scratch space. Compensated summation limits roundoff in both means.

The driver applies this once after symmetrization and before mass weighting.
The mass-weighted null vectors are \(M^{1/2}T\). Roundoff can give small
signed wavenumbers at Γ. The returned `hessian` contains the corrected IFCs
used for both Γ and dispersion, so the correction can also affect off-grid
points. In the ring above, the lower branch at \(q_x=1/4\) moves from
147.3072 to 133.9765 cm⁻¹.

For projected results, `path.compute(result, unit)` averages equivalent
cell origins before evaluating any q point. For each relative cell \(R\)
it uses \(\sum_S \Phi'(S,S+R)/N_\mathrm{cells}\), with cell indices wrapped
periodically. At Γ the sum over \(R\) includes every pair of cells, so the
matrix remains symmetric and a uniform translation still costs zero energy
even if the input varies slightly between cells. This step takes O(N²) work once per path. It leaves the
returned supercell matrix and modes unchanged. Raw results use only the
home-cell rows. In C++, pass `result.acoustic_sum_rule` as the final argument
of `path.compute(result.hessian, unit, result.na, result.nb, result.nc,
result.acoustic_sum_rule)` to select the same behavior.

The archived Si cases and the analytic chain derivation are in
[`response/phonons/REFERENCE.md`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/response/phonons/REFERENCE.md).

### Plane-wave forces in Python

With VIB and PW enabled, run this example from the repository root. It
doubles the first primitive lattice vector of diamond silicon. Each of
the 12 Cartesian coordinates of the four-atom cell gets two independent
force calculations at ±0.001 Å with the lattice fixed.

```python
import atomiverse as atv
import molpy
import numpy as np

a = 5.43
cell = (np.ones((3, 3)) - np.eye(3)) * (a / 2)
unit = molpy.Frame()
unit.meta["units_style"] = "metal"
unit.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))
atoms = molpy.Block()
for axis in "xyz":
    atoms.insert(axis, np.array([0.0, a / 4]))
atoms.insert("atomic_number", np.array([14, 14], dtype=np.uint32))
atoms.insert("mass", np.full(2, 28.085))
unit["atoms"] = atoms

si = atv.pw.UpfPseudopotential("tests/data/pw/Si_lda_nc.upf")
pw = atv.pw.PW(potentials=[si], ecut_ry=20, ecutrho_ry=80, xc="PZ81")
pw.set_grid([64, 32, 32])
pw.set_mixing(0.5)
pw.set_max_iter(200)
pw.set_convergence(1e-12)
driver = atv.vibration.Phonon(2, 1, 1)
driver.set_evaluator(pw)
result = driver.run(unit)
print(result.frequencies)
```

The driver keeps the evaluator alive. Configure both before the first
run and leave the evaluator idle while the driver uses it. PW needs a
periodic box and no neighbor list. If more than one potential describes
one element, supply zero-based `pw_species` indices as a uint64 atom
column. The driver repeats those indices with the basis. Mass weighting
uses the same IUPAC 2013 weights as the supercell calculation above.

Choose the electronic k points and FFT grid for the **expanded cell**.
The grid above doubles along the replicated direction. Every displaced
SCF must converge or the run raises an exception and leaves the input
unchanged. Force noise is amplified by the inverse displacement, so check
the spectrum against tighter SCF thresholds, larger cutoffs, denser k
meshes and larger supercells before interpreting soft modes.

The example returns a 12 by 12 Hessian in eV/Å² and 12 signed wavenumbers
in cm⁻¹ at supercell Γ. They include translations and modes folded from
the primitive zone boundary. This coarse electronic Γ-only example has
two negative wavenumbers, which denote imaginary frequencies.

### Directional limits at Gamma

In a 3D insulating crystal, a longitudinal polarization creates a macroscopic
electric field. Its restoring force can raise the longitudinal optical (LO)
frequency above the transverse optical (TO) frequencies. Start with **analytic
force constants at zero macroscopic field**. Including the field in the input
would count its contribution twice.

This example uses a model spring between Na and Cl sites. The dielectric
tensor and effective charges are illustrative. The two directions give
different splittings because both tensors are anisotropic.

```python
import atomiverse as atv
import molpy
import numpy as np

unit = molpy.Frame()
unit.meta["units_style"] = "metal"
unit.box = molpy.Box.ortho([5.0, 5.0, 5.0])
atoms = molpy.Block()
for axis in "xyz":
    atoms.insert(axis, np.array([0.0, 2.5]))
atoms.insert("atomic_number", np.array([11, 17], dtype=np.uint32))
unit["atoms"] = atoms

h = np.kron([[2.0, -2.0], [-2.0, 2.0]], np.eye(3))  # eV/Å²
result = atv.vibration.Phonon().run_from_cartesian(unit, h)
b = np.array([[2.0, 1, 0], [0, 3, 0], [0, 0, 1]])
path = atv.vibration.PhononDispersion()
limits = path.gamma_frequencies_cm(
    result,
    unit,
    directions=[[1, 0, 0], [0, 1, 0]],
    born_charges=[b, -b],
    dielectric=[[4, 1, 0], [1, 5, 0], [0, 0, 6]],
)
print(limits[:, 3:])  # two optical triplets in cm⁻¹
```

Supply one Born tensor per unit atom in the original order.
In elementary charges, \(Z_{\kappa,\alpha\beta}=\Omega\,\partial
P_\alpha/\partial u_{\kappa\beta}\) has polarization along rows and
displacement along columns. Use the symmetric positive definite **relative
electronic** permittivity \(\epsilon_\infty\). All vectors and tensors are
Cartesian. The finite, nonzero approach vector \(d\) can have either sign
and any length.

With \(P=\sum_\kappa Z_\kappa u_\kappa/\Omega\), eliminating the longitudinal
field from \(d^\top(\epsilon_\infty E+4\pi P)=0\) adds the cell energy
\(2\pi\Omega(d^\top P)^2/(d^\top\epsilon_\infty d)\). Differentiating twice
gives the [Gonze–Lee correction](https://doi.org/10.1103/PhysRevB.55.10355)
in Hartree atomic units, with the **unit-cell** volume \(\Omega\) in bohr³,

\[
 v_\kappa = Z_\kappa^\top d/\sqrt{m_\kappa},\qquad
 D(d) = D_{\rm analytic}(\Gamma) +
 \frac{4\pi vv^\top}{\Omega\,d^\top\epsilon_\infty d}.
\]

Both terms use the same masses in amu before conversion to cm⁻¹.
The analytic matrix is formed once using the same origin convention as
`compute`. Each rank-one update costs \(O(N^2)\) before the \(O(N^3)\)
real symmetric eigenvalue solve. The result contains one ascending row of
\(3N\) signed wavenumbers per direction. Negative values denote instabilities.

For this spring, two optical roots stay at \(\omega^2=kS\), where
\(S=1/m_{\rm Na}+1/m_{\rm Cl}\). The third gains
\(4\pi S\lVert B^\top d\rVert^2/(\Omega d^\top\epsilon_\infty d)\).
Several branches can mix in a general crystal. Charge neutrality keeps
the correction orthogonal to all rigid translations. Each component must
satisfy \(\lvert\sum_\kappa Z_\kappa\rvert\le
10^{-12}\max(1,\sum_\kappa\lvert Z_\kappa\rvert)\) in elementary charges.

This call leaves the fractional path unchanged. It neither generates
response tensors via DFPT nor interpolates dipole interactions at finite q.

### Supplying Cartesian force constants

If you already have the full supercell Hessian, call
`PhononDispersion.compute_from_cartesian` directly. This example uses two
repeats of a carbon chain. Both nearest neighbours fold onto the same
partner, so the block includes two springs per Cartesian direction.
The negative spring gives a negative wavenumber away from Γ.

```python
import atomiverse as atv
import molpy
import numpy as np


def carbon_chain(n):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.ortho([2.0 * n, 8.0, 8.0])
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.full(n, 6, dtype=np.uint32))
    atoms.insert("x", 2.0 * np.arange(n))
    atoms.insert("y", np.zeros(n))
    atoms.insert("z", np.zeros(n))
    frame["atoms"] = atoms
    return frame


unit, supercell = carbon_chain(1), carbon_chain(2)
block = 2 * np.diag([7.5, 2.0, -1.25])
hessian = np.block([[block, -block], [-block, block]])
path = atv.vibration.PhononDispersion()
path.set_qfrac([[0, 0, 0], [0.125, 0, 0], [0.5, 0, 0]])
bands = path.compute_from_cartesian(unit, supercell, hessian, 2, 1, 1, hessian_units="eV/Angstrom^2")
print(bands.frequencies_cm)
```

Supply periodic frames with nonsingular cells and `atomic_number`.
The method uses IUPAC-2013 masses from these numbers. For a unit cell
with n atoms, repeat its lattice columns by the positive integers
`na, nb, nc`. Number the supercell atoms from zero as
`((ia * nb + ib) * nc + ic) * n + i`, where `i` is the basis index.
The site must equal the translated basis position modulo the supercell.
The tolerance on the Cartesian distance and on the Frobenius norm of the
cell difference is 64 times the atom storage precision's machine epsilon
times the Frobenius norm of the expected supercell matrix.

Pass a finite, symmetric `float64` array of shape `(3*N, 3*N)` in xyz order
per atom, with N = n × na × nb × nc. Read-only and strided arrays work.
The required `hessian_units="eV/Angstrom^2"` declares the units of this
unweighted energy Hessian. You are responsible for matching the array to
the supplied frame and units. Every block for cells R and S must equal
the home block at S − R modulo the repeats, to within
`1e-10 * max(1, abs(home entry))` in eV/Å². All rows are checked before
the same shortest-image interpolation as above. The result keeps all
3n signed branches in cm⁻¹. No evaluator, acoustic sum rule or rigid-mode
projection is applied.

### Diamond silicon in Python

The eight sites below form a conventional cubic cell. The edge places the
nearest neighbours at the minimum of the Stillinger–Weber pair energy.
A common shift keeps the ±0.001 Å displacements away from the box faces.

```python
import atomiverse as atv
import molpy
import numpy as np

a = 5.430949778405214
fcc = np.array([[0, 0, 0], [0, 2, 2], [2, 0, 2], [2, 2, 0]])
xyz = a * (np.vstack([fcc, fcc + 1]) / 4 + 0.125)
unit = molpy.Frame()
unit.meta["units_style"] = "metal"
unit.box = molpy.Box.cube(a)
atoms = molpy.Block()
for key, column in zip("xyz", xyz.T, strict=True):
    atoms.insert(key, column.copy())
atoms.insert("tag", np.arange(1, 9, dtype=np.int32))
atoms.insert("atomic_number", np.full(8, 14, dtype=np.uint32))
atoms.insert("mass", np.full(8, 28.085))
unit["atoms"] = atoms

sw = atv.potentials.StillingerWeber("Si")
driver = atv.vibration.Phonon(2, 2, 2)
driver.set_evaluator(sw)
driver.set_neighbor(atv.neighbor.NeighborList(sw.neighbor_cutoff, 0.3))
result = driver.run(unit)
path = atv.vibration.PhononDispersion()
path.set_qfrac([[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0.5]])
bands = path.compute(result, unit)
print(result.hessian.shape, bands.frequencies_cm[:, -1])
```

The interaction cutoff is 3.77118 Å. The 0.3 Å skin is additional, and
the list is checked at every displacement. Use `threebody=False` only to
study the pair term alone. The mass table gives Si 28.085 u and also
includes Ga (69.723 u) and N (14.007 u).

The 64-atom Hessian has shape `(192, 192)`. Each fractional q point in
the conventional reciprocal basis has 24 branches. The highest Γ mode
is about 594.84 cm⁻¹. The three translations can have small residual
frequencies because no acoustic sum rule is imposed. Increase the repeats
to check convergence between grid points. The archived calculation below
used a rounded cell edge and supplied the entire supercell to the driver.

## Common setup

### Force constants and dynamical matrix

Central differences with \(h = 10^{-3}\) Å (`kHessianStepAngstrom`, the same
step as the molecular Hessian):

\[
\Phi_{i\alpha,j\beta}
  = -\frac{F_{j\beta}(+\mathbf{e}_{i\alpha}h) - F_{j\beta}(-\mathbf{e}_{i\alpha}h)}{2h}
  \quad[\mathrm{eV}/\mathrm{\AA}^2],
\]

then \(\Phi \leftarrow (\Phi+\Phi^\top)/2\). \(\Phi\) is converted
eV/Å² → Hartree/Bohr² with the NIST factors of `MassWeighting` /
`PhononDiagonalizer`; eigenvalues become wavenumbers [cm⁻¹] via
`nist::au2wavenumber()` (CODATA-2014 path shared with molecular vib). All
\(3N\) modes are reported ascending; imaginary modes (\(\lambda < 0\)) appear as
**negative** \(\omega\).

Frequencies and force constants live on the result objects
(`PhononResult`, `PhononDispersionResult`), never on Frame (Frame purity).
Forces on Frame remain eV/Å during the FD loop.

### Relation to other phonon products

| Product | What it computes | Surface |
| ------- | ---------------- | ------- |
| `cpu::vib::Hessian` | free-molecule FD Hessian + TR project + thermochem | molecular |
| `cpu::vib::Phonon` | supercell FD Φ → \(\omega\) at **supercell Γ** | crystal Γ (folded) |
| `cpu::vib::PhononDispersion` | Fourier of supercell Φ → \(\omega(\mathbf{q})\) on unit cell | crystal **q-path** |
| `cpu::pw::DfptPhonon` | analytic DFPT dynamical matrix at **q = 0** (PW LSDA) | Γ DFPT |

### Archived Stillinger–Weber diamond Si twin

| Setting | Value |
| ------- | ----- |
| Structure | diamond Si, conventional cubic 8-atom cells |
| Lattice constant \(a\) | **5.431 Å** (SW fit target) |
| IFC supercell | **2×2×2** conventional → **64 atoms**, box \(L = 2a = 10.862\) Å |
| Why 2×2×2 | SW cutoff \(a\sigma = 3.7712\) Å requires \(L > 2\times\) cutoff (same gate as the `md/manybody-potentials` section `sw_si`) |
| Force engine | Stillinger–Weber Si (`cpu::StillingerWeber{cpu::SWPotential(Si, "stillinger-weber")}`) |
| SW parameters | Stillinger & Weber, *Phys. Rev. B* **31**, 5262 (1985) |
| FD step \(h\) | \(10^{-3}\) Å (`kHessianStepAngstrom`) |
| Neighbor | always-rebuild (`check=false`), cutoff \(a\sigma\) |
| Masses | Si lookup 28.085 u via `cpu::vib::mass_amu(Z)`. The historical input used 28.0855 u. |
| `Phonon` factors | \(n_a=n_b=n_c=1\) on the already-built supercell (Γ of that cell) |

Fractional diamond sites are tiled over \(2^3\) conventional 8-atom cells;
`expand_supercell` is unit-tested in
`tests/cpu/vibration/test_supercell.cpp` for lattice columns, basis order,
translated coordinates, identities, masses and tags.

Shared FD sequence (both sections):

```cpp
cpu::SWPotential pot(molrs::Element::Si, "stillinger-weber");
const double cutoff = pot.cutoff();  // a*σ ≈ 3.7712 Å; need L > 2×cutoff

cpu::vib::Phonon phonon(/*na=*/1, /*nb=*/1, /*nc=*/1);  // Γ of the 64-atom SC
phonon.set_neighbor(cpu::NeighborList<>{cutoff, 0.3, 1, 0, false});
phonon.on(ATV::vib::Phase::force).add(cpu::StillingerWeber{pot});
// PW/GPW: .add(std::move(pw));  // cpu::pw::PW mounted directly
phonon.build();
// frame: the 64-atom supercell
cpu::vib::PhononResult pr = phonon.run(frame);
// pr.frequencies [cm^-1], length 3*N; pr.hessian [eV/Å²]; pr.n_atoms
```

**Why SW, not PW/GPW.** A full ab initio FD Hessian is \(6N_\mathrm{sc}\)
SCF+force evaluations. The machinery under test is supercell expansion, the
crystal \(3N\) diagonalization, the IFC Fourier and the public
`Phonon` / `PhononDispersion` API. SW supplies periodic many-body forces with a
literature potential and finishes well inside the ≤ 60 s e2e budget. Mounting
`cpu::pw::PW` (or GPW) on `vib::Phase::force` is the same public composition
path for a CP2K energy/frequency twin.

### Oracle

The reference is the **Γ acoustic sum rule** (an `analytic` identity: at a
stress-free crystal minimum the three acoustic branches vanish at
\(\mathbf{q}=0\); residual \(|\omega|\) is FD / force noise) plus the published
**SW optical scale**. The optical band rejects unit disasters (Hz vs cm⁻¹,
free-atom zero spectrum, NaN) without freezing Atomiverse's own digits as a
golden snapshot. Experimental Si TO/LO(Γ) ≈ 520 cm⁻¹ is **not** the pin — SW is
classical and systematically stiffer.

Each section takes much less than 1 s. There is no timing comparison.

### Common exclusions and limitations

- The pins are **classical SW**, not PW/GPW FD frequencies vs CP2K Quickstep
  (the composition path for ab initio forces is public).
- The archived SW checks used unprojected IFCs. Their near-zero acoustic
  frequencies at Γ test the forces independently of the optional correction.
- Molecular thermochemistry / IR / free-molecule TR projection stay on
  `cpu::vib::Hessian`.
- No CUDA phonon path; no MPI multi-rank FD scaling gate.
- SW optical \(\omega\) is systematically stiffer than experimental Si
  (~520 cm⁻¹); compare SW literature, not Raman experiment.

### References

- F. H. Stillinger and T. A. Weber, *Phys. Rev. B* **31**, 5262 (1985).
- Standard FD phonon machinery (phonopy / Togo–Tanaka finite displacements and
  supercell IFC Fourier construction; CP2K `VIBRATIONAL_ANALYSIS` as intended
  Quickstep twin).
- Roadmap: [dft.md](../../roadmap/dft.md) §11 phonons / DFPT.
- Background: [Chapter 8 — Plane-Wave DFT](../ch08-plane-wave.md),
  [Chapter 9 — GPW](../ch09-gpw.md),
  [Chapter 14 — Vibrations](../ch14-vibrations.md).

## phonon-dispersion-si — Phonon dispersion ω(q), diamond Si (SW IFC Fourier) {#phonon-dispersion-si}

Phonon band structure \(\omega(\mathbf{q})\) from the 2×2×2 supercell IFCs of
[fd-phonon-supercell](#fd-phonon-supercell), Fourier-transformed onto the
conventional cubic 8-atom unit cell along **Γ → X → L**. Orthogonal to
[dfpt-phonon-si](response-dfpt.md#dfpt-phonon-si) (Γ DFPT, not this Fourier
path).

### Method

Given \(\Phi\) of an \(n_a\times n_b\times n_c\) supercell (atom order =
`cpu::vib::expand_supercell`), the mass-weighted dynamical matrix of the
**unit cell** at fractional \(\mathbf{q}\) is

\[
D_{\alpha\beta}(\kappa\kappa';\mathbf{q})
  = \frac{1}{\sqrt{m_\kappa m_{\kappa'}}}
    \sum_{\ell'}
    \Phi_{\alpha\beta}(0\kappa,\,\ell'\kappa')
    \,e^{2\pi i\mathbf{q}\cdot\mathbf{R}_{\ell'}}
  \qquad[\mathrm{Hartree}/(\mathrm{Bohr}^2\,\mathrm{amu})].
\]

Branches at each \(\mathbf{q}\) are sorted ascending. \(\mathbf{q}\) is given
in fractional crystal coordinates of the unit cell. The regression path:

| Label | Fractional \(\mathbf{q}\) |
| ----- | ------------------------: |
| Γ | \((0,0,0)\) |
| mid Γ–X | \((1/4,0,0)\) |
| X | \((1/2,0,0)\) |
| mid X–L | \((1/2,1/4,1/4)\) |
| L | \((1/2,1/2,1/2)\) |

`PhononDispersion::set_diamond_path(n_seg)` gives the FCC/diamond
Γ–X–W–L–Γ–K path (same waypoints as `cpu::pw::Bands::set_diamond_path`); an
empty `qfrac` at `compute` time fills `set_diamond_path(4)`.

**Why the conventional cubic cell (not the 2-atom primitive).** The classical
neighbor cell list uses `Box::length(d) = cell(d,d)`, which is **0** for the
diamond primitive triclinic cell and can hang orthorhombic min-image helpers.
The Fourier API itself is cell-agnostic; the conventional 8-atom cell is the
SW geometry of `fd-phonon-supercell`. At \(\mathbf{q}=0\) the Fourier spectrum
of the conventional cell recovers the same acoustic / optical physics as the
supercell-Γ FD spectrum of the 64-atom cell (zone-folded branches sit among the
\(3N_\mathrm{unit}=24\) modes).

**Observables.**

| Symbol | Definition | Unit |
| ------ | ---------- | ---- |
| \(\omega_b(\mathbf{q})\) | `PhononDispersionResult::frequencies_cm[iq][ibranch]` | cm⁻¹ |
| \(\mathbf{q}_\mathrm{frac}\) | `PhononDispersionResult::qfrac` | crystal |
| \(N\) | `n_atoms_unit` (unit cell); branches \(= 3N\) | — |
| \(n_a,n_b,n_c\) | supercell factors that built Φ | — |
| \(\Phi\) | upstream `PhononResult::hessian` | eV/Å² |

### Code

Header `phonon_dispersion.h`, implementation
`src/cpu/vibration/phonon_dispersion.cpp` (Fourier \(D(\mathbf{q})\) +
eigensolve). After the shared FD sequence on
`sc = cpu::vib::expand_supercell(unit, 2, 2, 2)`:

```cpp
cpu::vib::PhononDispersion path;
path.set_qfrac({
    {0.0, 0.0, 0.0},   // Γ
    {0.25, 0.0, 0.0},
    {0.5, 0.0, 0.0},   // X
    {0.5, 0.25, 0.25},
    {0.5, 0.5, 0.5},   // L
});
// or: path.set_diamond_path(/*n_seg=*/4);

const cpu::vib::PhononDispersionResult r =
    path.compute(pr.hessian, frame, /*na=*/2, /*nb=*/2, /*nc=*/2);
// r.frequencies_cm[iq][ibranch] [cm^-1]; r.n_branches == 24
```

Here `frame` is the conventional 8-atom unit cell and `pr` the result of the
shared sequence.

### Accuracy

Branches \(3N = 24\) (conventional unit cell, \(N=8\)); q-path Γ → mid → X →
mid → L (5 points). Measured pins (Release, `OMP_NUM_THREADS=4`):

| Quantity | Atomiverse / pin | External / rule | Tol / band | Notes |
| -------- | ---------------: | --------------- | ---------- | ----- |
| Branches / path length | **24 / 5** | \(3N\), \(N=8\); 5 q | exact | hard-coded |
| Γ \(\lvert\omega\rvert_\mathrm{ac,max}\) (3 lowest) | **0.00** cm⁻¹ | Γ acoustic sum rule | **&lt; 30** cm⁻¹ | no ASR projection |
| Γ \(\omega_\mathrm{max}\) (optical) | **594.82** cm⁻¹ | SW optical scale | **[500, 900]** cm⁻¹ | same window as FD Γ twin |
| X \(\omega_\mathrm{max}\) | **562.56** cm⁻¹ | SW zone-boundary band | **[300, 900]** cm⁻¹ | finite optical/acoustic |
| L \(\omega_\mathrm{max}\) | **559.27** cm⁻¹ | SW zone-boundary band | **[300, 900]** cm⁻¹ | finite optical/acoustic |
| Sorted / finite | yes | every path q | exact | NaN / disorder fail |
| Frame pollution | none | result-only | — | \(\omega\) on `PhononDispersionResult` |

### Performance

ATV wall ≈ 0.07 s: the FD cost of `fd-phonon-supercell` (64-atom SW, \(6N\)
displacements) plus a cheap Fourier path.

### Limitations

- **IFC Fourier**, not finite-\(\mathbf{q}\) DFPT Sternheimer; analytic
  \(q\neq 0\) response is on [response-dfpt.md](response-dfpt.md#dfpt-finite-q-si).
- The sections use the conventional cubic cell for the SW neighbor list.
- Ordinary Fourier interpolation omits the macroscopic field. For polar crystals use
  [directional limits at Gamma](#directional-limits-at-gamma) with supplied Born tensors.

### References

- S. Baroni, S. de Gironcoli, A. Dal Corso, P. Giannozzi, *Rev. Mod. Phys.*
  **73**, 515 (2001) (DFPT context).

## fd-phonon-supercell — Finite-displacement supercell phonons, diamond Si (Γ, SW) {#fd-phonon-supercell}

Γ-point phonons of the 64-atom diamond Si supercell: the full \(3N\) spectrum
of `cpu::vib::Phonon` gated by the acoustic sum rule and the SW optical band.

### Method

Γ-point phonons of an \(n_a\times n_b\times n_c\) supercell of a periodic unit
cell. Lattice vectors are the rows of `frame.box.cell()` [Å]:

\[
\mathbf{a}' = n_a\mathbf{a},\quad
\mathbf{b}' = n_b\mathbf{b},\quad
\mathbf{c}' = n_c\mathbf{c}.
\]

Image \((i,j,k)\) places every unit-cell atom at
\(\mathbf{R} + i\mathbf{a} + j\mathbf{b} + k\mathbf{c}\)
(\(i\in[0,n_a)\), etc.). Types and masses replicate; tags renumber uniquely.
`expand_supercell` does **not** copy topology (bonds/angles) — force engines
that need connectivity rebuild it. The dynamical matrix at Γ is mass-weighted
through the shared `MassWeighting` path (Hartree/Bohr²/amu):

\[
D_{i\alpha,j\beta}
  = \frac{\Phi_{i\alpha,j\beta}}{\sqrt{m_i m_j}}.
\]

**Pipeline (structural components, fixed budget).** Same phase enum as
`Hessian` (`setup` → `displace` → `force` → `accumulate` → … → `diagonalize`);
`expand_supercell` (when \(n_a n_b n_c > 1\)) → `DisplaceStep` /
`HessianAccumulator` / `Symmetrize` / optional translational projection /
`MassWeighting` / `PhononDiagonalizer`.
Termination is \(6N_\mathrm{sc}\) displacements + one finalize pass. The
crystal path uses `PhononDiagonalizer` (full \(3N\)) instead of the molecular
TR projector + thermochemistry.

| | Molecular `cpu::vib::Hessian` | Crystal `cpu::vib::Phonon` |
| - | --- | --- |
| System | free molecule | crystal (PBC forces) |
| Cell | ignored for modes | supercell expansion |
| Diagonalizer | TR project \(3N-6/5\) | full \(3N\) spectrum |
| Output | vib + thermochem | \(\omega\) [cm⁻¹] (+ Hessian / modes on result) |

**Observables.**

| Symbol | Definition | Unit |
| ------ | ---------- | ---- |
| \(\omega_k\) | `PhononResult::frequencies` (length \(3N\), ascending) | cm⁻¹ |
| \(\Phi\) | `PhononResult::hessian` | eV/Å² |
| \(N\) | `n_atoms` (supercell); `n_unit` before expansion | — |
| \(n_a,n_b,n_c\) | supercell factors on the result | — |

### Code

Headers `phonon.h`, `phonon_result.h`, `supercell.h`, `phonon_diagonalizer.h`;
implementation `src/cpu/vibration/phonon.cpp` (`run()` / expand + FD loop).
The Frame passed to the shared FD sequence already is the 2×2×2 conventional
supercell (`diamond_conventional(5.431, 2)`, \(N = 64\)), so `Phonon(1,1,1)`
takes Γ of that cell. To expand a true unit cell instead, construct
`Phonon(2, 2, 2)` or call
`cpu::vib::expand_supercell(unit, 2, 2, 2)`.

### Accuracy

Measured twin (Release, `OMP_NUM_THREADS=8`):

| Quantity | Atomiverse / pin | External / rule | Tol / band | Notes |
| -------- | ---------------: | --------------- | ---------- | ----- |
| Mode count | **192** | \(3N\), \(N=64\) | exact | hard-coded in regression |
| Acoustic \(\lvert\omega\rvert_\max\) (3 lowest) | **0.000 cm⁻¹** (measured) | Γ acoustic sum rule | **&lt; 30 cm⁻¹** | residual = FD / force noise |
| Highest optical \(\omega\) | **594.822 cm⁻¹** (measured) | SW optical scale | **[500, 900] cm⁻¹** | exp. Si TO(Γ) ≈ 520 cm⁻¹; SW overshoots |
| Frame pollution | none | result-only | — | \(\omega\), \(\Phi\) on `PhononResult` |

### Performance

ATV wall ≈ 0.06 s.

### Limitations

- Γ of the supercell only — the finite-\(q\) path is
  [phonon-dispersion-si](#phonon-dispersion-si).
- No DFPT ([dfpt-phonon-si](response-dfpt.md#dfpt-phonon-si)).
