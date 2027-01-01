# Basis Sets

Status tables: [Hartree–Fock roadmap](../roadmap/hartree-fock.md).

An orbital is a function of position, but a computer can optimize only a
finite representation. A basis set provides the vocabulary with which that
function is described. A larger vocabulary gives more freedom, but does not
automatically improve every property or every numerical condition.

**Learning goals.** Expand orbitals in a basis, interpret overlap, distinguish
polarization and diffuseness, and design a controlled basis study.

**Before you begin.** Eigenvectors and the variational bound in
[Mathematical Tools](mathematical-tools.md).

## From a function to coefficients

An orbital assigns a probability amplitude to each position. Write
$\psi_i(\mathbf r)=\sum_\mu C_{\mu i}\chi_\mu(\mathbf r)$: the chosen
functions $\chi_\mu$ are the basis, and the coefficients are unknown.
The basis cannot represent features outside its span. That restriction is
distinct from the electronic approximation used to determine the coefficients.

Atom-centered Gaussians make many integrals tractable. Contractions combine
primitives with fixed coefficients. Split-valence functions add radial
freedom, polarization functions add angular freedom, and diffuse functions
represent extended tails. Their usefulness depends on the physical question.

The overlap matrix $S_{\mu\nu}=\langle\chi_\mu|\chi_\nu\rangle$ measures
inner products, not bond orders. Near-dependent functions give small overlap
eigenvalues and amplify numerical noise under orthogonalization. Removing
a small but nonzero eigenvalue changes the variational space; report the
threshold and check its influence instead of describing the operation as lossless.

## What the variational bound guarantees

For a fixed Hamiltonian, a normalized trial state has energy no lower than
the ground state. Consequently an enlarged *nested* trial space cannot raise
the fully minimized variational energy. Arbitrary named basis families need
not be nested, and an SCF procedure can find different local solutions.
Monotonic improvement is therefore conditional, not a theorem about a list
of increasingly elaborate basis names. It is also not a bound on dipoles
or vibrational frequencies.

## Finite orbital expansions

A molecular orbital is a continuous function of space. We cannot store a
continuous function, so we expand it in a finite set of fixed **atomic-orbital
basis functions** $\{\chi_\mu\}$:

$$
\psi_i(\mathbf{r}) = \sum_\mu C_{\mu i}\, \chi_\mu(\mathbf{r}).
$$

The basis is the window through which the SCF sees the true orbital. A
minimal basis (one function per occupied atomic shell) is a narrow window: it
can represent the gross shape of a bond but not its polarization or its
radial flexibility. A larger basis — more functions per shell (split
valence), functions of higher angular momentum (polarization) — widens the
window, and the fully minimized variational energy cannot increase when the new
space contains the old one and the Hamiltonian is unchanged. Named basis
families do not automatically satisfy this nesting condition.

Two practical facts follow:

- **Gaussians, not Slater functions.** Real atomic orbitals decay like
  $e^{-\zeta r}$ (Slater), but the four-index electron-repulsion integrals
  over Slater functions have no closed form. The universal compromise, since
  Boys (1950), is to build each basis function from a fixed contraction of
  Gaussians $e^{-\alpha r^2}$, for which every integral is analytic. "STO-3G"
  literally means *Slater-Type Orbital approximated by 3 Gaussians*.
- **The energy converges but never terminates.** There is no "exact" finite
  basis. You climb a ladder — STO-3G → 6-31G → 6-31G* → def2-SVP → … — until
  the property you care about stops moving by more than your target
  tolerance. That climb is *basis-set convergence*.

## Representation error

Choosing a Gaussian basis is one instance of a pattern that appears in every
electronic-structure method in this book: **the physics is exact, the
discretization is not, and you converge the discretization until the answer
stops moving.**

- **Gaussian basis** (this chapter): converge the AO set STO-3G → def2-SVP.
- **Plane-wave DFT** ([Plane Waves](ch08-plane-wave.md)): converge the kinetic-energy
  cutoff `ecut` and the k-point mesh — a plane-wave basis is just a
  *different* finite window, converged with a single knob.
- **DFT XC grid** ([Density Functional Theory](ch05-kohn-sham-dft.md)): converge the radial/angular
  grid until the integrated electron count and `E_xc` stabilize.

In each case the discipline is identical: pick the knob, run a short series,
watch the property of interest, and report the setting at which it is
converged to your tolerance. A basis set is not a magic keyword — it is a
convergence parameter you are responsible for.

## Polarisation, diffuse functions, and the third period

Pople names encode construction. `6-31G` is split-valence; `*` adds heavy-atom
d polarisation; `**` also polarises hydrogen; `+` / `++` add diffuse shells.
Dunning’s `cc-pVXZ` family builds polarisation into the correlation sequence;
`aug-` adds one diffuse shell per angular momentum present.

Polarisation and diffuse functions answer different questions. Polarisation
allows the density to **deform** (higher \(\ell\)). Diffuse functions allow it
to **extend** (smaller exponents). Neutral closed-shell ground states are
usually limited by polarisation; anions, Rydberg states, polarisabilities, and
hydrogen-bond tails often require diffuse functions.

Anions make the point concrete. With a compact basis, the extra electron has
nowhere to go: \(\varepsilon_{\mathrm{HOMO}}\) can even become **positive**,
which is a basis artefact rather than a physical unbound state. For OH⁻ at
\(r=0.964\,\mathrm{Å}\):

| Basis | \(\varepsilon_{\mathrm{HOMO}}\) / Ha |
|---|---:|
| STO-3G | \(+0.252\) (artefact) |
| 6-31G* | \(-0.038\) |
| 6-31+G* | \(-0.104\) |

From 6-31G* to 6-31+G* the total energy drops by about \(50\,\mathrm{mHa}\),
while the HOMO deepens by about \(66\,\mathrm{mHa}\). Energy convergence and
property convergence are not the same ladder.

Tables for 6-31G, 6-31G*, 6-31+G*, def2-SVP, def2-TZVP, and aug-cc-pVDZ cover
Na–Ar (and K/Ca in the Pople sets). Unsupported elements throw; there is no
silent fallback. Static tables are generated offline and compiled in.

| Quantity | Engine | PySCF 2.14.0 |
|---|---:|---:|
| \(\varepsilon_{\mathrm{HOMO}}\)(OH⁻, 6-31+G*) / Ha | −0.10357976 | −0.10357977 |
| \(E\)(OH⁻, 6-31+G*) / Ha | −75.37629336 | −75.37629336 |
| \(E\)(Cl⁻, 6-31+G*) / Ha | −459.53966104 | −459.53966104 |
| \(E\)(H₂O, aug-cc-pVDZ, sph.) / Ha | −76.04139352 | −76.04139352 |

## Practice plan

At one water geometry, keep charge, spin, method, and convergence controls
fixed while changing the basis. Record basis size, energy, dipole, and cost.
Compare with an independent engine at each identical basis and angular
convention, rather than comparing unlike models under the same name.

For weakly bound fragments, investigate basis-set superposition error using
ghost basis centers and matched fragment geometries. For effective core
potentials or scalar relativity, keep the basis and Hamiltonian conventions
compatible; their absolute energy zeros need not match all-electron results.

## Setup fragments

The fragments may omit initialization. Ionization energies in eV:

| System | Koopmans 6-31G | Experiment |
|--------|---------------:|-----------:|
| He | 24.875 | 24.587 |
| H₂ | 16.201 | 15.426 |
| H₂O | 13.643 | 12.620 |
| NH₃ | 11.294 | 10.800 |
| CH₄ | 14.804 | 13.600 |

| System | Koopmans | ΔSCF | Experiment |
|--------|---------:|-----:|-----------:|
| He | 24.875 | 23.444 | 24.587 |
| H₂O | 13.643 | 10.978 | 12.620 |
| CH₄ | 14.796 | 13.419 | 13.600 |

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G};
```

## Basis selection

Atomiverse names each basis with an enum and resolves it to concrete shells
inside the method's private integral workspace. From
[`basis_set.h`](https://github.com/MolCrafts/Atomiverse/blob/dev/include/atomiverse/cpu/scf/basis_set.h):

```cpp
enum class BasisSet {
    STO3G,       // minimal (H–Ar). The production baseline.
    Pople631G,   // 6-31G  split-valence, no polarization
    Pople631Gs,  // 6-31G* d-polarization on heavy atoms
    Pople631pGs, // 6-31+G* heavy-atom diffuse sp + d-polarization
    Def2SVP,     // def2-SVP  Ahlrichs split-valence polarized
    Def2TZVP,    // def2-TZVP triple-zeta
    AugCcPVDZ,   // aug-cc-pVDZ Dunning DZ + diffuse augmentation
    CcPVDZ,      // cc-pVDZ Dunning DZ (H and O only)
    Def2TZVPPD,  // def2-TZVPPD diffuse triple-zeta with polarization
    Def2TZVPPDCartesian, // the same contractions with Cartesian functions
    MINIX,       // spherical minimal basis for HF-3c
    Def2MSVP,    // def2-mSVP modified split-valence basis
    Def2mTZVP,   // spherical def2-mTZVP orbitals
};
```

Under the hood a `BasisSet` + the frame's atoms is resolved into a
`ShellList` — flat AO descriptors with per-shell contraction lengths, which
is why the machine handles mixed contractions (6-31G's 6/3/1, def2-SVP's up
to 7) without special-casing. You do not touch `ShellList` directly for a
normal calculation; the method rebuilds it from the Frame on every
`calc_energy(frame)`. The AO count surfaces on the wavefunction — it is the row
dimension of the MO coefficient matrix:

```cpp
using Spin = cpu::scf::SlaterDeterminant::Spin;

rhf.calc_energy(frame);
const auto& det = rhf.determinant();
int n_ao    = static_cast<int>(det.coefficients(Spin::alpha).shape()[0]);
int n_alpha = det.n_electrons(Spin::alpha);   // (Σ Z − charge) split by spin;
                                              // = n_occ for a closed shell
```

`n_ao` is the number you watch: it is the dimension of every matrix in
the SCF, and cost scales steeply with it (roughly $N^3$ for the
diagonalization, worse for conventional integrals), which is the price of a
wider window.

### Element and basis coverage — the no-fallback rule

Each header in `cpu/scf/basis_data/` lists its elements:

| Basis | Elements |
|---|---|
| STO-3G | H–Ar (Z = 1–18) |
| 6-31G | H, He, C–F, Na–Ar, K, Ca |
| 6-31G\*, 6-31+G\* | H, C–F, Na–Ar, K, Ca |
| def2-SVP | H, C–F, Na–Ar, Rb–Rn (without Ce–Lu) |
| MINIX | H–Kr all-electron, Rb–Xe with def2-ECP |
| def2-mSVP | H–Kr all-electron, Rb–La and Hf–Rn with def2-ECP |
| def2-TZVP, aug-cc-pVDZ | H, C–F, Na–Ar |
| cc-pVDZ | H, O |
| def2-TZVPPD | H–Rn (without Ce–Lu) |
| def2-mTZVP | H–Yb, Hf–Rn, Th–Lr |

If you ask for a
basis/element combination that is not tabulated, the shell-list build inside
`calc_energy(frame)` **throws** `std::runtime_error` rather than
silently substituting a nearby basis. There are *no fallback values* by
design — a wrong answer that runs is worse than an exception that stops you.

### def2-mTZVP orbitals

The modified triple-zeta basis of [Brandenburg et al. (2018)](https://doi.org/10.1063/1.5012601)
uses three s contractions on each hydrogen. Oxygen has five s, three p and
two d contractions. With spherical harmonics that gives water 30 orbitals.
Selecting this basis supplies only the orbitals of B97-3c. The example
computes a PBE energy without the composite method's corrections.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.zeros(3))
atoms.insert("y", np.array([0.0, 0.7572, -0.7572]))
atoms.insert("z", np.array([0.1173, -0.4692, -0.4692]))
frame["atoms"] = atoms

ks = atv.scf.RKS("def2-mTZVP", "PBE", tol=1e-11, max_iter=200)
ks.set_init_guess("hcore")
ks.set_grid("Fine")
ks.set_convergence(1e-11, residual=1e-8)
result = ks.calc_energy(frame)
assert ks.converged() and ks.electron_count == 10
print(result.energy_ha)  # about -76.369659 Ha
```

The Basis Set Exchange v1 orbital table contains no core potentials.
The default `def2-ECP+Stuttgart-RSC` pairs H–Kr with all electrons,
Rb–La and Hf–Rn with def2-ECP, and Ce–Yb and Th–Lr with Stuttgart RSC
1997 small cores of 28 and 60 electrons, respectively. Lu lacks a matched
core here and Fr–Ac lack orbital rows. A real center above Kr requires
its matching core even when you call `set_ecp` explicitly. X2C would count
scalar relativity twice and is rejected for such centers. Ghosts carry
only basis functions.

For example, Th⁴⁺ has 26 electrons after core removal and charge adjustment.
Its 29 contractions yield 99 spherical functions, including nine g functions.
The Fine grid uses elemental Z, with 105 radial points and up to 434 angular
points for period seven. For Th the Bragg radius is 1.80 Å and the
Treutler–Ahlrichs scale is 1.5.

### HCl in STO-3G

Hydrogen contributes one Cartesian orbital. Chlorine contributes nine
from its 1s, 2s, 3s, 2p and 3p shells. Each contraction uses three
primitives. The core Hamiltonian guess uses the orbital basis alone.
A MINAO guess also needs separate auxiliary data.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([17, 1], dtype=np.uint32))
atoms.insert("mass", np.array([35.453, 1.008]))
for axis, displacement in zip("xyz", (0.27, -0.19, 1.26), strict=True):
    atoms.insert(axis, np.array([0.0, displacement]))  # Å
frame["atoms"] = atoms

rhf = atv.scf.RHF("STO-3G", tol=1e-11, max_iter=200)
rhf.set_convergence(1e-11, residual=1e-8)
rhf.set_init_guess("hcore")
forces = rhf.calc_forces(frame)
assert rhf.converged()
print(frame.meta["energy"], forces)  # eV and eV/Å, in Cl, H order
```

## A basis-set study

The mechanical recipe from [Hartree–Fock Theory](ch02-rhf.md) is unchanged; only the
`BasisSet` argument moves. A convergence study is therefore a loop over the
enum:

```cpp
using namespace ATV;
using Spin = cpu::scf::SlaterDeterminant::Spin;

cpu::Frame frame(3); // fixed H2O geometry: positions in Å, atomic numbers

for (auto basis : {cpu::scf::BasisSet::STO3G,
                   cpu::scf::BasisSet::Pople631G,
                   cpu::scf::BasisSet::Pople631Gs,
                   cpu::scf::BasisSet::Def2SVP}) {
    cpu::scf::RHF rhf{basis, /*charge=*/0, /*tol=*/1e-9, /*max_iter=*/100};
    rhf.calc_energy(frame);

    const int n_ao = static_cast<int>(
        rhf.determinant().coefficients(Spin::alpha).shape()[0]);
    std::printf("%-12s  n_ao=%3d  E = %.8f Ha  (%d iters)\n",
                cpu::scf::basis_set_name(basis), n_ao,
                rhf.energy(), rhf.iterations());
}
```

`calc_energy(frame)` writes the eV total energy to `frame.meta.get(kEnergy)`;
`energy()` reports the same total (electronic + nuclear) energy in
**Hartree**, alongside `converged()` and `iterations()` on the method, with
the spin-resolved orbital eigenvalues on `determinant()`. `basis_set_name`
gives the human-readable label for logs.

Pass the basis to the constructor and run — there is no separate integral or
config step:

```cpp
// Restricted HF
cpu::scf::RHF rhf{cpu::scf::BasisSet::Def2SVP};
rhf.calc_energy(frame);                               // rhf.energy() in Ha
```

The electron counts (`n_alpha`, `n_beta`) are resolved from the Frame
(Σ Z − charge) on every run, and the private integral workspace is rebuilt
whenever the geometry changes — nothing is tied to a
stale pack. That rebuild-from-Frame contract is the same one the dynamics
and optimization chapters rely on when the method is bound at a `force`
phase.

## Projecting occupied orbitals onto another basis

To express orbitals at a new geometry or in a different basis, supply two
molecular Frames in the same laboratory axes. Each Frame supplies its own
length units (Å for `electronic`), atomic numbers and atom order. The centers
can differ in number. As in molecular SCF, each Frame's image flags
(`ix`, `iy`, `iz`) unwrap its centers without changing the input.
There is no alignment, atom matching or periodic sum.

```python
import atomiverse as atv
import molpy
import numpy as np


def water(xyz):
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
    atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
    for axis, column in zip("xyz", np.array(xyz, dtype=float).T, strict=True):
        atoms.insert(axis, column.copy())
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    return frame


a = water([[0, 0, 0], [0.9572, 0, 0], [-0.239, 0.927, 0]])
b = water([[0.012, -0.018, 0.033], [0.973, 0.031, -0.022], [-0.211, 0.946, 0.059]])
mf = atv.scf.RHF("6-31G", tol=1e-11, max_iter=200)
mf.set_convergence(1e-11, residual=1e-8)
mf.calc_energy(a)
c = mf.occupied_coefficients()
transfer = atv.scf.OrbitalProjection("6-31G", "def2-SVP")
t = transfer.cross_overlap(a, b)
y, target_rank, projected_rank = transfer.project(a, b, c)
assert t.shape == (24, 13) and y.shape == (24, 5)
assert (target_rank, projected_rank) == (24, 5)
```

For source functions \(A\) and target functions \(B\), `cross_overlap` gives
\(T=\langle B|A\rangle\) with **target rows and source columns**. Each side
uses its own basis convention, including raw Cartesian contractions for
6-31G and normalized real spherical functions for def2-SVP. The overlaps
and coefficient matrices are dimensionless.

`project` minimizes \(\|AC-BY\|^2\) in the retained target space.
For \(S=\langle B|B\rangle\), the normal equations are \(SY=TC\).
Only eigenvalues strictly greater than `threshold` (default `1e-6`) count
toward `target_rank`. With retained eigenpairs \((V,\Lambda)\), the
minimum-norm solution is \(Y=X(X^T TC)\), where \(X=V\Lambda^{-1/2}\).
An empty retained basis raises an error. The result keeps every input
column, without renormalization or another SCF calculation.

`projected_rank` counts eigenvalues of \(Y^T S Y\) above
\(\epsilon_{64}\max(\text{target_rank},k)\lambda_{\max}\), where \(k\)
is the number of columns and \(\lambda_{\max}\) is the largest Gram
eigenvalue. A zero block has rank zero. Check this rank before treating
the columns as independent orbitals.

After a converged molecular solve, `occupied_coefficients()` copies the
columns with per-spin occupation above one half. RHF returns one matrix.
UHF returns an alpha/beta pair, including an empty channel when applicable,
and converts normalized STO-3G orbitals to the raw contraction convention.
Pass the pair directly to `project` for a list of two result triples.
Both blocks share the same metric factorization. For a ghost center,
call `mf.set_ghost_atoms([1])` before the RHF or UHF solve to keep the
second atom's basis functions while excluding its charge and electrons.
Keep its original atomic number in the Frame for projection.

## Cartesian and spherical shells

A d shell can be written in two angular bases. **Cartesian** functions use all
monomials with \(l_x+l_y+l_z=2\) (six components). **Spherical** (real solid
harmonic) functions use the five \(Y_{2m}\). The six Cartesian functions
contain an \(s\)-type contaminant proportional to \(r^2\); likewise, ten
Cartesian f functions contain three \(p\)-type contaminants. Removing those
contaminants is a fixed linear transformation (Helgaker, Ch. 6; Schlegel &
Frisch, 1995).

The angular convention is part of the **basis-set definition**, not a free
user switch: Pople sets such as 6-31G* use Cartesian 6d; def2 and
correlation-consistent sets use spherical harmonics. The engine transforms
assembled matrices after the Cartesian integral layer.

Unit-normalised Cartesian d components do not share one radial factor:
\(d_{xx}\) and \(d_{xy}\) differ by \(\sqrt3\). The transformation coefficients
must absorb that ratio so that a unit-normalised d shell maps to a \(5\times5\)
unit spherical overlap.

For an h shell (\(l=5\)), the 21 Cartesian monomials span 11 pure
functions plus lower angular momenta. The real spherical columns run from
\(m=-5\) to \(+5\). The primitive factor common to all Cartesian components
is \((2\alpha/\pi)^{3/4}(4\alpha)^{5/2}\). To compare individually
normalised Cartesian integrals, divide each AO slot by \(\sqrt{S_{ii}}\).
This factor stays constant as the centre moves, so the same conversion
applies to nuclear derivatives. Apply the spherical transformation once
per slot, using coefficients for the chosen normalisation.

For example, the Rys rule for four h functions needs 11 roots. A first
derivative raises the maximum degree in the squared root from 20 to 21,
still within the same rule. With the Gaussian integral headers included,
the following evaluates the rule at a dimensionless Boys argument of 1.

```cpp
#include <atomiverse/cpu/scf/rys_roots.h>

int main()
{
    double roots[11], weights[11];
    ATV::cpu::scf::native::rys_roots(11, 1.0, roots, weights);
    return weights[0] > 0.0 ? 0 : 1;
}
```

```cpp
// def2-SVP is spherical by definition
cpu::scf::RHF rhf{cpu::scf::BasisSet::Def2SVP};
rhf.calc_energy(frame); // H2O: 24 spherical AOs (25 Cartesian)
```

Water RHF/def2-SVP energies agree with PySCF to \(\sim10^{-13}\,\mathrm{Ha}\)
in the spherical convention. The Cartesian 6d energy for the same primitive
set differs by about \(1.2\,\mathrm{mHa}\): that is a **different basis**, not
a numerical error.

## Effective core potentials

Deep core orbitals demand very steep primitives and contribute little to
bonding. An **effective core potential** (ECP) replaces the core by an
operator that acts on the valence electrons: it screens the nucleus and
enforces approximate Pauli orthogonality to the missing core. For heavy
elements the core is also relativistic; fitting a quasi-relativistic atomic
solution into an ECP is usually cheaper than an all-electron relativistic
treatment of the valence problem.

Semi-local ECPs (Kahn, Baybutt, Truhlar) use a local radial potential plus
angular projectors for lower \(\ell\). In the calculation, nuclear charges and
electron counts become **valence** quantities: for iodine with def2-ECP,
\(Z_{\mathrm{val}}=25\) and I₂ has 50 electrons, not 106.

def2-ECP parameters already include scalar relativistic effects. Combining
ECP and explicit x2c on the same atom double-counts those effects; the
engine rejects that combination element-wise.

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::Def2SVP};
rhf.set_ecp("def2-ECP");
rhf.calc_energy(i2_frame); // I2, r = 2.666 Å → E ≈ −593.316 Ha
```

For def2-SVP, select the family explicitly before the solve. Use the
original atomic numbers in the Frame. The solver subtracts the core
electrons once and uses the resulting charges for nuclear repulsion.

```python
import molpy
import numpy as np
from atomiverse.scf import RHF

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([53, 53], dtype=np.uint32))
atoms.insert("mass", np.array([126.90, 126.90]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 2.666]))  # Å
frame["atoms"] = atoms

rhf = RHF("def2-SVP", tol=1e-12, max_iter=200)
rhf.set_ecp("def2-ECP")
rhf.calc_energy(frame)
assert rhf.converged() and rhf.electron_count == 50
print(rhf.energy(), frame.meta["energy"])  # Hartree, eV
```

`rhf.set_ecp("")` restores the basis default. MINIX, def2-mSVP and both
def2-TZVPPD variants select def2-ECP automatically. Atoms without a family entry,
such as hydrogen in AuH, retain all electrons. The orbital basis still
needs data for every element. For open shells, specify spin counts
after core removal and molecular charge. The read-only `electron_count`
is zero before the first solve.

The gradient includes the analytic derivative of the ECP matrix. The
comparisons below test total energies only.

| Quantity | Engine | PySCF |
|---|---:|---:|
| \(E\)(I₂, def2-SVP+ECP) / Ha | −593.31618188 | −593.31618188 |
| \(E\)(AuH, def2-SVP+ECP) / Ha | −135.34256701 | −135.34256701 |

### The modified split-valence basis

[Grimme et al. (2015)](https://doi.org/10.1063/1.4927476) introduced
def2-mSVP for PBEh-3c. Hydrogen has two s shells with modified exponents
and no p shell. B through Ne use refitted [4s, 2p, 1d] contractions.
The other rows follow the def2-SVP family. The Ba row includes an additional
contracted f shell compared with the built-in def2-SVP table. Ce through Lu
have no rows and raise `RuntimeError`.

For example, a PBE calculation on HI keeps 26 electrons after removing
the 28 iodine core electrons. Selecting the basis alone leaves the
functional unchanged and adds neither dispersion nor the geometrical
counterpoise correction of the full PBEh-3c method.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([53, 1], dtype=np.uint32))
atoms.insert("mass", np.array([126.90, 1.008]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 1.609]))  # Å
frame["atoms"] = atoms

mf = atv.scf.RKS("def2-mSVP", "PBE", tol=1e-11, max_iter=200)
mf.set_init_guess("hcore")
mf.set_grid("Fine")
mf.set_convergence(1e-11, residual=1e-8)
result = mf.calc_energy(frame)
assert mf.converged() and mf.electron_count == 26
print(result.energy_ha)
```

## Basis-set superposition error

In a finite basis, monomer A at the dimer geometry can lower its energy by
using basis functions centred on B. That stabilisation is **basis-set
superposition error** (BSSE), not a physical interaction, and it makes raw
interaction energies too negative:

\[
\Delta E_{\mathrm{raw}} = E_{AB}^{AB} - E_A^A - E_B^B.
\]

The Boys–Bernardi counterpoise correction recomputes each monomer in the
**full dimer basis**, placing **ghost** centres (basis functions only; zero
nuclear charge and electron count) on the missing partner:

\[
\Delta E_{\mathrm{CP}} = E_{AB}^{AB} - E_A^{AB} - E_B^{AB}.
\]

The BSSE estimate used here is

\[
\mathrm{bsse}
  = (E_A^{AB}-E_A^A)+(E_B^{AB}-E_B^B).
\]

The magnitude is the superposition error. Three limitations are standard:
small bases often **overcorrect**; site–site recipes for clusters are not
size-consistent with a full-cluster CP; and monomer **deformation** from
isolated to dimer geometry is a separate correction not included in a
fixed-geometry CP.

Set each atom’s `atoms.group_mask` to exactly 1 for A or 2 for B. Supply
atomic numbers from 1 through 118 and coordinates in Å. Both groups must
contain atoms. For two neutral fragments, call `run(frame, rhf)`. The
defaults are `charges=(0, 0)` and `multiplicities=(1, 1)`.

For ions, give the integer fragment charges in (A, B) order. They must sum
to `rhf.charge`. RHF requires two singlets with positive even electron counts
(sum of atomic numbers minus fragment charge for all-electron calculations).
Each monomer keeps its own charge in both bases. The ghost partner supplies
only basis functions.

In this fixed geometry, the fifth atom belongs to hydronium (A). Hydroxide
(B) contains the fourth and sixth atoms.

```python
import atomiverse as atv
import molpy
import numpy as np

xyz = np.array(
    [
        [0.0, 0.0, 0.1173],
        [0.0, 0.7572, -0.4692],
        [0.0, -0.7572, -0.4692],
        [4.0, 0.0, 0.1173],
        [0.95, 0.0, 0.3673],
        [4.0, -0.7572, -0.4692],
    ]
)
frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(30)
atoms = molpy.Block()
for key, column in zip("xyz", xyz.T):
    atoms.insert(key, column.copy())
atoms.insert("atomic_number", np.array([8, 1, 1] * 2, dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008] * 2))
atoms.insert("group_mask", np.array([1, 1, 1, 2, 1, 2], dtype=np.uint64))
frame["atoms"] = atoms
rhf = atv.scf.RHF("STO-3G", charge=0, tol=1e-11, max_iter=200)
rhf.set_convergence(rhf.tol, residual=1e-8)
rhf.set_diis(8, 1)
r = atv.scf.Counterpoise().run(frame, rhf, charges=(1, -1))
print(r.e_int_raw, r.e_int_cp, r.bsse)  # Hartree
```

The read-only result contains `e_dimer`, `e_a`, `e_b`, `e_a_ghost` and
`e_b_ghost` in Hartree, including nuclear repulsion. The five entries of
`iterations` follow this order. The signed `bsse` is normally negative and
retains its sign even at roundoff. Here `e_int_cp = e_int_raw - bsse`
gives approximately −0.15370156 Hartree.
The input Frame stays unchanged. Each leg starts without density history.
The method restores its original charge and `ghost_atoms` even when a leg fails.
Reading `ghost_atoms` gives a copy of the zero-based indices. Call
`set_ghost_atoms` to change them. RHF diagnostics describe the last attempted leg.
Run RHF again on the desired system before requesting populations.
To inspect hydronium in the dimer basis, construct
`a = atv.scf.RHF("STO-3G", charge=1)`, call `a.set_ghost_atoms([3, 5])`
and `a.calc_energy(frame)`, then read `a.mulliken()[0]` for charges in atom order.
Löwdin charges and the MK and CHELPG fits use the nuclear charges from
the Frame, so these Python calls raise `ValueError` for ghost centers.
Löwdin spin populations remain available.

For a six-row C++ dimer Frame in the same order, the group mask is a Frame
column.

```cpp
using namespace ATV;
dimer_frame.block("atoms").insert(cpu::kAtomGroupMask.key,
    cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
for (int i = 0; i < 6; ++i)
    dimer_frame.span(cpu::kAtomGroupMask)[i] = (i < 3 || i == 4) ? 1 : 2;
cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, 0, 1e-11, 200};
rhf.set_convergence(1e-11, 1e-8);
rhf.set_diis(8, 1);
auto r = cpu::scf::Counterpoise{}.run(dimer_frame, rhf, {1, -1});
```

Ghosts with Kohn–Sham methods are not supported. For the water dimer at
HF/6-31G* (Cartesian), \(\Delta E_{\mathrm{CP}}\approx -7.5\,\mathrm{mHa}\)
and \(\mathrm{bsse}\approx -1.5\,\mathrm{mHa}\), in agreement with an
external PySCF reference to \(10^{-6}\,\mathrm{Ha}\).

## Separating the interaction with ALMO

At fixed geometry, how much energy do two molecules gain by polarizing
within their own basis functions? First-generation [ALMO energy
decomposition](https://doi.org/10.1021/jp073685z) answers this question by
constraining the support of each occupied orbital. Use two neutral,
closed-shell fragments with a full-rank all-electron RHF basis. Set
`group_mask` to 1 or 2 on every atom. The groups may be interleaved.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(30)
atoms = molpy.Block()
atoms.insert("atomic_number", np.ones(4, dtype=np.uint32))
atoms.insert("mass", np.full(4, 1.008))
atoms.insert("group_mask", np.array([1, 1, 2, 2], dtype=np.uint64))
atoms.insert("x", np.array([0.0, 0.74, 0.25, 0.25]))
atoms.insert("y", np.array([0.0, 0.0, 0.31, 1.05]))
atoms.insert("z", np.array([0.0, 0.0, 2.11, 2.11]))
frame["atoms"] = atoms

eda = atv.scf.EDA("STO-3G", tol=1e-11, max_iter=200)
r = eda.calc_energy(frame)
print(r.electrostatic, r.pauli, r.polarization, r.charge_transfer)
print(r.frozen_interaction, r.interaction, r.iterations, r.residual)
```

The read-only `atv.scf.EDAResult` reports energies in Hartree, including nuclear repulsion. Starting
at `e0`, the sum of the two isolated energies in their own bases, each
row gives the change from the preceding level.

| Level | Energy change | What changes |
| --- | --- | --- |
| `e_product` | `electrostatic` | Add the classical interactions between the two charge distributions, excluding exchange across fragments. |
| `e_frozen` | `pauli` | Antisymmetrize and normalize the occupied union without relaxing it. |
| `e_block` | `polarization` | Relax each fragment in its own basis with its occupied rank fixed. |
| `e_relaxed` | `charge_transfer` | Release the support constraint and solve the full dimer. |

For occupied columns \(C\) and AO overlap \(S\), the frozen and polarized
densities are \(2C(C^T S C)^{-1}C^T\). Each polarization sweep projects the
local basis off the partner's occupied space for diagonalization, then stores
the coefficients on the original fragment. Both the energy change and the
norm of the allowed orbital gradient (`residual`) must fall below `tol`.
A failed solve raises an exception.

`frozen_interaction` is `e_frozen - e0`. The four changes sum to
`interaction`, computed as `e_relaxed - e0`. Basis sharing contributes to
charge transfer. There is no counterpoise subtraction, geometry deformation,
dispersion fit or correlation term. The calculation leaves the Frame
unchanged and returns no forces.

## Scalar Relativity

### Theory

x2c-1e replaces the one-electron Hamiltonian by a spin-free exact
two-component operator built from \(\{S,T,V,W\}\)
(\(W_{\mu\nu}=\langle\nabla\mu|V|\nabla\nu\rangle\)). Two-electron integrals
stay non-relativistic. **Mutually exclusive with ECP** (double-counting).
Property operators are not picture-change transformed. Analytic nuclear
forces with `set_x2c(true)` use the spin-free x2c-1e core gradient (picture
change of \(h^{\mathrm{X2C}}\)); two-electron integrals stay
non-relativistic.

### Practice

For stretched HCl, select the contracted spin-free X2C-1e Hamiltonian
when constructing RHF. The read-only `rhf.x2c` flag defaults to `False`.

```python
import molpy
import numpy as np
import atomiverse as atv

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([17, 1], dtype=np.uint32))
atoms.insert("mass", np.array([35.45, 1.008]))
atoms.insert("x", np.zeros(2))
atoms.insert("y", np.zeros(2))
atoms.insert("z", np.array([0.0, 1.35]))
frame["atoms"] = atoms

rhf = atv.scf.RHF("6-31G", max_iter=200, x2c=True)
rhf.set_convergence(1e-11, 1e-8)
forces = rhf.calc_forces(frame)
print(rhf.x2c, rhf.converged(), rhf.energy(), forces)
h = atv.scf.RHFHessian(rhf).run(frame)
print(h.shape, h[5, 5])  # (6, 6), H displacement along z with Cl fixed, eV/Å²
```

Use `rhf.calc_energy(frame)` for energy alone. All three calls write the total in eV to
`frame.meta["energy"]` and expose it in Hartree through `rhf.energy()`.
The force array and the `fx`, `fy`, `fz` columns contain the negative energy
gradient in eV/Å. The basis must be all-electron on every center. For
example, def2-TZVPPD on iodine selects an ECP and raises `RuntimeError`.

In C++, set the flag before the calculation.

```cpp
cpu::scf::RHF rhf{cpu::scf::BasisSet::Def2TZVP};
rhf.set_x2c(true);
rhf.calc_energy(ar_frame); // kEnergy [eV]; rhf.energy() [Hartree]
```

### Open-shell X2C

Removing one electron from water leaves nine electrons. For a doublet
with positive spin projection, put five in the alpha channel and four in
the beta channel. The orbitals can relax independently while both spins
see the same scalar core. The read-only `uhf.x2c` flag defaults to `False`.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.cube(20.0)
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([16.0, 1.008, 1.008]))
atoms.insert("x", np.array([0.05, 0.03, -0.06]))
atoms.insert("y", np.array([0.02, 0.80, -0.72]))
atoms.insert("z", np.array([0.11, -0.47, -0.51]))
frame["atoms"] = atoms

uhf = atv.scf.UHF("6-31G*", 5, 4, charge=1, max_iter=200, x2c=True)
uhf.set_init_guess("minao")
uhf.set_damping(0.0)
uhf.set_diis(8, 1)
uhf.set_convergence(1e-11, residual=1e-8)
forces = uhf.calc_forces(frame)
print(uhf.x2c, uhf.converged(), uhf.energy(), forces)
```

The total energy is about −75.667313 Ha. For energy alone, read
`uhf.calc_energy(frame).energy_ha`. With electronic units the Frame stores
the total in eV and the force components in eV/Å. This calculation uses
point nuclei and the contracted Cartesian 6-31G* basis throughout.
It omits spin–orbit coupling and leaves property operators unchanged.

### Nuclear forces

For RHF and UHF, `calc_forces(Frame&)` after `set_x2c(true)` runs the SCF and
uses \(\mathrm{Tr}[P\,dh^{\mathrm{X2C}}]\) for the core derivative.
In UHF, \(P=P_\alpha+P_\beta\). Exchange and the overlap Pulay term
include contributions from each spin separately. Two-electron integrals
stay non-relativistic. The call returns `GradientResult`
(`forces` [eV/Å], `energy` [eV]) and writes the same numbers onto the
Frame (`kAtom_fx/fy/fz`, `kEnergy`). `energy()` remains Hartree.
For closed shells, `Hessian<RHF>::run` differentiates this same contracted
core twice. Nuclear CPHF supplies the orbital relaxation, including the
first derivative of the decoupling transformation. The returned matrix is
the curvature of the total energy, including nuclear repulsion, in atom-major
xyz order without mass weighting. The method requires an all-electron basis,
occupied and virtual orbitals, and no density fitting. Spin-orbit coupling
and two-electron picture change are excluded. `Hessian<UHF>::run` rejects X2C.

```cpp
cpu::Frame frame(2);
frame.span(kAtom_x)[0] = 0;
frame.span(kAtom_y)[0] = 0;
frame.span(kAtom_z)[0] = 0;
frame.span(kAtom_x)[1] = 0;
frame.span(kAtom_y)[1] = 0;
frame.span(kAtom_z)[1] = 0.74;
frame.span(kAtom_atomic_number)[0] = 1;
frame.span(kAtom_atomic_number)[1] = 1;
frame.box = cpu::Box::cubic(30.0);

cpu::scf::RHF rhf{cpu::scf::BasisSet::STO3G, /*charge=*/0, /*tol=*/1e-12};
rhf.set_x2c(true);
cpu::scf::GradientResult g = rhf.calc_forces(frame); // kAtom_fx/fy/fz [eV/Å]
// frame.meta.get(kEnergy) [eV]; rhf.energy() [Hartree]; g.energy [eV]
```

### Results

| System | Quantity | PySCF `x2c1e` (`xuncontract=False`) | Tol. |
|---|---|---:|---|
| Ar def2-TZVP | \(E_{\mathrm{x2c}}\) / Ha | −528.64422317 | \(10^{-5}\) |
| Ar def2-TZVP | \(E_{\mathrm{x2c}}-E_{\mathrm{nr}}\) / Ha | −1.84146 | sign + 5% |

Inputs and commands are in this [record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/relativistic).

## Interpreting basis convergence

At fixed geometry and Hamiltonian, a fully minimized RHF energy cannot
increase through nested basis spaces. Arbitrary basis families need not
be nested, and decreasing increments are not guaranteed. The
water values below illustrate one comparison, not a universal
convergence law:

```text
STO-3G       n_ao= 7   E ≈ -74.96 Ha     (crude; minimal window)
6-31G        n_ao=13   E ≈ -75.98 Ha     (split valence: big gain)
6-31G*       n_ao=19   E ≈ -76.01 Ha     (d-polarization on O)
def2-SVP     n_ao=24   E ≈ -76.02 Ha     (polarized double-ζ)
```

(Exact values depend on the geometry; the *pattern* — a large STO-3G→6-31G
step, then small polarization and def2-SVP corrections — is the lesson.) The
STO-3G energy is roughly a Hartree above the near-complete-basis limit, which
is why STO-3G is useful for teaching and small implementation checks, but
does not establish quantitative convergence for a research calculation.
A def2-SVP result can still have appreciable basis error. Larger-basis
checks are needed to distinguish that error from the missing HF correlation
discussed in [Electron Correlation](ch07-correlation.md).

The right way to read this table is by **numerical class**: the energy
*difference between two bases at the same geometry* is a
physical-approximation quantity (it measures basis incompleteness), whereas
"is the def2-SVP number itself correct?" is a separate,
numerical-tolerance question answered against a reference at that same basis
— which is exactly what the validation does.

## Matched-basis validation

Basis-set convergence and code correctness are two different things, and
Atomiverse keeps them separate. Correctness is pinned by comparing the
Atomiverse energy at a given basis against a genuine PySCF run *at the same
basis and geometry*, to tight numerical tolerance (RHF energy vs PySCF
**1e-7 Ha**). The reference numbers in the unit tests are stored there, so the
tests run without PySCF.

That separation is what lets the convergence table above mean something: each
row is checked to be the *right* energy for its basis, so the
*differences* between rows genuinely measure basis incompleteness and not a
bug that happens to cancel.

The production recommendation follows directly: construct the method with `BasisSet::Def2SVP` for real closed-shell work (`BasisSet::Pople631G` for
quick tests), knowing STO-3G exists for pedagogy and fast checks, and
def2-TZVP or def2-TZVPPD for pushing toward the basis-set limit.

## Reference provenance

The basis tables are checked row by row in
[`tests/cpu/scf/basis_data/`](https://github.com/MolCrafts/Atomiverse/tree/dev/tests/cpu/scf/basis_data).
The comparison of RHF energies with PySCF at the same basis is kept as a
[record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/scf/rhf). Use the sweep
recipe above for a convergence study.

## Further reading on effective Hamiltonians

Peng & Reiher, *Theor. Chem. Acc.* **131**, 1081 (2012), provides the
scalar-relativistic reference.
This is a choice of electronic Hamiltonian, distinct from solvent response.

## Questions for reflection

Why can a diffuse basis improve an anion yet make the overlap matrix harder to invert? Why does convergence of total energy not establish convergence of a small binding energy?
