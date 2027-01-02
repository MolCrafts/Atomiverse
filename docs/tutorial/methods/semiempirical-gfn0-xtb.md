# GFN0-xTB

GFN0-xTB (Pracht, Caldeweyher, Ehlert, Grimme, ChemRxiv 2019) is the
non-self-consistent member of the GFN-xTB family: one electronegativity
equilibration (EEQ) solve and one extended-Hückel solution of a CN- and
charge-shifted Hamiltonian, plus classical repulsion, two-body D4(BJ) and a
polar-bond short-range correction. It is **not** SCC-DFTB and not a DFTB3
successor.

## Energy, charges and forces in Python

Use `atv.semiempirical.GFN0(charge=0, multiplicity=1)` for isolated H/B/C/N/O/F/Si/P/S/Cl/Br/I
molecules. Set the net molecular charge in elementary charges and the spin
multiplicity \(M=2S+1\) at construction. The default singlet requires an even
number of valence electrons. For a radical with one unpaired electron,
choose a doublet explicitly.

This example evaluates distorted water with coordinates in Å.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("x", np.array([0.0, 0.96, -0.24]))
atoms.insert("y", np.array([0.0, 0.0, 0.93]))
atoms.insert("z", np.zeros(3))
frame["atoms"] = atoms

device = "cuda"
method = atv.semiempirical.GFN0(device=device, with_forces=True)
driver = atv.Evaluate(device=device, units="metal").set_evaluator(method)
driver.set_neighbor(atv.neighbor.NeighborList(22.0, 0.3))  # cutoff and skin in Å
driver.run(frame)
print(frame.meta["energy"])  # eV
print(frame["atoms"]["charge"])  # e
print(np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")]))  # eV/Å
```

Use the same device for the driver and the method. Set `device = "cpu"`
to run the example on a processor. See the [GFN0 roadmap row](../../roadmap/semiempirical.md#3-extended-tight-binding-xtb)
for the available elements and occupations. The CUDA charge solve uses
every pair in the molecule. Set the neighbor cutoff above the largest
distance between unwrapped atoms, including after a change of geometry.

For a CPU driver such as `Evaluate` or `Hessian`, register a neighbor list
before the first run. GFN0 requests a full list with a cutoff of at least
40 Bohr (about 21.17 Å). Give the cutoff and skin in the driver's length
unit. At exactly 40 Bohr, use a positive skin so that the list includes
pairs at the endpoint. A large skin cannot compensate for a short cutoff.

EEQ couples each atom to every other atom, even beyond 40 Bohr.
Choose a cutoff larger than the greatest separation in the molecule over
the run. For example, two fragments spanning 25 Å need more than the
22 Å used for water above. If a row misses a partner, increase the cutoff
and rebuild the driver. Standalone calls and private QM models prepare
complete lists automatically.

Change the coordinates and call `driver.run(frame)` again to reuse the
method. Every call replaces the atom charges with the EEQ charges used in
the Hamiltonian. D4 uses separate internal charges. Without a driver,
`method.calc_energy(frame)` writes energy and charges only, and
`method.calc_forces(frame)` also writes the forces and returns them as an
`(N, 3)` array. `method.last_energy()` returns the most recent total energy
in the Frame's energy unit. `method.last_charges()` returns a copy of the
EEQ charges in elementary charges, in Frame order.

### Integer open shells

To evaluate the water radical cation on the same Frame, use

```python
ion = atv.semiempirical.GFN0(charge=1, multiplicity=2)
forces = ion.calc_forces(frame)
print(frame.meta["energy"], frame["atoms"]["charge"].sum())
```

At 0 K, \(N\) valence electrons and \(u=M-1\) unpaired electrons fill
\(b=(N-u)/2\) orbitals twice and the next \(u\) once on a shared spectrum.
The method requires \(N>0\), \(0\le u\le N\), an integer \(b\) and room
for \(a=b+u\) occupied orbitals. At fixed geometry and charge, the EEQ
charges are independent of spin.

The band energy is \(\sum_i f_i\varepsilon_i\). For fixed occupations
\(f_i\), its derivative is \(\mathrm{Tr}(P\,dH)-\mathrm{Tr}(W\,dS)\)
with \(P=C\,\mathrm{diag}(f)C^\top\) and
\(W=C\,\mathrm{diag}(f\varepsilon)C^\top\). Two symmetric updates
accumulate the paired and singly occupied contributions to the lower
triangle of \(P\). A single product forms \(W\). Both contractions cost
\(O(m^2a)\) for \(m\) basis functions and reuse the Hamiltonian and
overlap storage after diagonalization.

### Fractional occupations

On a molecule with a small orbital gap, set the electronic temperature in
kelvin to distribute electrons across nearby levels. It defaults to 0 K.
The integer filling above applies through 0.1 K.

```python
warm = atv.semiempirical.GFN0(electronic_temperature=4000)
forces = warm.calc_forces(frame)  # eV/Å for the metal Frame above
print(warm.last_energy(), warm.last_internal_energy())  # eV
print(warm.last_entropy())  # in units of k_B
print(warm.last_occupations(), warm.last_electron_count())  # e
```

Above 0.1 K each spin population has a Fermi level chosen to keep its
electron count fixed. The occupations include both spins and run from
the lowest to the highest energy orbital. The EEQ charges at fixed
geometry and net charge are independent of temperature.

The Frame energy is the Helmholtz free energy \(F=U-TS\).
Here \(U\) uses the fractional occupations in the band sum. For a spin
orbital with occupation \(p\), the contribution to \(S/k_\mathrm{B}\)
is \(-p\ln p-(1-p)\ln(1-p)\). The occupation changes in the band sum
cancel the derivative of \(TS\) at fixed temperature and spin counts.
The forces are therefore \(-\nabla F\) with the fractional occupations
in both \(P\) and \(W\).

### Orbital energies and HOMO-LUMO gap

Read the spatial levels and their spin-summed occupations together after
an energy or force evaluation. For the warm molecule above, use

```python
levels = warm.last_orbital_energies()  # eV
occupations = warm.last_occupations()  # electrons per orbital
gap = warm.last_homo_lumo_gap()  # eV
```

The levels are in ascending order and include all unoccupied orbitals.
Both arrays are independent copies. Levels and gaps stay in eV for every
Frame unit style.

The integer alpha electron count \(a\) fixes the frontier even at finite
temperature. The gap is `levels[a] - levels[a - 1]` in Python. For a
doublet this measures the spacing from the singly occupied orbital to
the next level at integer filling. If all levels contain an alpha electron
at integer filling, the gap is NaN. Before the first calculation and after
a failed evaluation, both arrays are empty and the gap is NaN.

### Phosphine sulfide

Phosphorus contributes five valence electrons and sulfur contributes six.
Neutral \(\mathrm{H_3PS}\) has fourteen, so the default singlet occupies
seven orbitals twice. Removing an electron gives the doublet below.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([15, 16, 1, 1, 1], dtype=np.uint32))
atoms.insert("x", np.array([0.0, 0.12, 1.31, -0.62, -0.71]))
atoms.insert("y", np.array([0.0, -0.08, 0.03, 1.18, -1.11]))
atoms.insert("z", np.array([0.0, 1.94, -0.53, -0.44, -0.48]))
frame["atoms"] = atoms

neutral = atv.semiempirical.GFN0()
print(neutral.calc_energy(frame).energy_ha)  # Hartree
ion = atv.semiempirical.GFN0(charge=1, multiplicity=2)
print(ion.calc_forces(frame))  # eV/Å
print(frame.meta["energy"], frame["atoms"]["charge"])  # eV and e
```

### Chlorofluoromethane cation

Fluorine and chlorine each contribute seven valence electrons. Fluorine
uses a 2s shell with four Gaussian primitives and a 2p shell with three.
Chlorine also has a [3d shell](#real-d-orbitals). The C–F bond contributes
to the polar-bond short-range correction. The C–Cl bond is outside its
element range.

Removing one electron from neutral \(\mathrm{CH_2FCl}\) leaves 19 valence
electrons. Set the charge to +1 e and the multiplicity to 2 for the doublet.
The coordinates below are in Å. The default temperature is 0 K.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([6, 17, 9, 1, 1], dtype=np.uint32))
atoms.insert("x", np.array([0.0, 0.08, 1.36, -0.50, -0.57]))
atoms.insert("y", np.array([0.0, -0.06, 0.09, 0.91, -0.84]))
atoms.insert("z", np.array([0.0, 1.83, -0.47, -0.33, -0.42]))
frame["atoms"] = atoms

ion = atv.semiempirical.GFN0(charge=1, multiplicity=2)
forces = ion.calc_forces(frame)
print(frame.meta["energy"])  # eV
print(frame["atoms"]["charge"].sum())  # +1 e
print(forces)  # eV/Å, in the order C, Cl, F, H, H
```

### Methyl bromide and methyl iodide

For an isolated methyl halide, use atomic number 35 for Br or 53 for I.
Both molecules have 14 valence electrons and 19 orbitals. You can reuse
the evaluator at fixed geometry to compare the two substitutions.
The coordinates below are in Å.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([6, 35, 1, 1, 1], dtype=np.uint32))
atoms.insert("x", np.array([0.0, 0.08, 1.03, -0.50, -0.57]))
atoms.insert("y", np.array([0.0, -0.06, 0.06, 0.91, -0.84]))
atoms.insert("z", np.array([0.0, 1.83, -0.37, -0.33, -0.42]))
frame["atoms"] = atoms

method = atv.semiempirical.GFN0(electronic_temperature=300)  # K
for z in (35, 53):
    frame["atoms"]["atomic_number"] = np.array([6, z, 1, 1, 1], dtype=np.uint32)
    forces = method.calc_forces(frame)
    print("Z", z, "orbitals", len(method.last_occupations()))
    print("Helmholtz free energy (eV)", frame.meta["energy"])
    print("Hamiltonian EEQ charges (e)", frame["atoms"]["charge"])
    print("Forces (eV/Å)", forces)
```

## C++ entry points

The concrete method is `cpu::semiempirical::GFN0{charge, multiplicity, electronic_temperature}`
(defaults 0 e, 1 and 0 K). Call `calc_energy(frame)` or `calc_forces(frame)`, or mount it on
`cpu::Evaluate` at `evaluate::Phase::evaluate`, and on
`cpu::vib::Hessian` at `vib::Phase::force` for the finite-difference Hessian.
Energies land on `kEnergy` [eV], forces on `kAtom_f*` [eV/Å]. The sections
below cover CPU analytic forces and the FD Hessian on off-equilibrium water. See also [Ch. 17 Semiempirical AM1](../ch17-semiempirical-am1.md)
(SE product surface; GFN-xTB is a sibling family) and
[Ch. 14 Vibrations](../ch14-vibrations.md) (`cpu::vib::Hessian` FD driver).

Mount `cuda::semiempirical::GFN0{charge}` on `cuda::Evaluate` and register
a `cuda::NeighborList` spanning the whole molecule. Both standalone calls
and the driver publish the Hamiltonian charges in `kAtom_charge` [e].

The [reference record](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/gfn0-xtb)
holds the comparisons with xtb. It also covers the methanol energy
(−7.597234498685 Eh, within \(10^{-3}\) eV), which includes the SRB term.

## Method

**GFN0-xTB energy** (Pracht et al., ChemRxiv 2019,
DOI 10.26434/chemrxiv.8326202.v1) — non-SCC, one extended-Hückel solution:

\[
E = E_{\mathrm{H0}} + E_{\mathrm{rep}} + E_{\mathrm{IES}} + E_{\mathrm{D4}} + E_{\mathrm{SRB}}.
\]

| Term | Role |
| ---- | ---- |
| \(E_{\mathrm{H0}}\) | Occupied eigenvalues of a CN- and \(q\)-shifted extended-Hückel \(H\), \(S\) from STO-\(n\)G |
| \(E_{\mathrm{rep}}\) | Classical pair repulsion \(Z^{\mathrm{eff}}_A Z^{\mathrm{eff}}_B\,e^{-\alpha r^{3/2}}/r\) |
| \(E_{\mathrm{IES}}\) | Electronegativity-equilibration (EEQ) electrostatics with Gaussian-smeared Coulomb |
| \(E_{\mathrm{D4}}\) | Two-body DFT-D4(BJ); \(s_6=1\), \(s_8=2.85\), \(a_1=0.80\), \(a_2=4.60\), \(s_9=0\) |
| \(E_{\mathrm{SRB}}\) | Polar heteronuclear short-range bond correction; **both** atoms must have \(Z\in[5,9]\) |

Parameter path: static tables → erf coordination numbers → EEQ charges →
shifted atomic levels \(\varepsilon_{A\ell}\) → \(H/S\) → generalized eigen →
band energy + classical terms, with static element tables in
`basis_data/gfn0_tables.h`.
Unsupported \(Z\) throws.

For nearly neutral sites, cancellation in the constrained EEQ solve can
hide significant digits. One refinement solves \(J\,\delta q=x-Jq\)
with the same LU factors. A compensated sum keeps the small residual.

For a closed shell on CUDA, only the occupied subspace is needed. With
\(S=LL^T\) and \(F=L^{-1}HL^{-T}\), CUDA forms its projector \(X\) by
trace-correcting purification (Niklasson, Phys. Rev. B **66**, 155115, 2002).
Starting from \((I-F/\|F\|_1)/2\), it squares \(X\) to lower the trace or
uses \(2X-X^2\) to raise it. Near the target the two steps alternate.
After 36 steps the device checks that the trace differs from the
occupied count by at most \(10^{-10}\) and every entry of \(X^2-X\)
is within \(2\times10^{-14}\) of zero. If either check fails, the device
diagonalizes \(F\) and forms \(X\) from the lowest occupied orbitals.
The band energy is \(2\,\mathrm{tr}(FX)\). Transforming \(2X\) and \(2FX\)
back to the original basis gives the two density matrices for the forces.

This direct projector preserves weak couplings, for example between a
water molecule and a distant molecule just outside its plane. On the CPU,
which also reports the orbital spectrum, a nearly isolated orbital \(i\)
can instead use the off-site part of \(HC=SC\varepsilon\),

\[
(\varepsilon_m-H_{ii})C_{im} =
\sum_{j\ne i}(H_{ij}-\varepsilon_m S_{ij}) C_{jm}.
\]

For a closed shell with a gap, subtracting the on-site occupation times
\(SCC^T=I\) leaves off-diagonal densities unchanged. Only levels across
the gap then require division by \(\varepsilon_m-H_{ii}\). This avoids
taking small force components from the difference of large orbital terms.

**Coordination number** (Pyykkö radii, \(k_{\mathrm{CN}}=7.5\), cut at
\(\mathrm{CN}_{\max}=8\)):

\[
\mathrm{CN}_A^{\mathrm{raw}}
  = \sum_{B}\tfrac12\bigl(1+\mathrm{erf}[-k_{\mathrm{CN}}(r_{AB}-r_0)/r_0]\bigr),\quad
r_0=\tfrac43(R_A^{\mathrm{cov}}+R_B^{\mathrm{cov}}),
\]

then \(\mathrm{CN}_A=\ln(1+e^{\mathrm{CN}_{\max}})-\ln(1+e^{\mathrm{CN}_{\max}-\mathrm{CN}^{\mathrm{raw}}_A})\).

The full list supplies candidates. Each distinct pair contributes once to
both atoms, using their continuous molecular positions, even when a cell
face separates them or several images appear. In Bohr, the count includes
\(10^{-12}\le r^2\le1600\), repulsion includes \(10^{-6}\le r^2\le1600\),
and the polar-bond term uses \(r^2\le200\). The dense EEQ matrix and its
force response use every listed molecular pair. Hamiltonian and overlap
assembly and their derivatives use the same pairs and apply the same
Gaussian exponent screen. D4 computes separate
charges and coordination numbers and includes dispersion out to 60 Bohr.

For forces, write \(s_i=\mathrm{CN}_i^{\mathrm{raw}}\) and
\(b_i=1/(1+e^{s_i-8})\). The adjoint of the bordered EEQ system
\(Jz=x\) solves \(J^\top\lambda=(\partial E_{\mathrm{H0}}/\partial q,0)\).
For each pair \(i,j\), the coefficient of \(dJ_{ij}\) in the total derivative is
\(q_i q_j-\lambda_i q_j-\lambda_j q_i\). This includes both symmetric entries.
Since \(J\,dz=dx-dJ\,z\), the band and electrostatic responses to \(dx\)
combine into \((\lambda-q)^\top dx\) on the atomic rows. The weight for
each raw count is

\[
w_i=b_i\left[\frac{\partial E_{\mathrm{H0}}}{\partial\mathrm{CN}_i}
+\frac{\partial E_{\mathrm{SRB}}}{\partial\mathrm{CN}_i}
+(\lambda_i-q_i)\frac{\partial x_i}{\partial\mathrm{CN}_i}\right].
\]

For \(t=7.5(r-r_0)/r_0\), a second pass adds
\(-(w_i+w_j)7.5e^{-t^2}(\mathbf R_i-\mathbf R_j)/(\sqrt{\pi}\,r_0r)\)
to the gradient of atom \(i\) and the opposite to atom \(j\).
This contraction takes linear work in the number of atoms and list
entries and stores one weight per atom. Energy-only calls omit it.

**Shell self-energy** (feeds the EHT diagonal):

\[
\varepsilon_{A\ell}
  = \varepsilon^0_{A\ell}
  - k_{\mathrm{CN},\ell}\,\mathrm{CN}_A
  - k_{q,\ell}\,q_A
  - k_{q,\mathrm{atom}}\,q_A^2.
\]

### Boron

Boron contributes three valence electrons in one 2s and three 2p orbitals.
For example, neutral BH₃ has six electrons in ten orbitals. A B–F bond
also activates the short-range correction because both atoms lie in the
second period and have different atomic numbers.

### Real d orbitals

Si, P, S and Cl use 3s, 3p and 3d shells. Br uses 4s, 4p and 4d, and I uses
5s, 5p and 5d. Each s, p and d shell has four, three and four Gaussian
primitives, respectively. They span nine orbitals per atom.
The d shell enters the valence coupling even though its reference
population is zero. Relative to a normalized Cartesian square, the
five angular factors are

\[
\frac{\sqrt3}{2}(x^2-y^2),\quad \frac{x^2+y^2-2z^2}{2},\quad
\sqrt3\,xy,\quad\sqrt3\,xz,\quad\sqrt3\,yz .
\]

For a primitive pair with exponents \(\alpha,\beta\), let
\(v=1/[2(\alpha+\beta)]\). At the Gaussian product centre, the angular
part of the overlap of two such harmonics \(f,g\) is
\(fg+v\nabla f\cdot\nabla g+(v^2/2)\nabla^2 f:\nabla^2 g\),
where the colon contracts two Hessians. Tracelessness removes the
isotropic square. Contracting the three radial moments and their
slopes once per shell pair gives both overlap and analytic derivatives
in work proportional to the sum of primitive pairs and orbital pairs.

## Common setup

Both sections use the same isolated, **off-equilibrium** water (so
\(|F|\neq 0\)), closed shell, `charge = 0` (even valence-electron count), in a
cubic 20 Å cell. xtb accuracy is `--acc 1.0` (its default). Water has
**no SRB** term (H is outside \(Z\in[5,9]\)).

| Atom | \(Z\) | \(x\) [Å] | \(y\) [Å] | \(z\) [Å] |
| ---- | ----: | ----: | ----: | ----: |
| O | 8 | 0.00 | 0.00 | 0.00 |
| H1 | 1 | 0.96 | 0.00 | 0.00 |
| H2 | 1 | −0.24 | 0.93 | 0.00 |

Units: \(E\) [eV] on
`kEnergy`; \(\mathbf{R}\) [Å]; \(\mathbf{F}\) [eV/Å].
Conversion: \(a_0=0.52917721092\) Å;
\(1\,\mathrm{Ha}=27.211386245988\) eV.

```cpp
using namespace ATV;
cpu::Frame frame(3);
frame.box = cpu::Box::cubic(20.0);
for (int i = 0; i < 3; ++i) {
    frame.span(kAtom_tag)[i] = i + 1;
    frame.span(kAtom_atomic_number)[i] = i == 0 ? 8 : 1;
    frame.span(kAtom_mass)[i] = i == 0 ? 15.999 : 1.008;
}
frame.span(kAtom_x)[1] = 0.96;
frame.span(kAtom_x)[2] = -0.24;
frame.span(kAtom_y)[2] = 0.93;
```

Build with `ATV_BUILD_SEMIEMPIRICAL`, `ATV_BUILD_EVALUATE` for `cpu::Evaluate`
and `ATV_BUILD_VIB` for the Hessian.

## Oracle

The [xTB 6.8.0 water pin](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/tb_oracle/inputs/xtb/h2o_gfn0_offeq_grad/xtb-6.8.0.pin)
gives −4.366816418333 Eh, an oxygen charge of −0.70179664 e and an
oxygen force of +0.01787203357 eV/Å along x. The
[formamide pin](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/tb_oracle/inputs/xtb/formamide_gfn0_offeq_grad/xtb-6.8.0.pin)
includes a nonzero short-range correction of −0.024625101177 Eh.

The earlier reference is **xtb 6.7.1** (`OMP_NUM_THREADS=1`). It prints
TOTAL ENERGY **−4.366816412151 Eh** for the water geometry.

```text
oracle: xtb
oracle_version: 6.7.1
```

## Limitations

- **H/B/C/N/O/F/Si/P/S/Cl/Br/I tables only.** Other atomic numbers raise an error. See the
  [roadmap](../../roadmap/semiempirical.md#3-extended-tight-binding-xtb) for backend coverage.
- **Restricted orbitals.** Both spins see the same Hamiltonian.
- **Water has no SRB**, so the forces and the Hessian below do not test it.
- **No PBC / solvent (ALPB/GBSA, CPCM-X) / sTDA.** GFN-FF is a
  classical force field and outside this method.

Sibling methods: GFN1 forces are [`gfn1-xtb-forces`](semiempirical-gfn1-xtb.md#gfn1-xtb-forces),
GFN2 forces [`gfn2-xtb-forces`](semiempirical-gfn2-xtb.md#gfn2-xtb-forces), AES-in-Fock
[`gfn2-aes-fock`](semiempirical-gfn2-xtb.md#gfn2-aes-fock), GFN1/2 Hessian
[`gfn-xtb-analytic-hessian`](semiempirical-gfn2-xtb.md#gfn-xtb-analytic-hessian).
IPEA energy / \(G\) / FD Hessian / VIP/VEA are [`ipea-xtb-small`](semiempirical-ipea-xtb.md#ipea-xtb-small) /
[`ipea-xtb-forces`](semiempirical-ipea-xtb.md#ipea-xtb-forces) /
[`ipea-xtb-analytic-hessian`](semiempirical-ipea-xtb.md#ipea-xtb-analytic-hessian) /
[`ipea-xtb-vip`](semiempirical-ipea-xtb.md#ipea-xtb-vip).

## References

- P. Pracht, E. Caldeweyher, S. Ehlert, S. Grimme, ChemRxiv (2019),
  DOI 10.26434/chemrxiv.8326202.v1
- C. Bannwarth et al., *WIREs Comput. Mol. Sci.* **11**, e01493 (2021) (xtb)
- xtb inputs and outputs: [`tools/tb_oracle/inputs/xtb`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/tb_oracle/inputs/xtb)

## gfn0-xtb-forces — analytic nuclear forces, off-eq H₂O {#gfn0-xtb-forces}

### Summary

Closed-form nuclear gradient of GFN0-xTB on off-equilibrium water. After one
EEQ solve and one extended-Hückel solution, forces are
\(\mathbf{F}=-\nabla E\) at that density — Hellmann–Feynman + Pulay on
\(\partial S\), EEQ/CN chains through the self-energy, pair-repulsion,
two-body D4(BJ), and the polar-bond short-range correction (SRB is identically
zero on H₂O) — written to `frame.span(kAtom_f*)` in eV/Å. This is the quantity
of xtb `--gfn 0 --grad`, **not** a \(6N\) energy finite-difference.

### Ionic forces

xtb prints \(\nabla E\) [Eh/\(a_0\)]; Atomiverse stores
\(\mathbf{F}=-\nabla E\) [eV/Å]:

\[
\mathbf{F}_A = -\frac{\partial E}{\partial\mathbf{R}_A}
=
\mathbf{F}_A^{\mathrm{H0}}
+ \mathbf{F}_A^{\mathrm{IES}}
+ \mathbf{F}_A^{\mathrm{rep}}
+ \mathbf{F}_A^{\mathrm{D4}}
+ \mathbf{F}_A^{\mathrm{SRB}},
\]

with pairwise accumulation (antisymmetrized bond contributions) plus CN/\(q\)
chains:

| Term | Contraction (schematic) |
| ---- | ----------------------- |
| Electronic \(H_0\) + Pulay | \(2\,\mathrm{Tr}\!\bigl((P\odot H_0-W)\,\partial S/\partial R\bigr)\) plus shell-polynomial \(\partial\Pi/\partial R\); \(W=\sum_i n_i\varepsilon_i\,c_ic_i^\top\) |
| Self-energy chain | \(\sum_A (\partial E_{\mathrm{H0}}/\partial\varepsilon_A)\,(\partial\varepsilon_A/\partial\mathrm{CN}_A\,\partial\mathrm{CN}_A/\partial R + \partial\varepsilon_A/\partial q_A\,\partial q_A/\partial R)\) |
| EEQ / IES | \(\partial(q^\top J q/2 - q^\top x)/\partial R\) from \(\partial J/\partial R\) and \(\partial\chi/\partial\mathrm{CN}\) |
| Repulsive | \(\partial E_{\mathrm{rep}}/\partial R\) of the \(e^{-\alpha r^{3/2}}/r\) pair |
| D4 | Analytic two-body D4(BJ) forces (`cpu::scf::dftd4`) |
| SRB | Pair \(e^{-\mathrm{pre}\,(r-r_0(\mathrm{CN}))^2}\) plus \(\partial r_0/\partial\mathrm{CN}\) |

### Implementation

```cpp
cpu::semiempirical::GFN0 gfn0;       // charge 0
cpu::Evaluate eval;
eval.set_units("metal");  // Å, eV
eval.set_neighbor(cpu::NeighborList<>{22., 0.3});  // Å
eval.on(evaluate::Phase::evaluate).add_ref(gfn0);
eval.build();
eval.run(frame);
// Energy: frame.meta.get(kEnergy) [eV]; forces: kAtom_fx / fy / fz [eV/Å]
```

| Path | Role |
| ---- | ---- |
| `gfn0.h` | Public `GFN0` (`charge`, `multiplicity`, `electronic_temperature`) |
| `basis_data/gfn0_tables.h` | Static GFN0 element rows + global scales |
| `src/cpu/semiempirical/gfn0.cpp` | EEQ, extended Hückel matrices and analytic derivatives |
| `src/cpu/semiempirical/gfn0_elements.cpp` | Element contractions and shell levels |
| `src/cpu/semiempirical/gfn0_neighbors.cpp` | Molecular rows, coordination, repulsion, D4 and short-range bonds |
| `src/cpu/semiempirical/gfn0_orbitals.cpp` | Orbital spectrum, occupations, entropy and density matrices |

### Validation (xtb)

Command: `xtb mol.xyz --gfn 0 --chrg 0 --uhf 0 --acc 1.0 --grad`
(`OMP_NUM_THREADS=1`). Conversion
\(F=-\nabla E\times(27.211386245988\,\mathrm{eV/Eh})/0.52917726\,\mathrm{Å}\).

**xtb \(\nabla E\) [Eh/\(a_0\)]**:

| Atom | \(\partial E/\partial x\) | \(\partial E/\partial y\) | \(\partial E/\partial z\) |
| ---- | ------------------------: | ------------------------: | ------------------------: |
| O | −3.4755123224283×10⁻⁴ | −9.4449534348479×10⁻⁴ | ~0 |
| H1 | −3.8500960780473×10⁻³ | +3.4420757341719×10⁻³ | ~0 |
| H2 | +4.1976473102901×10⁻³ | −2.4975803906871×10⁻³ | ~0 |

xtb also printed \(\|\nabla E\|=0.007179285426\) Eh/\(a_0\).

| Quantity | xtb 6.7.1 | Difference of Atomiverse |
| -------- | --------: | -----------------------: |
| \(E\) | **−4.366816412151 Eh** | \(1.7\times10^{-7}\) eV |
| \(F_{O,x}\) | **+0.017871801258 eV/Å** | \(2\times10^{-7}\) eV/Å |
| \(F_{H1,y}\) | **−0.176998634239 eV/Å** | \(6\times10^{-8}\) eV/Å |

The analytic forces agree with central differences of the energy
(\(h=10^{-4}\) Å) within \(6.5\times10^{-7}\) eV/Å.

### Performance

The analytic path is one EEQ + one diagonalization; a \(6N\) FD would need 18
energy solves. On this molecule with one thread xtb takes about 0.007 s and
Atomiverse \(6.45\times10^{-4}\) s.

## gfn0-xtb-analytic-hessian — FD Hessian, off-eq H₂O vs xtb `--hess` {#gfn0-xtb-analytic-hessian}

### Summary

Nuclear Hessian of GFN0-xTB on the same off-equilibrium water, assembled as a
**\(6N\) central finite difference of the analytic gradient**
(\(h=10^{-3}\) Å) through `cpu::vib::Hessian` with
`cpu::semiempirical::GFN0` on `vib::Phase::force`.
This is the scheme of xtb `--gfn 0 --hess` (analytic \(G\),
numerical \(H\); xtb step \(0.005\,a_0\)), **not** a closed-form
\(\partial^2 E/\partial R_i\partial R_j\) kernel. After mass-weighting
(IUPAC-2013 from \(Z\)) and TR projection the three vibrational wavenumbers
are written on `HessianResult::frequencies` [cm⁻¹]; the Cartesian matrix is
`HessianResult::hessian` [eV/Å²].

### Method

Central FD of the analytic forces of [`gfn0-xtb-forces`](#gfn0-xtb-forces),
then symmetrized. With \(g=-F\) and \(h=10^{-3}\) Å
(`cpu::vib::kHessianStepAngstrom`):

\[
H_{ij}
  \approx
  \frac{g_i(+h\,e_j)-g_i(-h\,e_j)}{2h},
  \qquad
  H\leftarrow\tfrac12(H+H^\top).
\]

For \(N=3\) this is a fixed **\(6N=18\)** force budget plus one finalize
pass (restore \(R_0\), mass-weight, TR-project, diagonalize). Each displacement
starts with the reference image flags. The projection uses the continuous
molecule, even when the neighbor list wraps an atom across a face. The driver
is `cpu::vib::Hessian` (`Driver<vib::Phase>`); stages
`setup → displace → force → accumulate → diagonalize → thermochem →
end_of_step`. Masses for \(\omega\) come from IUPAC-2013 `mass_amu(Z)`
(`kAtom_atomic_number`), **not** `kAtom_mass`.

**Not included.** Closed-form \(\partial^2 E/\partial R_i\partial R_j\)
(CPHF / GFN0 second-derivative kernel). IR intensities from an APT (the FD
driver does not solve CPHF).

Additional settings: \(H\) [eV/Å²]; \(\omega\) [cm⁻¹]; thermochemistry at
\(T=298.15\) K, \(P=1.01325\) bar, multiplicity 1, \(\sigma=1\), empty
recorder paths. xtb reports “incompletely optimized geometry” (RMS
\(\|\nabla E\|=0.00718\) Eh/\(a_0\)); all three vibrational eigenvalues are
real.

### Implementation

```cpp
// Empty recorder paths: do not write frequencies.tsv / mode_*.xyz.
cpu::vib::Hessian hess(298.15, 1.01325, 1, 1, "", "");
hess.set_neighbor(cpu::NeighborList<>{22., 0.3});  // Å
hess.on(vib::Phase::force).add(cpu::semiempirical::GFN0{});
hess.build();
const cpu::vib::HessianResult res = hess.run(frame);
// res.hessian: [9,9] dense, eV/Å²; res.frequencies: 3 modes, cm⁻¹
// The displacements use a private copy; `frame` does not change.
```

| Path | Role |
| ---- | ---- |
| `hessian.h` | `cpu::vib::Hessian` FD preset |
| `hessian_result.h` | `HessianResult` (\(H\), \(\omega\), \(n_{\mathrm{imag}}\)) |
| `hessian_workspace.h` | \(h=10^{-3}\) Å (`kHessianStepAngstrom`) |

### Validation (xtb)

Command: `xtb mol.xyz --gfn 0 --chrg 0 --uhf 0 --acc 1.0 --hess`
(`OMP_NUM_THREADS=1`). Conversion
\(H[\mathrm{eV}/\mathrm{Å}^2]=H[\mathrm{Eh}/a_0^2]\times 27.211386245988/(0.52917726)^2\).

**Projected \(\omega\) [cm⁻¹]** (six translations and rotations projected out):

| Mode | Assignment | xtb 6.7.1 | Difference of Atomiverse |
| ---- | ---------- | --------: | -----------------------: |
| \(\omega_1\) | bend | **1563.14** | 0.05 |
| \(\omega_2\) | symmetric stretch | **3497.87** | 2.73 |
| \(\omega_3\) | antisymmetric stretch | **3505.03** | 1.87 |

xtb also printed Cartesian \(H_{O_x,O_x}=0.4793058695\) Eh/\(a_0^2\), which is
46.57588 eV/Å²; Atomiverse differs by \(3.8\times10^{-2}\) eV/Å². The
differences come from the FD step (xtb \(0.005\,a_0 \approx 0.00265\) Å,
Atomiverse \(10^{-3}\) Å) and from IUPAC-2013 against isotope masses.

### Performance

Both programs use 18 displaced force evaluations. With one thread xtb takes
0.02 s as a process (0.007 s printed) and Atomiverse about
\(1.2\times10^{-3}\) s.

### Limitations

- **FD of analytic \(G\), not closed-form \(H\).** Cost is \(O(N_{\mathrm{atoms}})\)
  GFN0 force evaluations.
- **Off-eq geometry.** xtb warns “incompletely optimized”; frequencies are
  still all real. Do not cite these \(\omega\) as a GFN0 minimum of water.
- No IR intensities.
