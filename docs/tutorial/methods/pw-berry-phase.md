# Plane-wave Berry-phase polarization

Use `BerryPolarization.compute(method, frame)` to find the formal polarization
of a periodic insulator. The method runs SCF, freezes the potential and
solves for occupied states on strings of k-points. It returns an owned
`BerryPolarizationResult` and leaves the input Frame unchanged.

## Displace one Si atom along the third lattice vector

Run this from the repository root with the PW Python extension installed.
The displacement adds 0.04 e to the third ionic component. The electronic
component should change by about −0.04 e.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
cell = 2.715 * (np.ones((3, 3)) - np.eye(3))
frame.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))
atoms = molpy.Block()
for axis, value in zip("xyz", cell @ [0.25, 0.25, 0.26]):
    atoms.insert(axis, np.array([0.0, value]))
atoms.insert("atomic_number", np.full(2, 14, dtype=np.uint32))
atoms.insert("mass", np.full(2, 28.0855))
frame["atoms"] = atoms

si = atv.pw.UpfPseudopotential("tests/data/pw/Si_lda_nc.upf")
method = atv.pw.PW(potentials=[si], ecut_ry=15.0, xc="LSDA")
method.set_k_points(atv.pw.MonkhorstPack((2, 2, 2), gamma_centered=True, time_reversal=False))
method.set_grid([24, 24, 24])
method.set_mixing(0.3)
method.set_convergence(1e-6)
method.set_max_iter(100)
berry = atv.pw.BerryPolarization()
berry.set_strings(k_perp=2, k_string=4)
berry.set_directions([False, False, True])
result = berry.compute(method, frame)
if not result.scf_converged:
    raise RuntimeError("SCF did not converge")
print(result.p_ion_frac[2], result.p_el_frac[2], result.p_frac[2])
```

`set_directions` selects lattice axes. With the default three true flags,
`dipole_e_ang` gives the full Cartesian cell dipole. Otherwise it includes
only the axes marked in `computed`. Omitted phases, electronic components and
totals are zero. The ionic sum always includes all axes.

Use fixed occupations. Restricted calculations raise `ValueError` before
SCF if the cell has an odd number of valence electrons. For an insulating
doublet, call `method.set_spin(True, multiplicity=2)`.

On the selected strings, `compute` compares the
lowest empty level with the highest occupied level across all k-points
and spin channels. It raises `ValueError` if the gap is at most twice the
band residual target (0.1 × `method.tol` Ha per level). A coarse mesh can
miss a crossing, so check the gap with denser sampling.

For a collinear singlet call `method.set_spin(True, multiplicity=1)`
before `compute`. Compare differences
modulo the polarization quantum. For example, −1 and +1 e represent
the same restricted Si total. The quantum is 2 e for restricted calculations
with all-even ionic valences and 1 e otherwise.

See the [roadmap](../../roadmap/dft.md) and the
[QE 7.6 reference records](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/pw/berry-phase/REFERENCE.md).

## References

- R. D. King-Smith and D. Vanderbilt, *Phys. Rev. B* **47**, 1651 (1993)
- R. Resta, *Rev. Mod. Phys.* **66**, 899 (1994)
- N. A. Spaldin, *J. Solid State Chem.* **195**, 2 (2012) — centrosymmetric lattice
- P. Pick, M. H. Cohen and R. M. Martin, *Phys. Rev. B* **1**, 910 (1970) — elemental \(Z^*=0\)

## berry-spin-si — Collinear-spin Berry-phase polarization of bulk Si {#berry-spin-si}

### Summary

`PW` with `set_spin(true)` and fixed occupations, then
`BerryPolarization::compute` on frozen spin-resolved \(V_\mathrm{eff}\). Each
spin channel owns its occupied manifold; string-averaged Berry phases
\(\varphi_{i,\uparrow}\) and \(\varphi_{i,\downarrow}\) are combined with
**spin factor 1 per channel** and the total polarization is wrapped with quantum
\(1\) (nspin=2 convention). The system is diamond silicon (multiplicity 1,
\(N_\uparrow=N_\downarrow=4\)) with the same basis-independent pins as the
closed-shell `berry-polarization` section.

### Method

**String geometry.** For direction \(i\) (lattice axis 0,1,2), a
\(N_\perp\times N_\perp\) mesh of strings is laid in the transverse plane;
each string has \(J\) points with fractional component
\(k_i = j/J\), \(j=0,\ldots,J-1\) (`k_perp` \(=N_\perp\),
`k_string` \(=J\)). Link matrices are occupied–occupied overlaps between
adjacent string points; the closing link \(k_{J-1}\to k_0+\mathbf b_i\) uses
the periodic-gauge coefficient shift
\(c_{n,k_0+\mathbf b}(\mathbf G)=c_{n,k_0}(\mathbf G+\mathbf b)\).

**Storage along a string.** The solver supplies the current block, including
one empty band for the gap check. Each link consumes its two occupied blocks
as soon as the second becomes available. Only the first block for closure
and the previous block for the next link need copies. With \(n\) occupied
bands and at most \(G_{\max}\) plane waves per point, these copies take at
most \(2 n G_{\max}\) complex numbers per active channel, independent of
string length. Two-point strings need only the first copy. The mesh and
one determinant per link still scale with the number of points. Phase
reduction follows the gap check for the whole channel.

The frozen potential can use a smaller orbital FFT grid because the
Hamiltonian samples \(V_{\rm eff}(G-G')\). The grid retains all density
modes and all differences between modes of each individual sphere.
The SCF grid and convergence criteria stay unchanged.

**Collinear electronic polarization.** Per direction \(i\) and spin
\(\sigma\in\{\uparrow,\downarrow\}\), the string-averaged Berry phase is

\[
\varphi_{i,\sigma}
  = \operatorname{Im}\ln\prod_j \det S^{(j)}_{i,\sigma},
\]

with unimodular link determinants (phase of the product). Electronic
polarization (fractional elementary charge \(e\)) is

\[
p^\mathrm{el}_i
  = \frac{\varphi_{i,\uparrow}+\varphi_{i,\downarrow}}{2\pi}
\quad\text{(factor \(f=1\) per channel)}.
\]

`BerryPolarizationResult::phase_el[i]` stores the **mean** phase
\((\varphi_{i,\uparrow}+\varphi_{i,\downarrow})/2\) so that, when
\(N_\uparrow=N_\downarrow\), the closed-shell identity
\(p^\mathrm{el}=2\varphi/2\pi\) holds with that mean. Total formal
polarization wraps into \((-0.5,0.5]\) (quantum \(1\)). The restricted path
(`set_spin(false)`, section `berry-polarization`) uses spin factor
\(f=2\), \(p^\mathrm{el}=2\varphi/2\pi\), wrap quantum \(2\) for silicon. With multiplicity
1 and even \(N_e\), collinear KSV recovers the same physics modulo the smaller
nspin=2 quantum.

**Ionic term.** Spin-independent:

\[
p^\mathrm{ion}_i
  = \sum_a Z^\mathrm{val}_a\, \tau_{a,i},
\qquad
\tau_{a,i}\in[0,1).
\]

For diamond Si with \(Z^\mathrm{val}=4\) at fractional sites
\((0,0,0)\) and \(\tfrac14(1,1,1)\) (ideal), each lattice component is
exactly \(1\).

**Born effective charge (elemental ASR).** Finite sublattice displacement
\(\delta\) of atom 1 along \(\mathbf a_3\) defines

\[
Z^*
  = \frac{\operatorname{wrap}\bigl(p_3(\delta)-p_3(0);\, q=1\bigr)}{\delta}.
\]

For a monoatomic crystal the acoustic sum rule requires \(Z^*=0\).

**XC / occupations.** `XCType::LSDA` on the PW grid; collinear fixed
occupations from `multiplicity` (here \(m=1\) → \(N_\uparrow=N_\downarrow\)).
**Metallic smearing is rejected** — formal Berry polarization requires an
insulator.

**Observables.**

| Symbol | Definition | Unit |
| ------ | ---------- | ---- |
| \(\varphi_i\) | `phase_el[i]` (mean of spin phases) | rad |
| \(p^\mathrm{el}_i\) | `p_el_frac[i]` | \(e\) (fractional) |
| \(p^\mathrm{ion}_i\) | `p_ion_frac[i]` | \(e\) (fractional) |
| \(p_i\) | `p_frac[i]` total, wrapped (quantum 1) | \(e\) (fractional) |
| \(\mathbf d\) | `dipole_e_ang` \(=\sum_i p_i\mathbf a_i\) | e Å |
| \(E_\mathrm{SCF}\) | `energy_ry` | Ry |

### Validation

#### Pseudopotential

`tests/data/pw/Si_lda_nc.upf` (in-tree), PseudoDojo ONCVPSP-LDA-SR-noCC v0.4,
\(Z_\mathrm{val}=4\) — same family as [pw-lda-si](pw-rks.md#pw-lda-si),
`berry-polarization` and [bands-dos-si](pw-bands-dos.md#bands-dos-si).

#### Archived geometry and settings

The archived 0.02 displacement closes the indirect gap at these settings.
With six bands, QE 7.6 reports occupied and empty edges of 6.7149 and
6.6625 eV. The displacement results below describe the
fixed-occupation calculation. `compute` rejects this geometry in both
spin modes. The runnable example above uses a displacement of 0.01.

| Setting | Value |
| ------- | ----- |
| Structure | diamond Si, 2-atom fcc primitive cell |
| Lattice constant \(a\) | 5.43 Å |
| Basis atoms (ideal) | \((0,0,0)\), \((a/4)(1,1,1)\) |
| Displaced twin | atom 1 \(+0.02\,\mathbf a_3\) |
| Cell | \((a/2)(0,1,1)\), \((a/2)(1,0,1)\), \((a/2)(1,1,0)\) |
| SCF \(E_\mathrm{cut}\) | 15 Ry (tutorial; ONCV production ~60 Ry) |
| SCF k-mesh | \(2\times2\times2\) |
| XC | `XCType::LSDA` |
| Spin | collinear, multiplicity 1 (\(N_\uparrow=N_\downarrow=4\)) |
| SCF tol | \(10^{-6}\) |
| Strings | `k_perp = 2`, `k_string = 4` |

#### Accuracy table

| Quantity | Atomiverse / pin | Reference | Tol | Notes |
| -------- | ---------------: | --------: | --- | ----- |
| SCF (ideal + displaced) | `scf_converged` | must converge | — | both collinear runs |
| \(p^\mathrm{ion}\) (ideal) | \((1,1,1)\) | exact ion bookkeeping | \(1\times10^{-9}\) | \(Z_\mathrm{val}=4\), diamond sites |
| \(\Delta p^\mathrm{ion}_3\) (displaced) | \(0.08\) | \(Z_\mathrm{val}\times\delta=4\times0.02\) | \(1\times10^{-9}\) | only \(a_3\) moved |
| Centrosymmetric \(p_i\) (ideal) | distance to \(\{0,\tfrac12\}\) lattice | Spaldin *JSSC* **195**, 2 (2012) | **&lt; 0.05** | half-quantum lattice; quantum-1 branch |
| \(\|Z^*(\mathrm{Si})\|\) | \(\|\Delta p_3\|/\delta\) | Pick–Cohen–Martin *PRB* **1**, 910 (1970) | **&lt; 0.5** | elemental ASR |
| Measured (informative) | \(\varphi=0\), \(p=0\), \(Z^*=0\) | same pins | exact to print | Release, ecut 15 / k=2 |

### Limitations

- The cutoff and mesh illustrate the method. Check convergence with respect
  to cutoff, transverse sampling and string length for a production system.
  Use `k_perp >= 1` and `k_string >= 2`.
- Each SCF k-point needs at least as many plane waves as requested bands.
  Each Berry string point also needs room for one empty band above the
  occupied bands in each spin channel. If either check raises `ValueError`,
  increase `ecut_ry`.
- Smearing and vanishing overlap determinants raise `ValueError`.
- The spin example tests equal spin populations. The QE comparisons cover
  scalar norm-conserving pseudopotentials and fixed occupations.
