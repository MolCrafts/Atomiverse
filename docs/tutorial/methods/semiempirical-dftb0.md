# Non-SCC DFTB0

Use DFTB0 for closed-shell molecules, ions or neutral periodic cells containing H, C, N and O.
The default is mio-1-1 with one generalized eigensolve per sampled k point at 0 K. It omits the self-consistent charge shift.

## Energy, Mulliken charges and forces in Python

Build with `ATV_BUILD_SEMIEMPIRICAL`, `ATV_BUILD_EVALUATE` and
`ATV_BUILD_PYTHON` enabled. This example evaluates off-equilibrium water.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("x", np.array([0.0, 1.05, -0.26]))
atoms.insert("y", np.array([0.0, 0.0, 1.0]))
atoms.insert("z", np.zeros(3))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(30.0)

s = atv.semiempirical
method = s.DFTB0(sk_set=s.DftbSkSet.threeob)
method.set_k_points(s.MonkhorstPack(offsets=(0, 0, 0)))
forces = method.calc_forces(frame)
print(method.last_energy(), method.last_charges(), forces)
```

For a neutral closed-shell molecule with mio-1-1 at 0 K, select the device
when constructing the method. The default is `device="cpu"`. An unavailable
device or an unsupported combination of settings raises `ValueError`.

```python
method = s.DFTB0(device="cuda")
forces = method.calc_forces(frame)
print(method.last_energy(), method.last_charges(), forces)
```

Standalone `calc_forces(frame)` replaces the energy in eV, charges in e and
force columns in eV/Å. The returned array has shape `(N, 3)` in input order.
Positive charge means electron deficiency. Read both accessors immediately
after the call to avoid a second solve. For energy and charges alone,
`calc_energy(frame)` leaves existing forces untouched. As an evaluator in
`Evaluate`, DFTB0 adds its energy and requested forces to the other
contributions and replaces charges.

Select `s.DftbSkSet.threeob` for 3ob-3-1 or omit `sk_set` for
mio-1-1. When selecting a table, read the choice from `method.sk_set`. Both sets fill the lowest
orbitals twice at zero temperature. Use a gapped closed shell.

Set `charge` to the signed integer charge in e, zero by default. For example,
`s.DFTB0(charge=1).calc_forces(ammonium)` removes one electron from the
nine valence electrons of NH₄. For acetate use `charge=-1`. The molecular electron
count must be positive, even and at most twice the number of orbitals.
The Mulliken charges sum to `method.charge` in e. The input charge column
does not select the electron count. Lattice calculations require zero charge.

Molecules use one nearest image per distinct pair. Standalone
calls build their own full neighbor list. In ONIOM, DFTB0 updates a
private list for the QM atoms and link hydrogens. The parent list only
needs to cover the classical interactions.

When mounting a method directly on a driver, size the list with the read-only
`neighbor_cutoff` property. It gives the maximum table range in Å even
before the first evaluation. Convert it to the driver's length unit if
needed. For the electronic frame above, a `metal` driver uses Å and eV.

```python
method = s.DFTB0(sk_set=s.DftbSkSet.threeob)
driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(method.neighbor_cutoff, 0.3))
driver.set_evaluator(method).run(frame)
print(frame.meta["energy"])
```

For a neutral mio molecule at 0 K, a zero `neighbor_cutoff` means that the
method maintains its own list. Otherwise register a list covering the reported
cutoff. For either lattice, the reach is
zero until the method prepares a frame, then reports the cutoff in that
frame's length units.

## Periodic cells and bands

For either table, choose `DftbBoundary.lattice` explicitly, including for Γ alone.
The default `DFTB0()` treats a boxed molecule with minimum-image bonds.
It accepts only Γ, the default 1×1×1 mesh with no shift. The explicit
`offsets=(0, 0, 0)` above is optional. Even a single shifted point needs
`DftbBoundary.lattice`. If `set_k_points` rejects a mesh, it raises
`ValueError` and preserves the current mesh and results.

The lattice calculation needs three periodic directions and a neutral cell.
At 0 K (the default), either table requires an even valence count and fills
the same number of bands at every sampled k.
The lowest unoccupied energy across the mesh must exceed the highest
occupied energy across the mesh by **more than** \(10^{-8}\) Hartree.
DFTB0 has no charge feedback or Ewald charge correction.

```python
import atomiverse as atv
import molpy
import numpy as np

f = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.array([8, 1, 1], dtype=np.uint32),
            "x": np.array([1.6, 2.6, 1.35]),
            "y": np.array([1.7, 1.75, 2.65]),
            "z": np.array([1.6, 1.65, 1.7]),
        }
    }
)
f.meta["units_style"] = "electronic"
f.box = molpy.Box.cube(4.8)
s = atv.semiempirical
m = s.DFTB0(boundary=s.DftbBoundary.lattice)
m.set_k_points(s.MonkhorstPack((3, 1, 1)))
forces = m.calc_forces(f)
print(m.last_energy(), m.last_charges(), forces)
print(m.last_eigenvalues())
print(m.calc_stress(f))
```

To use 3ob-3-1 on the same water cell, select the table when constructing
the method. The first call uses Γ. The second samples the full mesh.

```python
m = s.DFTB0(boundary=s.DftbBoundary.lattice, sk_set=s.DftbSkSet.threeob)
m.calc_energy(f)
print(m.last_eigenvalues())  # one row at Gamma
m.set_k_points(s.MonkhorstPack((3, 1, 1), time_reversal=False))
print(m.calc_forces(f))
print(m.last_eigenvalues())  # three rows
print(m.calc_stress(f))
```

The spectrum has one row per sampled k and one column per band in
ascending energy order (eV here), with no Fermi shift. The last mesh axis varies fastest.
Time reversal keeps the first point of each pair with their combined
weight, so the first example returns rows for fractional x coordinates −1/3 and
0. Set `time_reversal=False` for all three rows. Even axes are shifted
unless `gamma_centered=True`. A mesh change or failed solve clears the
spectrum. The default mesh is Γ.

`calc_stress` preserves force columns and returns compression-positive
tensor entries xx, yy, zz, xy, xz, yz in Frame pressure units (eV/Å³ here).
It writes the extensive virial to `f.meta["stress"]`. Read
`last_stress()` after this call. A subsequent energy or force call
resets the retained stress to zero.

Standalone calls build their own image list. You can supply the atoms in
either order when a periodic image lies at the table cutoff. In a driver,
keep the cell on one process and register a full neighbour list.
Cover at least 10.98 Bohr for mio-1-1 (6 Å suffices) or
13.98 Bohr for 3ob-3-1 (7.4 Å suffices). A 6 Å list misses 3ob images.
Set the list cutoff in the driver's length unit. The driver converts the
table cutoff directly from Bohr, even when you reuse a method with a
different unit style. After the run, `neighbor_cutoff` uses the new
Frame's units.

For each bond with displacement \(d=r_b+A n-r_a\), include one of
\((a,b,n)\) and \((b,a,-n)\). Add its two-centre block with phase
\(\exp(2\pi i k\cdot n)\) and its Hermitian conjugate. A self-image
contributes both terms. At 0 K one generalized eigensolve per sampled k yields
\(E=2\sum_k w_k\sum_{i\,\mathrm{occ}}\varepsilon_{ki}+E_{\mathrm{rep}}\).
Project the occupied and energy-weighted densities onto each bond with
the conjugate phase before differentiating. At fixed fractional k the
phase is constant under strain. The bond gradient \(g=\partial E/\partial d\)
gives forces \(+g,-g\) and virial \(-g\otimes d\), including for self-images
whose forces cancel. With \(M\) orbitals, \(B\) image bonds and \(K\)
sampled points, dense solves cost \(O(K M^3)\) and retained storage is
\(O(M^2+B+KM)\).

### Fermi filling at fixed electron count

For either mio-1-1 or 3ob-3-1, set `electronic_temperature` in kelvin to allow
fractional occupations at Γ or on a Monkhorst-Pack mesh.
A positive temperature removes the gap requirement. A neutral cell with
an odd valence count then represents a spin-unpolarized ensemble. Use
the [semiempirical roadmap](../../roadmap/semiempirical.md) to check
backend coverage.

This distorted four-hydrogen cell has four electrons. With mio-1-1 at 6000 K the
two rows contain about 4.31 and 3.37 electrons. Their weights are 2/3
and 1/3. Here the high electronic temperature makes the effect easy to see.

```python
import atomiverse as atv
import molpy
import numpy as np

bohr = 1 / 1.8897261245650618  # Å
xyz = bohr * np.array([[1, 1, 1], [2.93, 1.06, 1], [2.89, 3.04, 1.09], [0.96, 3, 0.94]])
cell = bohr * np.array([[5.4, 0.45, -0.31], [0, 6.3, 0.28], [0, 0, 7.5]])
atoms = {"atomic_number": np.ones(4, dtype=np.uint32)}
atoms.update({axis: values.copy() for axis, values in zip("xyz", xyz.T, strict=True)})
frame = molpy.Frame({"atoms": atoms})
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box(molpy.core.Cell.matrix(cell.tolist()))

s = atv.semiempirical
method = s.DFTB0(s.DftbBoundary.lattice, electronic_temperature=6000.0)
mesh = s.MonkhorstPack((3, 1, 1))
method.set_k_points(mesh)
forces = method.calc_forces(frame)  # eV/Å
stress = method.calc_stress(frame)  # eV/Å³
occupations = method.last_occupations().reshape(method.last_eigenvalues().shape)
_, weights = mesh.sample()
count = np.dot(weights, occupations.sum(axis=1))
assert abs(count - 4) < 1e-9
print(method.last_electron_count(), method.last_entropy())  # e, k_B
print(method.last_internal_energy(), method.last_energy())  # U and F in eV
```

To repeat the calculation with 3ob-3-1 at 300 K, keep the same cell and mesh.

```python
method = s.DFTB0(boundary=s.DftbBoundary.lattice, sk_set=s.DftbSkSet.threeob, electronic_temperature=300)
method.set_k_points(mesh)
method.calc_forces(frame)
print(method.last_occupations(), method.last_electron_count())  # e
```

One chemical potential \(\mu\) fixes the weighted count over the entire
mesh. With \(\theta=k_B T\), the unweighted occupations are
\(n_{ki}=2/[1+\exp((\varepsilon_{ki}-\mu)/\theta)]\) and
\(N=\sum_{ki}w_k n_{ki}\). The flat array lists bands within each point.
For \(p=n_{ki}/2\), the entropy in units of \(k_B\) is
\(s=-2\sum_{ki}w_k[p\ln p+(1-p)\ln(1-p)]\), with zero endpoint terms.
The internal energy is \(U=\sum_{ki}w_k n_{ki}\varepsilon_{ki}+E_{\rm rep}\).
The Frame energy and `last_energy()` give the Mermin free energy
\(F=U-\theta s\) in Frame energy units. The result of `calc_energy`
also gives \(F\) in Hartree through `energy_ha`.

At fixed temperature the occupation terms in the derivative of \(F\)
sum to \(\mu\,dN=0\). Forces and stress therefore use the densities
\(P_k=C_k\operatorname{diag}(n_k)C_k^\dagger\) and
\(W_k=C_k\operatorname{diag}(n_k\varepsilon_k)C_k^\dagger\)
in \(\sum_k w_k\operatorname{Re}\operatorname{Tr}(P_k\,dH^0_k-W_k\,dS_k)+dE_{\rm rep}\).
For the last active energy \(c\), the matrix \(cP_k-W_k\) has nonnegative
band weights \(n_{ki}(c-\varepsilon_{ki})\). Two symmetric or Hermitian
rank updates give both densities. The solver keeps the orbital matrices
until it knows the common chemical potential, using \(O(KM^2+B)\)
storage and \(O(KM^3)\) work.

## Oracle

The [reference record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb0/REFERENCE.md)
includes DFTB+ 24.1 and 26.1 results for two H₂ distances, water
and CO. The 26.1 comparison also covers 16 urea molecules in an 80 Å box.
The GEN coordinates use a slightly different Bohr conversion. Follow the
record when reproducing the printed values.

## dftb0-analytic-forces — Non-SCC DFTB0 analytic forces — H₂, H₂O, CO (mio-1-1) {#dftb0-analytic-forces}

### Summary

Forces are the closed-form nuclear gradient of the DFTB0 energy at the
non-SCC density — Hellmann–Feynman on \(\partial H^0\), Pulay energy-weighted
density on \(\partial S\), and the pair-repulsive derivative — written onto
`frame.span(kAtom_f*)` in eV/Å. This is **not** a \(6N\) finite difference.

### Method

**Non-SCC energy** (Elstner et al., *Phys. Rev. B* **58**, 7260 (1998), the
zeroth-order band + repulsive piece, before the second-order charge
fluctuation):

\[
E = \sum_i 2\varepsilon_i + E_{\mathrm{rep}}.
\]

Parameter path: static SK tables → \(H^0\), \(S\) → generalized eigenproblem
→ occupied density and energy-weighted density → band + repulsive. In Atomiverse
this is `ParameterSet → SK → H/S → eigen → P → repulsive → E/F` with **no**
SCC(Hubbard, \(\gamma\)) stage. Tables are transcribed DFTB.org mio-1-1 for
every ordered H/C/N/O pair (not an exponential sketch). Unsupported \(Z\)
throws.

**Ionic forces (closed form)** at that density. The Hamiltonian is pure
\(H^0\), so

\[
\frac{\partial E}{\partial R}
  = \operatorname{Tr}\!\bigl(P\,\partial H^0\bigr)
  - \operatorname{Tr}\!\bigl(W\,\partial S\bigr)
  + \partial E_{\mathrm{rep}},
\qquad
\mathbf{F} = -\nabla E,
\]

with closed-shell occupation already inside
\(P = 2CC^{\mathsf T}\) and
\(W = 2C\,\mathrm{diag}(\varepsilon)\,C^{\mathsf T}\). Pairwise, only the
A→B SK block is built; the B→A block is its transpose at \(-R\), and the
two electronic contributions are equal (factor 2). The repulsive term is
the radial derivative of the mio-1-1 pair spline times the bond direction.
Net \(\sum_A\mathbf{F}_A = 0\) by antisymmetry of each pair. Force-module
boundary: Hourahine et al., *J. Chem. Phys.* **152**, 124101 (2020).

The SK **radial** derivative that feeds \(\partial H^0\) and \(\partial S\)
is a finite difference of the hopping interpolant (\(h = 10^{-5}\) Å), not a
closed radial form.

**Twin settings:**

| Knob | Value |
| ---- | ----- |
| Method | Non-SCC DFTB0, closed shell, integer occupation from valence count |
| SK | transcribed mio-1-1, all ordered H/C/N/O pairs |
| DFTB+ | 24.1 and 26.1, `SCC = No`, `PrintForces = Yes`, mio-1-1 |
| Cell | Cubic **30 Å** isolation for the four oracle geometries |
| Units | \(E\) [eV], \(\mathbf{R}\) [Å], \(\mathbf{F}\) [eV/Å] |
| Ha → eV | \(27.211386245988\) (`kHartreeInEv`) |
| Ha/Bohr → eV/Å | \(51.42206747467393\) (`kHartreePerBohrInEvPerAngstrom`) |
| Forces | `calc_forces(frame)`, or a driver that needs forces → closed-form path |

**Geometries [Å]** (the same coordinates as the offline DFTB+ inputs):

| Case | Atoms \((Z, x, y, z)\) |
| ---- | ---------------------- |
| H₂, \(R = 0.74\) Å | H (0, 0, 0), H (0.74, 0, 0) |
| H₂, \(R = 0.90\) Å | H (0, 0, 0), H (0.90, 0, 0) |
| Off-eq H₂O | O (0, 0, 0), H (1.05, 0, 0), H (−0.26, 1.00, 0) |
| Tilted CO | C (0, 0, 0), O (1.20, 0.15, 0) |

Masses used only as Frame columns (not in the Hamiltonian): H 1.008, C 12.011,
O 15.999. A separate geometry, H atoms at 0.20 Å and 7.60 Å inside an **8 Å**
cube, is a minimum-image identity only. DFTB+ `C` geometry does not
wrap, so that example checks \(F = -\nabla E\) and \(\sum F = 0\), not an
absolute oracle number.

**Key exclusions:**

- Hubbard \(\gamma\), \(\Delta q\), SCC shift on \(S\) — that is DFTB2, a
  different Hamiltonian. Heteronuclear water and CO **must** be compared with
  `SCC = No`. An SCC transcript is not a DFTB0 number. Homonuclear H₂ is the
  one molecule where \(\Delta q = 0\) by symmetry; the values below are still from
  a non-SCC run, not from that reduction.
- Open shell, non-integer occupation, elements outside H/C/N/O — throw.
- The molecular examples use `DftbBoundary.cluster`, with one minimum
  image per pair and no cell stress or k-point sampling beyond Γ.

### Implementation

The snippet is off-equilibrium water; H₂ and CO are the same call with the
coordinates in the table above. The snippet mounts the method on `cpu::Evaluate`;
`dftb0.calc_forces(frame)` gives the same results without a driver.

```cpp
cpu::Frame frame(3);
// Off-equilibrium water, positions in Å.
for (int i = 0; i < 3; ++i)
{
    frame.span(kAtom_atomic_number)[i] = i == 0 ? 8 : 1;
    frame.span(kAtom_x)[i] = std::array{0., 1.05, -0.26}[i];
    frame.span(kAtom_y)[i] = i == 2 ? 1. : 0.;
    frame.span(kAtom_z)[i] = 0.;
}
frame.box = cpu::Box::cubic(30.0);

cpu::semiempirical::DFTB0 dftb0;

cpu::Evaluate eval;
eval.set_units("metal");  // Å, eV
eval.on(evaluate::Phase::evaluate).add(std::move(dftb0));
eval.build();
eval.run(frame);

// Energy: frame.meta.get(kEnergy) [eV]
// Forces: kAtom_fx / fy / fz [eV/Å]
```

| Path | Role |
| ---- | ---- |
| `dftb0.h` | Public `DFTB0` (`calc_energy`, `calc_forces`, `last_energy`, `last_charges`) |
| `basis_data/dftb_mio_sk_tables.h` | Static mio-1-1 SK for H/C/N/O |
| `src/cpu/semiempirical/dftb0.cpp` | Non-SCC solve + analytic \(F\) |
| [`semiempirical/dftb0/dftb0-analytic-forces.cpp`](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/dftb0/dftb0-analytic-forces.cpp) | Program of the recorded checks |

### Validation (DFTB+)

DFTB+ prints total energy in Hartree and forces in Hartree/Bohr
(`Maximal derivative component` / force block, atomic units). The eV and eV/Å
figures below are these numbers times the two constants above.

**H₂, \(R = 0.74\) Å.** Transcript total energy **−0.6749509324 Ha**
(**−18.3663505186 eV**).
\(F_{1x} = -0.001976354621\) Ha/Bohr, \(F_{2x} = +0.001976354621\) Ha/Bohr
(all other components 0).

**H₂, \(R = 0.90\) Å.** Total energy **−0.6630166170 Ha**.
\(F_{1x} = +0.065975227977\) Ha/Bohr, \(F_{2x} = -0.065975227977\) Ha/Bohr.

**Off-equilibrium water.** Total energy **−4.0964033746 Ha**.

| Atom | \(F_x\) [Ha/Bohr] | \(F_y\) [Ha/Bohr] | \(F_z\) |
| ---- | ----------------: | ----------------: | ------: |
| O | 0.039206443065 | 0.036588999897 | 0 |
| H1 | −0.048418613962 | −0.000229747051 | 0 |
| H2 | 0.009212170898 | −0.036359252846 | 0 |

**Tilted CO** (ppσ / ppπ and a transverse component). Total energy
**−5.0270725023 Ha**.

| Atom | \(F_x\) [Ha/Bohr] | \(F_y\) [Ha/Bohr] | \(F_z\) |
| ---- | ----------------: | ----------------: | ------: |
| C | 0.183901804021 | 0.022987724205 | 0 |
| O | −0.183901804021 | −0.022987724205 | 0 |

**Comparison (public units):**

| Quantity | Converted reference | DFTB+ 24.1 | Tol | Notes |
| -------- | ------------------: | ---------: | --- | ----- |
| H₂ 0.74 \(E\) [eV] | −18.3663505186 | −0.6749509324 Ha | \(1\times10^{-6}\) eV | |
| H₂ 0.74 \(F_{1x}\) [eV/Å] | −0.1016282407 | −0.001976354621 Ha/Bohr | \(1\times10^{-5}\) eV/Å | \(F_{2x}=-F_{1x}\) |
| H₂ 0.90 \(E\) [eV] | −18.0416012527 | −0.6630166170 Ha | \(1\times10^{-6}\) eV | stretched ss + repulsive |
| H₂ 0.90 \(F_{1x}\) [eV/Å] | +3.3925826247 | +0.065975227977 Ha/Bohr | \(1\times10^{-5}\) eV/Å | bond pulls inward |
| H₂O \(E\) [eV] | −111.4688144456 | −4.0964033746 Ha | \(1\times10^{-6}\) eV | heteronuclear; `SCC=No` required |
| H₂O \(F_{\mathrm{O}}\) [eV/Å] | (2.0160763607, 1.8814820215, 0) | transcript row above | \(1\times10^{-5}\) eV/Å | each component |
| H₂O \(F_{\mathrm{H1}}\) [eV/Å] | (−2.4897852342, −0.0118140684, 0) | transcript row above | \(1\times10^{-5}\) eV/Å | each component |
| H₂O \(F_{\mathrm{H2}}\) [eV/Å] | (0.4737088735, −1.8696679532, 0) | transcript row above | \(1\times10^{-5}\) eV/Å | each component |
| CO \(E\) [eV] | −136.7936115467 | −5.0270725023 Ha | \(1\times10^{-6}\) eV | |
| CO \(F_{\mathrm{C}}\) [eV/Å] | (9.4566109751, 1.1820763052, 0) | transcript row above | \(1\times10^{-5}\) eV/Å | \(F_{\mathrm{O}}=-F_{\mathrm{C}}\) |
| Analytic \(F\) vs central FD of the same \(E\) | identity | — | \(1\times10^{-5}\) eV/Å | \(h = 10^{-4}\) Å; all five geometries |
| \(\lvert\sum_i F_i\rvert\) [eV/Å] | 0 | 0 | \(1\times10^{-8}\) eV/Å | each geometry |
| Wrapped H₂ \(\lvert F_{1x}\rvert\) | \(> 1\) eV/Å | — | hard | min-image only; no DFTB+ twin |

**Tolerance rationale.** The transcript prints energy to \(10^{-10}\) Ha
(\(\approx 3\times10^{-9}\) eV) and forces to \(\sim10^{-12}\) Ha/Bohr
(\(\approx 5\times10^{-11}\) eV/Å). The \(10^{-6}\) eV / \(10^{-5}\) eV/Å
tolerances sit above that print precision and above the central-difference
floor of the SK interpolant derivative. A factor-of-two or a sign error in the Pulay contraction is
eV/Å, not \(10^{-5}\).

**Observed (Release, 1 thread).** Max \(\lvert\Delta E\rvert\) vs the Ha transcript was \(8.3\times10^{-7}\) eV
(CO). Max \(\lvert\Delta F\rvert\) stayed under \(1\times10^{-5}\) eV/Å
(H₂ 0.74 Å, \(\sim 2\times10^{-6}\) eV/Å). FD-identity max residual
\(1.0\times10^{-6}\) eV/Å (wrapped H₂). H₂ 0.74 Å energy
−18.3663505230 eV, \(\lvert\Delta\rvert = 4\times10^{-9}\) eV from the reference.

### Limitations

- **Molecular checks at 0 K, H/C/N/O only.** Any other \(Z\), or
  an odd valence-electron count, throws. No spin, no \(+U\), no SOC.
- **No SCC.** Do not compare these forces to a DFTB+ `SCC = Yes` run on
  water or CO. H₂ happens to agree because \(\Delta q = 0\).
- **Molecular boundary.** The wrapped-H₂ example checks the single
  minimum image used for each pair. For lattice sums, k-point meshes
  and cell stress, see [Periodic cells and bands](#periodic-cells-and-bands).
- **Radial derivatives.** The mio calculation differences the interpolant.
  The 3ob calculation differentiates the eight-point interpolation polynomial,
  its quintic continuation and the angular factors analytically for both
  molecular and periodic bonds.

## References

- M. Elstner et al., *Phys. Rev. B* **58**, 7260 (1998). DOI 10.1103/PhysRevB.58.7260
- B. Hourahine et al., *J. Chem. Phys.* **152**, 124101 (2020). DOI 10.1063/1.5143190
