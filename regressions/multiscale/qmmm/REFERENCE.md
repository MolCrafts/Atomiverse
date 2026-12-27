# multiscale/qmmm

## Mechanical embedding

Replay the archived observations with an installed Python build supporting
RHF, potentials and mechanical embedding.

```sh
python regressions/multiscale/qmmm/compare_mechanical.py
```

Regenerate `mechanical.jsonl` offline with OpenMM 8.6.1.dev-b399af4
(Reference) and PySCF 2.15.1. The input uses Å, eV and elementary charges.
Each record contains the real coordinates, the vacuum energy in Ha, analytic
gradients in Ha/Bohr and both raw OpenMM groups in kJ/mol and kJ/mol/nm.

```sh
python tools/openmm_oracle/pin_qmmm_mechanical.py --input tools/openmm_oracle/inputs/qmmm_mechanical.json --platform Reference --conv-tol 1e-12 > regressions/multiscale/qmmm/mechanical.jsonl
python tools/pyscf_oracle/pin_scf.py rhf --geom water --basis sto-3g --grad --conv-tol 1e-12
```

The uncut molecule and the cut at g = 0.709 both reproduce the archived
STO-3G water geometry (`regressions/scf/rhf/REFERENCE.md`). The third case
keeps the real geometry fixed and moves the cap to g = 0.78. In cut cases,
the O–H bond between rows 0 and 2 crosses the mask. Its real pair enters
both classical groups. Only the QM calculation includes the cap.

### Independent observables

The replay checks the extensive virial in xx, yy, zz, xy, xz, yz order for
vacuum, LJ and charged calculations. It forms the position-force product
from the printed gradients and group forces after projection, relative to
real row zero. Each bound sums absolute coordinate differences times the
corresponding force bounds. Net force checks constrain origin dependence.
The implementation uses the affine cap position directly since its moment
equals the two projected parent moments, and adds minimum-image pair moments.


For a pairwise energy, subtracting the two intraregion energies from the
whole classical energy leaves exactly the interaction group Q × M.
OpenMM's `ReferenceCalcCustomNonbondedForceKernel` in
`platforms/reference/src/ReferenceKernels.cpp` compiles the two expressions
and their Lepton derivatives. `ReferenceCustomNonbondedIxn::calculatePairIxn`
and `calculateOneIxn` in `SimTKReference/ReferenceCustomNonbondedIxn.cpp`
evaluate the group with no exclusions, switching or tail correction.

For \(0<r<r_c\), define \(s=(\sigma/r)^6\) and \(c=(\sigma/r_c)^6\).
The LJ energy is \(4\epsilon(s^2-s-c^2+c)\) and Coulomb is \(kq_iq_j/r\).
The force on j is

\[
 (R_j-R_i)\left[24\epsilon(2s^2-s)/r^2+kq_iq_j/r^3\right].
\]

Both terms vanish at and beyond the cutoff. The metal-unit prefactor is
\(8.9875517923\times10^9\times1.602176634\times10^{-19}/10^{-10}\)
in eV Å per squared elementary charge. One eV corresponds to
96.48533212331002 kJ/mol. Type 5 has no LJ site. Types 1 and 3 have an
explicit override. Other covered pairs use arithmetic σ and geometric ε.

The production traversal walks the MM intervals between ordered QM rows,
computes one minimum image and cutoff test, then looks up precomputed
squared σ, ε and shift for accepted pairs. This uses O(QN) time and
O(1) traversal storage beyond the pair table and mask-derived rows.

PySCF `pyscf/grad/rhf.py` (`Gradients.kernel`, `grad_elec`, `grad_nuc`)
supplies the vacuum gradient. Negate it and multiply by
27.211386245988 × 1.8897261245650618 for eV/Å. Since the link coordinate
is \((1-g)R_a+gR_b\), add \((1-g)F_H\) to the host and \(gF_H\) to the
partner, then add the two OpenMM groups to obtain physical forces.

### Gates

- Compare neutral LJ minus vacuum and charged minus neutral forces against
  each group at 1e-8 relative per component, requiring exact structural
  zeros. Use the same relative bound on each group energy.
- Require identical QM energy across all three charge/LJ settings and
  agreement with vacuum RHF within 1e-8 Ha. Check link count, recovered
  cap and direct host forces, and every capped component within 1e-6 Ha/Bohr.
- For physical totals sum absolute component bounds with the Jacobian
  weights above. Require each net force component within 1e-8 Ha/Bohr.

The separate single-thread comparison runs
`python benchmarks/compare/qmmm-mechanical-openmm/compare.py /path/to/atv_perf`.
Both sides evaluate forces and energy on a 37³ lattice at 3.1 Å spacing,
with a central 4³ QM region and a 10 Å cutoff. It alternates five warm
measurements excluding setup and RHF. OpenMM CPU uses a combined
`CustomNonbondedForce` interaction group. The correctness pins use
OpenMM Reference for double precision.

### Reflection symmetry on a solvent lattice

Run `python regressions/multiscale/qmmm/compare_lattice.py` with OpenMM
Reference and the same Python build. Water sits inside a 32³ lattice at
3.1 Å spacing. Type and charge depend only on the z index. Reflection in
x therefore pairs equal and opposite x forces on all three QM sites at
x = 0. The same argument applies in y to oxygen at y = 0.

In grid order OpenMM 8.6.1.dev-b399af4 reported O x/y and H x forces of
3.682128257857959e-17, −3.682128257857959e-17, 2.356562085029094e-16 and
−2.595900421789861e-16 eV/Å. The literal comparison failed on these four
components because Atomiverse returned zero. Reversing the corresponding
axis in the site order reversed the sign of each residual.

Keep Atomiverse in grid order. Enumerate the same OpenMM particles in
quartets (x,y), (−x,y), (x,−y), (−x,−y) at fixed z, permuting parameters
with coordinates. Each x pair cancels immediately. Oxygen's y terms
accumulate as a, a, −a, −a. Undo the permutation on the raw Reference
forces and require all four zeros exactly. Compare all 98,313 components
and the cross energy at 1e-8 relative with zero absolute tolerance.
The Reference QM rows in eV/Å were

```text
O   0   0                   1.1306347315009195
H   0  -5.31997540427795    6.692946500082438
H   0   5.3101129459105225  6.614690062457819
```

## qmmm_es_h2o_pyscf

### System

- Electrostatic QM/MM coupling (`QmmmElectrostatic`) with empty cross-LJ table
- QM region: H₂O via the `kAtomQm` mask (species Z = 8,1,1 in `kAtom_atomic_number`)
- MM: two atoms with charges ±0.5 e at z = ±3 Å
- Engine: RHF/STO-3G, `embed_self_energy = false` (engine default via subsystem)

### Oracle

Offline PySCF 2.14.0 `qmmm.mm_charge` pins reused from
`regressions/scf/embedding` (QM forces) and
`regressions/scf/embedding` (MM-site forces). The coupling must add
no error over the bare embedding SCF of esmm-qmmm-01.

### Pins

- QM gradients [Ha/Bohr]: same as `embed_h2o_grad` REFERENCE
- MM gradients [Ha/Bohr]: same as `embed_h2o_mm_forces` REFERENCE
- |Σ F| ≤ 1e-9 eV/Å

### Supersedes

`regressions/multiscale/qmmm_es_h2` (toy tag-list API; deleted with this case).


## qmmm_link_ch3oh

### Physics

Additive electrostatic QM/MM with an **H link atom** on a covalent O–C cut of a
methanol-like fragment (Senn & Thiel, *Angew. Chem. Int. Ed.* **48**, 1198
(2009), DOI 10.1002/anie.200802019).

- QM: RHF/STO-3G on O + H(O) + link H
- MM: C + three methyl H as LJ environment; link C excluded from embedding charges
- Placement: \(\mathbf{r}_H = \mathbf{r}_O + g(\mathbf{r}_C-\mathbf{r}_O)\), \(g=0.709\)

### Gate

Finite `last_qm_energy` for \(g\in\{0.709,0.55\}\);
\(|E_{\mathrm{QM}}(0.709)-E_{\mathrm{QM}}(0.55)| > 10^{-3}\) eV;
\(E_{\mathrm{QM}}(0.709) < -100\) eV (LJ total is not gated — short contacts).


## qmmm_md_conservation

### System

- NVE QM/MM-MD: RHF/STO-3G water (mask `qm`) + two charged LJ MM sites
- Composition: `md::MD` + `VelocityVerlet` + `PairLJCut` (MM–MM) +
  `QmmmElectrostatic` + `set_engine(RHF.predictor(3))`
- `embed_cutoff` large enough that sites stay collected every step

### Gates

1. |Σ **p**| < 1e-8 amu·Å/fs after the run (Newton’s third law — embedding site
   forces close the momentum budget)
2. Total energy finite (SCF-noise floor prevents a tight |ΔE|/N pin at ≤ 60 s;
   O(dt²) Verlet scaling is the design intent, Frenkel & Smit §4.3)

### Citations

- Frenkel & Smit, *Understanding Molecular Simulation*, §4.3
- Senn & Thiel, *Angew. Chem. Int. Ed.* **48**, 1198 (2009) §3

### perf_exempt

No external QM/MM-MD twin wall on the worker host.


## qmmm_pol_h2o

### Physics

Induced-dipole polarizable QM/MM (Applequist / Thole damping). QM = H₂O RHF/STO-3G;
one polarizable MM site on the C₂ axis. Permanent field from QM nuclei;
\(E_{\mathrm{pol}}=-\frac12 k_e\sum_i\boldsymbol{\mu}_i\cdot\mathbf{E}_i^{\mathrm{perm}}\).

Refs: Thompson & Schenter, *J. Phys. Chem.* **99**, 6374 (1995); Thole, *Chem. Phys.* **59**, 341 (1981).

### Gate

Finite energies; \(E_{\mathrm{pol}}< -10^{-4}\) eV; total polarizable energy below fixed-charge `QmmmElectrostatic` by \(\ge 10^{-4}\) eV.


## Reference — electronic structure × molecular mechanics in one driver pass

One `cpu::Evaluate` over one four-atom `Frame` carrying **two energy sources**:

| atoms | role | source | oracle |
|---|---|---|---|
| 0–1 | MM | `cpu::PairLJCut`, He–He at 2.3 Å | the 12-6 closed form at cited ε/σ |
| 2–3 | QM | nested `cpu::scf::RHF`, H₂/STO-3G at 0.7122 Å, 30 Å away | NIST CCCBDB HF/STO-3G H₂ |

**The pin is the SUM.** Each addend is known independently — one analytically,
one from the literature — so

$$\texttt{kEnergy} \;=\; E_{\text{LJ}}(r) \;+\; E_{\text{RHF}}(\mathrm{H_2})$$

is a statement about the *engine's composition contract*, not about either
physics. Before `esmm-contract-05` the five electronic-structure evaluators
**overwrote** `kEnergy` / `kAtom_f*` instead of accumulating, so whichever
source ran first was silently erased and this case could not be written at all.
Run against that code the case reports the QM term alone (§5).

---

### 1. The MM addend — analytic, no fitting

`cpu::PairLJCut` implements the LAMMPS-shaped **shifted** 12-6 potential

$$V(r) = 4\varepsilon\Big[\big(\tfrac{\sigma}{r}\big)^{12} -
\big(\tfrac{\sigma}{r}\big)^{6}\Big] - V(r_c), \qquad
F(r) = \frac{24\varepsilon}{r}\Big[2\big(\tfrac{\sigma}{r}\big)^{12} -
\big(\tfrac{\sigma}{r}\big)^{6}\Big].$$

#### 1.1 Parameters

Lennard-Jones (12,6) **helium**: `ε/k_B = 10.22 K`, `σ = 2.556 Å` — the classic
LJ helium pair of J. de Boer and A. Michels, *Physica* **5**, 945 (1938),
tabulated in Hirschfelder, Curtiss & Bird, *Molecular Theory of Gases and
Liquids* (Wiley, 1954), Table I-A, and still the standard LJ helium in the
quantum-fluid literature. With `k_B = 8.617333262 × 10⁻⁵ eV/K` (CODATA 2018;
exact under the 2019 SI redefinition),

$$\varepsilon = 10.22\ \mathrm{K} \times 8.617333262\times10^{-5}\ \mathrm{eV/K}
= 8.806914593764\times10^{-4}\ \mathrm{eV}.$$

**Why helium and not argon.** The spec sketch used two argon atoms with Rahman's
`ε = 0.0104 eV, σ = 3.4 Å`. That is not realizable here: the QM source sees the
*whole* Frame (there is no QM-region mask yet — §3), and the in-tree STO-3G
table covers **Z = 1…8 only** (`include/atomiverse/cpu/scf/basis_data/sto3g.h`:
"Supported elements: H, He, Li, Be, B, C, N, O"). An argon site — real *or*
ghosted, since a ghost still needs its true-Z basis — throws
`cpu::scf::ShellList: 'STO-3G' has no data for Z=18`. Helium is the noble gas
that both the basis table and the LJ literature cover, and its single s shell is
also the smallest possible perturbation of the QM basis (§3).

#### 1.2 Geometry and the closed form

`r = 2.3 Å`, `r_c = 2.5 σ = 6.39 Å` (hence `σ/r_c = 0.4` exactly).

| quantity | value |
|---|---|
| `σ/r` | 1.111304347826087 |
| `(σ/r)⁶` | 1.883640765489089 |
| `(σ/r)¹²` | 3.548102533412322 |
| `4ε` | 3.522765837505600 × 10⁻³ eV |
| `V(r)` | +5.863509053874139 × 10⁻³ eV |
| `V(r_c) = 4ε(0.4¹² − 0.4⁶)` | −1.437014666705 × 10⁻⁵ eV |
| **`E_LJ = V(r) − V(r_c)`** | **+5.877879200541189 × 10⁻³ eV** |
| **`F_LJ`** | **+4.790254812142471 × 10⁻² eV/Å** (repulsive) |

Measured by the case: `kEnergyPair = 5.877879200541 × 10⁻³ eV`
(−8.7 × 10⁻¹⁸ eV from the closed form — the last bit of the double) and
`|f_x| = 4.790254812142 × 10⁻² eV/Å` (−4.2 × 10⁻¹⁷).

**Why 2.3 Å and not the minimum** `r* = 2^{1/6}σ = 2.869 Å`. At `r*` the force
vanishes, and the force channel is half of what this case pins. 2.3 Å is on the
repulsive wall at `+5.88 meV = 68 K` — a thermally accessible close contact, not
an exotic geometry — and gives *both* a nontrivial energy (23.5× the literature
tolerance, 5.9 × 10⁷ × the contract tolerance) and a nontrivial force
(0.048 eV/Å, 4.8 × 10⁶ × the force tolerance). Its sign is also deliberate:
positive, so the co-bound total is *less* negative than the QM term alone and a
clobbered MM source moves the answer in a printed, fixed direction.

#### 1.3 Only helium carries an LJ site

The per-type constructor `PairLJCut{{{2, 2, ε, σ}}, r_c}` declares one diagonal,
for `Z = 2`. Hydrogen has no diagonal to mix from, so by the documented rule
("a type with no diagonal has no LJ site" — the TIP3P convention) every pair
involving an H gets `ε = 0`. The H–H pair sits 0.7122 Å apart, well inside the
6.39 Å cutoff, and contributes exactly zero — asserted (`mm_f_h == 0`), because
a 12-6 wall at a chemical bond length would otherwise be ~10⁴ eV and drown
everything else in this file.

---

### 2. The QM addend — literature

NIST CCCBDB (NIST Standard Reference Database 101,
<https://cccbdb.nist.gov>), *calculated* HF/STO-3G data for H₂ (¹Σg⁺):
`r_e = 0.712 Å` (0.7122 Å at table precision) and
**`E_total = −1.11751 Hartree`**. The STO-3G basis and that geometry originate
in W. J. Hehre, R. F. Stewart, J. A. Pople, *J. Chem. Phys.* **51**, 2657
(1969), DOI 10.1063/1.1672392. The same pin backs
`regressions/minimizer/geometry`, `regressions/sampling/metadynamics`, and the
unit test `tests/cpu/evaluate/test_evaluate_source_cobinding.cpp`.

Converted with `units::convert`, `−1.11751 Ha = −30.408996243754 eV`. The case
measures `−1.117505884204 Ha = −30.408884247248 eV`, i.e. **4.1 × 10⁻⁶ Ha from
the quotation** — inside the ±5 × 10⁻⁶ Ha implied by five quoted decimals (our
value rounds to `−1.11751`). That quantization, not our SCF (converged to
10⁻¹⁰ Ha), is what sets the absolute tolerance in §4.

**On Szabo & Ostlund.** The spec sketch asked for "Szabo & Ostlund, Table 3.11".
*Modern Quantum Chemistry* (revised first edition, Dover 1996) §3.5 works the
minimal-basis H₂ problem in full and is the textbook treatment of the method
used here, but its worked STO-3G number is quoted at the **experimental**
separation `R = 1.4 a₀ = 0.7408 Å`, which is a different geometry from the
STO-3G optimum used in this case, and the exact table number could not be
verified offline. It is therefore cited as background, **not** as the source of
the asserted digits; the digits are CCCBDB's, at CCCBDB's stated precision.
(Sibling in-tree cases quote "−1.117506 Ha"; that is a six-decimal rendering of
*our own* converged value, which is a golden snapshot and not admissible as the
oracle here.)

---

### 3. Keeping the MM sites out of the QM Hamiltonian

`cpu::scf::RHF` runs on the whole Frame: there is no QM-region selector on the
public surface (`qm_z`-style masking is the campaign's Wave 2). The only public
way to say "these atoms are not QM nuclei" today is `ghost_atoms` — documented
BSSE/counterpoise semantics: **basis functions only, zero nuclear charge, zero
electrons**. The case sets `rhf.ghost_atoms = {0, 1}`, so the SCF solves H₂ and
the He pair contributes two (empty) s functions 30 Å away.

**They are inert, by construction and by measurement.** The most diffuse STO-3G
primitives are α = 0.31364979 a₀⁻² (He) and β = 0.1688554 a₀⁻² (H); their
Gaussian product decays as `exp(−μR²)` with
`μ = αβ/(α+β) = 0.1098 a₀⁻²` and `R = 30 Å = 56.69 a₀`, i.e.
`exp(−352.8) ≈ 10⁻¹⁵³`. The case does not rely on that estimate: a control leg
runs the same RHF on a **bare two-atom H₂ frame** and asserts the ghosted energy
equals it to 10⁻¹⁰ eV (measured: identical, difference 0.00 × 10⁰ eV) and the H
force to 10⁻⁸ eV/Å. A third assertion pins that a ghost site carries **no** QM
force (measured |f| < 10⁻²⁶⁰ eV/Å) — which is exactly why an *overwriting*
gradient write is a total loss of the MM force on those atoms, not a small
perturbation (§5).

This is deliberately **not** QM/MM electrostatic embedding — there is no
coupling between the regions at all. That is the point: a coupled case cannot
have two independently known addends, and this case exists to pin the summation,
not the coupling. Electrostatic embedding is `esmm-qmmm-03`.

---

### 4. Tolerances — two tiers, two different claims

| tier | asserted quantities | tolerance | measured |
|---|---|---|---|
| **literature** | `kEnergy` vs `E_LJ + E_CCCBDB`; `kEnergyElectronic` vs `E_CCCBDB` | **2.5 × 10⁻⁴ eV** (8.2 × 10⁻⁶ relative) | 1.12 × 10⁻⁴ eV |
| **contract** | `kEnergy` vs `kEnergyPair + kEnergyElectronic`; co-bound vs the two sole-source legs; `kEnergyPair` vs the closed form; either binding order | **1 × 10⁻¹⁰ eV** (3 × 10⁻¹² relative) | **0.00 eV** (bit-exact) |
| forces | MM force vs closed form; QM force vs its sole-source leg; antisymmetry; Σf = 0 | **1 × 10⁻⁸ eV/Å** (project FP table, force/exact) | ≤ 4.2 × 10⁻¹⁷ eV/Å |

The literature tier can be no tighter than the ±5 × 10⁻⁶ Ha = 1.4 × 10⁻⁴ eV
quantization of a five-decimal quotation; 2.5 × 10⁻⁴ eV is 2.2× that, and the MM
term it must not hide is 23.5× larger still.

The contract tier carries the weight, and it needs **no** literature precision:
those comparisons are between channels of one run, or between legs of one
binary — the same doubles added in a different order. `+=` makes them agree
bit-for-bit; overwriting makes them disagree by a whole MM energy
(5.9 × 10⁷ tolerances). The chain that closes the absolute claim is

```
kEnergy  ==  E_LJ(closed form) + E_QM(sole-source leg)      [exact,  1e-10 eV]
E_QM(sole-source leg)  ==  E_CCCBDB ± 1.4e-4 eV             [literature]
⇒ kEnergy == E_LJ + E_CCCBDB ± 1.4e-4 eV
```

so every step is pinned by something that is not our own output.

---

### 5. What the case reports under the old contract

`MeanFieldMethod`'s epilogue used to write `frame.meta.get(kEnergy) = …` and
`fx[A] = …`. Under that code, with the MM source bound first:

| channel | shipped (`+=`) | pre-`esmm-contract-05` (`=`) |
|---|---|---|
| `kEnergy` | −30.403006368048 eV | **−30.408884247248 eV** (the QM term alone) |
| `kEnergyPair` | +5.877879 × 10⁻³ eV | +5.877879 × 10⁻³ eV (still written) |
| `kEnergy − kEnergyPair − kEnergyElectronic` | 0 | **+5.88 × 10⁻³ eV** |
| `f_x` on each He | ∓4.790255 × 10⁻² eV/Å | **~10⁻²⁹¹ eV/Å** (the ghosts' own gradient) |

Note the second row: the per-term key survives the clobber, so
"`kEnergyPair` is right" proves nothing — it is the **decomposition invariant**
(row 3) and the total that fail. The force row is the starkest: the MM force is
not perturbed, it is *deleted*.

The case also runs both binding orders. Under the old contract the QM-first
order accidentally passed (the accumulating source happened to run last), which
is precisely why "it worked when I bound them the other way round" was a real
user experience and not a contract.

**Per-term key semantics.** `ZeroEnergy` clears `kEnergy` and every per-term key
in lockstep at `evaluate::Phase::prepare` (orders −1000/−999/−998), and each
source accumulates into both the total and its own term key —
`kEnergyPair` for pair styles, `kEnergyElectronic` for GPW / MFM / PW / AM1 /
RM1 / DFTB2. The honest invariant is

> `kEnergy == Σ per-term + unclassified`

not `kEnergy == Σ per-term`: a `Bias` component accumulates into the total and
owns **no** term key, so its contribution is unclassified. That gap is
pre-existing, deliberately named debt (`esmm-contract-05`, "Out of scope"; the
comment lives at `src/cpu/component/zero.cpp`). This case has no `Bias`
component, so here the remainder is exactly zero and the invariant is asserted
in its strict form.

---

### 6. Cost — and `perf_exempt = true`

Measured on the login node, `OMP_NUM_THREADS` unset, five evaluation passes
(4 legs + the ghost control), each a 2-electron SCF over 2–4 basis functions:

| | value |
|---|---|
| wall time | **0.02 s** |
| ceiling | 60 s (3000× inside) |

Every driver pins `set_threads(1)`, the remedy `regressions/path/chain-of-states`
and `regressions/sampling/metadynamics` needed for the same reason: the `regressions`
target runs binaries with no `OMP_NUM_THREADS`, and on a 48-core login node the
OpenMP fork/join per pass costs orders of magnitude more than two basis
functions of physics. Single-threading is also what makes the bit-exact contract
tier (§4) reproducible — reduction order must not vary.

**`perf_exempt = true`.** There is no external-engine speed twin for this case.
It is an *architecture* case: no engine in the oracle set (PySCF / CP2K /
MetalWalls) exposes "one classical pair style and one SCF method accumulating
into the same energy channel in one pass" as a comparable operation, so a ratio
would compare different things. The physics in it is two textbook numbers whose
cost is microseconds.

---

### 7. What this case pins about the engine

1. **The accumulation contract** (`esmm-contract-05`): every in-plan source
   `+=`s into `kEnergy` / `kEnergy*` / `kAtom_f*`, and the hosting driver owns
   the zeroing. The first in-tree end-to-end assertion that two *heterogeneous*
   sources sum.
2. **Driver-owned zeroing** (`esmm-contract-01`): four `Evaluate` passes run
   over the same Frame in sequence and none of them integrates the previous
   pass's energy or force.
3. **`kEnergyElectronic`**: the electronic share is observable as its own term,
   and the strict decomposition invariant holds when no `Bias` is bound.
4. **Order independence**: `on(phase).add(…, order)` is scheduling, not physics
   — both orders agree bit-for-bit.
5. **A nested `Driver` node as an energy source**: `cpu::scf::RHF` is bound into
   another driver's phase and its `run_nested_erased` entry is the accumulating
   one, while its standalone `run(Frame&)` keeps overwrite semantics (a sole
   author cannot have a co-author) — that split is what the two sole-source legs
   and the co-bound legs exercise together.
6. **`ghost_atoms` as today's only public QM/MM partition**, and its inertness.

### 8. Sources

- J. de Boer, A. Michels, *Physica* **5**, 945 (1938) — LJ(12,6) helium,
  `ε/k_B = 10.22 K`, `σ = 2.556 Å`.
- J. O. Hirschfelder, C. F. Curtiss, R. B. Bird, *Molecular Theory of Gases and
  Liquids*, Wiley, 1954 — Table I-A, LJ parameters of the noble gases.
- J. E. Lennard-Jones, *Proc. R. Soc. Lond. A* **106**, 463 (1924) — the 12-6
  functional form.
- NIST CCCBDB, NIST Standard Reference Database 101,
  <https://cccbdb.nist.gov> — calculated HF/STO-3G total energy and bond length,
  H₂ (¹Σg⁺).
- W. J. Hehre, R. F. Stewart, J. A. Pople, *J. Chem. Phys.* **51**, 2657 (1969),
  DOI 10.1063/1.1672392 — STO-3G; H₂ `r_e = 0.712 Å`.
- S. F. Boys, F. Bernardi, *Mol. Phys.* **19**, 553 (1970) — counterpoise /
  ghost (basis-only) sites, the semantics `ghost_atoms` implements.
- A. Szabo, N. S. Ostlund, *Modern Quantum Chemistry*, revised 1st ed., Dover,
  1996 — §3.5, minimal-basis H₂ (background; see §2 for why it is not the pin).
- CODATA 2018 / SI 2019 — `k_B = 8.617333262 × 10⁻⁵ eV/K` (exact).

## Borrowed engine history

The `qmmm_es_h2o_pyscf` section retains its external energy/force pins and
also compares RHF ASPC evolution with and without initial-force, trial and
failed evaluations inserted between accepted geometries. It checks iteration
counts, energy and full force vectors, and reuses the same borrowed engine
through another parent Runtime. The coupling passes the parent's execution
context to the private QM Frame; the electronic stage plan borrows that
Runtime for each evaluation. Nonconverged evaluations do not scatter results
or commit ASPC/accepted-density history. CPMD and XL-BOMD are explicitly
unsupported through this QM/MM entry.

### Full mechanical benchmark

From the repository root with Atomiverse, PySCF and OpenMM installed, run

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m benchmarks.compare.qmmm-mechanical-openmm.full
```

The default cluster contains eight STO-3G water units after capping.
One H is a link to a classical parent. Sites occupy a 3.1 Å grid with
seeded displacements of up to 0.12 Å per axis to avoid reflection planes.
Use `--waters` to size the QM calculation. Each alternation includes setup,
the vacuum gradient, projection, both cross groups and the virial. The
driver time excludes Python input construction. Both solvers use a
1e-12 Ha energy threshold, a 1e-6 residual threshold and no density test.
The reference uses PySCF RHF and OpenMM Reference as in the small replay.
