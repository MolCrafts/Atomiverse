# md/thomas-fermi

One case; every section below is run by `atv_regressions --case md/thomas-fermi` and keeps its own oracle record.


## Reference — Thomas–Fermi finite metallicity electrode (gold capacitor toy)

oracle: metalwalls
oracle_version: MetalWalls git **c8ad175d** (release branch, 2026-06-18), binary
`/nobackup/proj/.../work/opt/metalwalls/mw`, run `mpirun -n 1 mw`
oracle_inputs: `tools/metalwalls_oracle/inputs/metalwalls/thomas-fermi-electrode/mw_twin/`
verdict: **repinned** — the wave-1..5 pin was a self-golden and was 6.13 % high.

### Science

Thomas–Fermi electrode metallicity (map **E7**): Scalfi, Dufils, Reeves,
Rotenberg, Salanne, *J. Chem. Phys.* **153**, 174704 (2020),
DOI [10.1063/5.0028232](https://doi.org/10.1063/5.0028232) (arXiv:1910.13341).
**Not** available as a LAMMPS ELECTRODE feature (perfect conductor only) →
oracle binds to **MetalWalls**.

MetalWalls implements it in `src/thomas_fermi.f90` as a diagonal add to the
elastance (Hessian) in atomic units,

```fortran
gradQ_V(i,i) = gradQ_V(i,i) + fourpi_ltfsquarei / voronoii   ! 4π l_TF² / v_i
h            = h + fourpi_ltfsquarei * 0.5 * q(i)**2 / voronoii
```

Atomiverse writes the same thing in metal units (`k_e = units::coulomb`,
`d = 1/v`), `src/cpu/dynamics/const_pot_bo.cpp`:

\[
A_{ii}\;\mathrel{+}= 4\pi\,k_e\,l_{\mathrm{TF}}^{2}\,d .
\]

The two are the *same* expression: \(4\pi l^2/v\) [Ha/e²] with \(l,v\) in bohr
times 27.2114 eV/Ha equals \(4\pi k_e l^2/v\) [eV/e²] with \(l,v\) in Å, because
\(1\,\mathrm{Ha}\cdot a_0 = 14.3996\ \mathrm{eV\,Å}\). Perfect metal is
\(l_{\mathrm{TF}}=0\) (MetalWalls skips the term when `ltf <= 0`).

### System (gold capacitor toy)

Empty parallel-plate capacitor (no electrolyte):

| Quantity | Atomiverse (eV, Å, V) | MetalWalls twin (Ha, bohr, e) |
| --- | --- | --- |
| Au lattice \(a_0\) | 4.07 Å | — |
| Site density \(d = 4/a_0^3\) | 0.059330329963 Å⁻³ | `voronoi_volume 113.741732075823890` bohr³ = \(1/d\) |
| Plane spacing \(a_0/2\) | 2.035 Å | — |
| Planes per electrode | 3 (1 site per plane, all at \(x=y=0\)) | 3 `Au1` + 3 `Au2` |
| \(L_x = L_y\) | 4.07 Å | 7.691185327226886 bohr |
| \(L_z\) | 80 Å | 151.178089970061620 bohr (`num_pbc 2` ⇒ z aperiodic) |
| First-plane gap | 20.0 Å | — |
| \(\Psi_{\mathrm{bot}},\Psi_{\mathrm{top}}\) | 0 V, 1 V | `potential 0.0`, `potential 0.03674932217565499` Ha/e |
| Gaussian \(\eta = 1/0.56\) | 1.785714285714 Å⁻¹ | `charge gaussian 0.944959305183928` bohr⁻¹ |
| \(l_{\mathrm{TF}}\) | 0 and 2.0 Å | `thomas_fermi_length` 0.0 and 3.779452249251540 bohr |
| Electroneutrality | `electroneutrality = true` | `charge_neutrality true` |
| Solver | dense Cholesky + projector | `electrode_charges matrix_inversion` |

Atom \(z\) [Å]: bot `{5.0, 7.035, 9.07}`, top `{29.07, 31.105, 33.14}`
(types 1 / 2) → bohr `{9.448630623128851, 13.294223286742294,
17.139815950355736}` and `{54.934338442871145, 58.779931106484582,
62.625523770098027}`.

Conversions used (explicit, no library): 1 bohr = 0.529177210903 Å,
1 Ha = 27.211386245988 eV, so 1 V = 1/27.211386245988 = 0.03674932217565499 Ha/e
and \(\eta\,[\mathrm{bohr}^{-1}] = \eta\,[\mathrm{Å}^{-1}]\times 0.529177210903\).
`voronoi_volume` \(= a_0^3/4 = 16.854785750\ \mathrm{Å^3} = 113.741732076\
\mathrm{bohr^3}\) — which reproduces MetalWalls' own gold value
`113.74173222606741` from `example/thomas-fermi-gold-capacitor`, an independent
check that the two codes mean the same thing by "atomic density".

MetalWalls needs ≥ 2 mobile non-electrode atoms (velocity init removes the COM
velocity; with one mobile ion that zeroes the kinetic energy and the rescale
factor becomes `sqrt(T/0)`). The twin therefore carries two `Xx` probes with
`charge point 0.0`, which enter neither the RHS, nor `total_ions_charge`, nor
the elastance — the capacitor stays empty.

### Raw MetalWalls output (verbatim)

`mw_twin` with `thomas_fermi_length 0.0` — `total_charges.out`:

```
## Total charges on electrodes in atomic unit
## ------------------------------------------
## Charge:   1 au = 1.602176565e-19 C = 1 e
      +0 -4.354124119406108E-003 +4.354124119406114E-003
```

`charges.out` (per site, bottom plane 1→3, top plane 4→6):

```
-2.142725238543552E-004
-5.786374304750878E-004
-3.561214165076665E-003
+3.561214165076682E-003
+5.786374304750617E-004
+2.142725238543711E-004
```

`energies_breakdown.out` (`Hamiltonian / Potential / Coulomb / Thomas-Fermi`):

```
      0   2.770123908402422E-003  -8.000555502842363E-005  -8.000555502842363E-005   0.000000000000000E+000
```

`mw_twin` with `thomas_fermi_length 3.779452249251540` (= 2 Å):

```
      +0 -3.707555065364344E-003 +3.707555065364343E-003
```

```
-7.494127825241582E-004
-1.061846055705252E-003
-1.896296227134934E-003
+1.896296227134934E-003
+1.061846055705251E-003
+7.494127825241580E-004
```

```
      0   2.782004395640317E-003  -6.812506779052898E-005  -7.646570025981265E-005   8.340632469283672E-006
```

#### Conversion of the MW numbers

**Charge needs no conversion.** MetalWalls' atomic unit of charge *is* the
elementary charge (its own header: `1 au = 1.602176565e-19 C = 1 e`), so
\(Q_{\mathrm{top}}\) is directly the Atomiverse `total_charge(1)` in e. All the
unit work is on the **inputs** (table above).

**Capacitance** does need one. MetalWalls' \(\Delta\Psi\) is 0.03674932217565499
Ha/e, so

\[
C_{\mathrm{MW}}=\frac{4.354124119406114\times10^{-3}\,e}
{3.674932217565499\times10^{-2}\,\mathrm{Ha}/e}
=1.184816\times10^{-1}\ e^2/\mathrm{Ha},
\]

and \(1\,e^2/\mathrm{Ha} = (1/27.211386245988)\,e^2/\mathrm{eV} = 3.674932\times
10^{-2}\ e/\mathrm{V}\), giving
\(C = 1.184816\times10^{-1}\times3.674932\times10^{-2} = 4.354124\times10^{-3}\
e/\mathrm{V}\) — identical to \(|Q|\) because the twin's \(\Delta\Psi\) is
exactly 1 V by construction. (Dimensional sanity: e/V = e²/eV; dividing a charge
by a potential *must* leave one power of e over energy, which it does.)

**Thomas–Fermi energy** as an independent check of the convention:
\(E_{\mathrm{TF}} = \sum_i (4\pi l^2/2v)\,q_i^2\) with \(l = 3.779452249\) bohr,
\(v = 113.741732076\) bohr³ gives \(4\pi l^2/2v = 0.789050\) and
\(\sum q_i^2 = 1.0570148\times10^{-5}\), i.e. \(8.3404\times10^{-6}\) Ha —
matching MW's printed `8.340632469283672E-006` Ha (= \(2.2696\times10^{-4}\) eV).

**Electrostatic energy** cross-check: for a capacitor at fixed \(\Psi\) the
printed potential energy is the grand potential \(-\tfrac12\Psi Q\):
\(-\tfrac12\times3.674932\times10^{-2}\times4.354124\times10^{-3} =
-8.0004\times10^{-5}\) Ha vs MW's `-8.000555E-005` Ha.

### What changed and why (old pin vs new pin)

| \(l_{\mathrm{TF}}\) [Å] | old pin \(Q_{\mathrm{top}}\) [e] | **MetalWalls c8ad175d** [e] | relative |
| --- | --- | --- | --- |
| 0.0 | 4.620945546104e−03 | **4.354124119406114e−03** | **+6.128 %** |
| 2.0 | 3.934601758679e−03 | **3.707555065364343e−03** | **+6.124 %** |

The old pin came from
`tools/metalwalls_oracle/.../pin_gold_cap.py`, a Python script that
**re-implemented `ConstPotBO::build_matrix_`'s truncated \(xy\)-image sum at
`xy_image_range = 40`**. It was a golden snapshot of Atomiverse's own numerics
wearing an oracle's name, so it agreed to ~1e−12 by construction and could not
detect the error. That script is deleted; the pin is now MetalWalls output.

**The discrepancy is truncation, not physics.** `ConstPotBO`'s elastance is a
direct square-image lattice sum truncated at half-range \(R\); the exact
2D-periodic answer (MetalWalls `num_pbc 2`, Ewald) is the \(R\to\infty\) limit.
Each pair misses a lattice tail
\(\int_{RL}^{\infty}2\pi\rho\,\mathrm{d}\rho\,[\,(\rho^2+z^2)^{-1/2}-\rho^{-1}]/A
\simeq -\pi z^2/(R L A)\), i.e. the error decays only as \(O(1/R)\) and grows as
\(z^2\). This toy has a 20 Å gap over a 4.07 Å lateral cell (\(z/L\approx 6\)),
which is the worst possible ratio, so \(R=40\) is 6 % off:

```
l_tf = 0.0 A     MetalWalls c8ad175d Q_top = 4.354124119406e-03 e
  truncated R=   40  Q_top=4.620945546104e-03 e  (+6.1280 % vs MW)
  truncated R=  160  Q_top=4.417905982930e-03 e  (+1.4649 % vs MW)
  truncated R=  320  Q_top=4.385778337944e-03 e  (+0.7270 % vs MW)
  truncated R=  640  Q_top=4.369898601631e-03 e  (+0.3623 % vs MW)
  truncated R= 1280  Q_top=4.362004736725e-03 e  (+0.1810 % vs MW)
  truncated R= 2560  Q_top=4.358069301166e-03 e  (+0.0906 % vs MW)
  2D Ewald (exact, alpha-independent)  4.354141528379e-03 e  (+0.0004 % vs MW)

l_tf = 2.0 A     MetalWalls c8ad175d Q_top = 3.707555065364e-03 e
  truncated R=   40  Q_top=3.934601758679e-03 e  (+6.1239 % vs MW)
  truncated R=  640  Q_top=3.721124876667e-03 e  (+0.3660 % vs MW)
  truncated R= 1280  Q_top=3.714340036935e-03 e  (+0.1830 % vs MW)
  2D Ewald (exact, alpha-independent)  3.707577384657e-03 e  (+0.0006 % vs MW)
```

(`tools/metalwalls_oracle/inputs/metalwalls/thomas-fermi-electrode/tf_lattice_convergence.py`;
the "2D Ewald" column is a third, independent implementation — real-space erfc +
reciprocal `erfcx` + the \(k=0\) slab term — which lands on MetalWalls to 4e−6
relative and confirms both codes, not just one.)

**Atomiverse's model is correct.** The Gaussian elastance
(\(\eta_{ij}=\eta_i\eta_j/\sqrt{\eta_i^2+\eta_j^2}\), self
\(k_e\eta\sqrt{2/\pi}\)), the TF hardness, the sign convention
(\(\Psi_{\mathrm{top}}=+1\)V ⇒ \(Q_{\mathrm{top}}>0\)) and the
\(S=A^{-1}-A^{-1}\mathbf{1}\mathbf{1}^\mathsf{T}A^{-1}/(\mathbf{1}^\mathsf{T}A^{-1}\mathbf{1})\)
neutrality projector all agree with MetalWalls exactly — the projector is
literally the same algebra as `MW_matrix_inversion::solve`. Only the lattice-sum
truncation differed. The **ratio** \(C(l_{\mathrm{TF}}{=}2)/C(0)\) was already
right to 4e−5 (0.851471 old pin vs 0.851504 MW) because the truncation error is
very nearly a common factor on the whole elastance — which is exactly why a
dual-gate-only test never caught it.

**Regression change:** `xy_image_range` 40 → **1280**. That is `ConstPotBO`'s
*convergence knob*, not a property of the system, and the tolerance was **not**
touched (still 1 %). At R = 1280 Atomiverse sits 0.18 % from MetalWalls.

### What Atomiverse asserts

Public API: `cpu::md::ConstPotBO` members `l_tf`, `site_density`,
`capacitance()`; still a Component on `md::Phase::pre_force`.

| Check | Tol |
| --- | --- |
| \(\lvert\sum Q_i\rvert\) | \(\le 10^{-10}\) e |
| \(Q_{\mathrm{top}}(l_{\mathrm{TF}}=0)\) vs MW | **≤ 1%** rel |
| \(Q_{\mathrm{top}}(l_{\mathrm{TF}}=2)\) vs MW | **≤ 1%** rel |
| \(C(l_{\mathrm{TF}}=2) < C(l_{\mathrm{TF}}=0)\) | exact |
| \(C\) dual-gate vs MW at both \(l_{\mathrm{TF}}\) | **≤ 1%** rel |
| \(\mathrm{sign}(Q_{\mathrm{top}})=+1\) at \(\Delta\Psi=+1\) V | exact |
| `kAtom_charge` write-back sum == `total_charge(1)` | \(10^{-12}\) e |

### Perf

```
perf_exempt: false
ratio_atv_over_oracle: 4.4
within_10x: yes
```

Same system, same answer, single rank each, `/usr/bin/time` wall clock,
`OMP_NUM_THREADS=1`:

| | wall | per elastance solve |
| --- | --- | --- |
| MetalWalls `mpirun -n 1 mw`, `mw_twin/ltf2` (1 solve) | 0.24 / 0.20 / 0.19 s | **0.20 s** |
| `reg_thomas-fermi-electrode` at `xy_image_range = 1280` (4 solves) | 3.54 s | **0.885 s** |

\(\Rightarrow\) `ratio_atv_over_mw = 4.4`. The gap is algorithmic and expected:
MetalWalls sums the 2D-periodic elastance by Ewald (converged, \(k_{\max}=14\)
here), while Atomiverse evaluates \(21\times2561^2 \approx 1.4\times10^{8}\)
`erf` images per solve just to reach 0.18 %. Atomiverse's 3.54 s is essentially
all lattice sum (≈6 ns per image term, no measurable fixed overhead), whereas
MetalWalls' 0.20 s is dominated by MPI startup and I/O — so the ratio *flatters*
Atomiverse and the true kernel gap is larger. Closing it means giving
`ConstPotBO` a 2D Ewald elastance; the truncated sum is the foothold and the
\(O(1/R)\) tail above is the argument for replacing it.

### Repro (offline only — never ctest)

```bash
## oracle
cp tools/metalwalls_oracle/inputs/metalwalls/thomas-fermi-electrode/mw_twin/data.inpt /tmp/tf/
sed 's/@LTF@/0.0/' .../mw_twin/runtime.inpt > /tmp/tf/runtime.inpt   # or 3.779452249251540
module load buildenv-gcc/2026.03-mpich
export LD_LIBRARY_PATH="$LIBRARY_PATH:$LD_LIBRARY_PATH"
cd /tmp/tf && mpirun -n 1 /path/to/metalwalls/mw    # -> total_charges.out

## convergence diagnosis
python3 tools/metalwalls_oracle/inputs/metalwalls/thomas-fermi-electrode/tf_lattice_convergence.py
```


## voronoi-volume-tf

oracle: metalwalls
oracle_version: MetalWalls release 20.05, git **c8ad175d** (release branch,
2026-06-18), binary at
`/nobackup/proj/disk/teoroo/personal/jicli594/work/opt/metalwalls/mw`
oracle_kind: real binary (re-pinned 2026-07-29; supersedes the wave-5
`pin_voronoi_tf.py` self-golden)

### Physics

Thomas–Fermi electrode metallicity with **per-site Voronoi volume** as the
local volume that enters the TF diagonal correction (Scalfi et al., J. Chem.
Phys. **153**, 174704 (2020); MetalWalls `voronoi_volume` species keyword).
ATV: `ConstPotBO::site_volume` + `cpu::VoronoiVolume` for geometry-derived
\(v_i\).

### Python geometry replay

MetalWalls takes the site volume as input. Check the geometry independently
with two closed forms. Translation symmetry partitions each conventional
FCC cell into four equal shares of a³/4. A 2×2×2 cell at a = 4.07 Å has
32 sites. In a periodic 10×4×4 Å box the sites (0,2,2), (2,2,2), (5,2,2)
have cyclic gaps 2, 3, 5 Å. The bisectors give each site half of each
adjacent gap times the transverse area of 16 Å².

From the repository root with the MD extension installed, reproduce the
pins and replay `atomiverse.VoronoiVolume().volumes(frame)` with

```sh
python3 - <<'PY'
from decimal import Decimal
from platform import python_version

a = Decimal("4.07")
gaps = (2, 3, 5)
volumes = [(gaps[i - 1] + gap) * (16 // 2) for i, gap in enumerate(gaps)]
print("Python", python_version(), "closed-form geometry")
print("FCC sites", 4 * 2**3, "site_A3", a**3 / 4, "box_A3", (2 * a)**3)
print("unequal_A3", *volumes, "box_A3", sum(gaps) * 16)
PY
python3 -m pytest -q python/tests/{test_voronoi_volume,test_cuda_voronoi_volume}.py
```

```text
Python 3.12.3 closed-form geometry
FCC sites 32 site_A3 16.85478575 box_A3 539.353144
unequal_A3 56 40 64 box_A3 160
```

Require positive volumes, every FCC site within 1e-9 relative and each
box sum within 1e-10 relative (zero absolute tolerance). Each unequal
site must match within 1e-9 Å³ absolute for all six row permutations.

### Device geometry replay

Use `VoronoiVolume(device="cuda").volumes(frame)` on the same inputs.
Check every site against CPU at 1e-9 relative with zero absolute tolerance,
including a shuffled FCC cell, distorted FCC and an irregular rectangular
cell (seeds and coordinates in `test_cuda_voronoi_volume.py`). For a negative
control move the middle slab site to 2.1 Å. The volumes become 56.8, 40
and 63.2 Å³, so the original per-row check fails while the sum stays 160 Å³.

A CUDA block builds one cell. Periodic bins supply image displacements
\(d\) within an expanding radius, initially \(\sqrt{3}\) times the mean spacing
\((V/N)^{1/3}\) or the coincidence threshold, whichever is larger. This starts
at the diagonal of an equal-volume cube to limit the number of candidate
planes in compact cells. Within
the self-image cuboid, an image with any component at or beyond a full period
is dominated by the image one period closer on that axis. Thus one wrap
per axis suffices. After clipping, if the largest vertex norm is \(R\),
a distance of at least \(2R\) implies \(d\cdot p\le |d|^2/2\) throughout
the cell. Otherwise double the search radius up to the box diagonal.

Each thread intersects a candidate face with the other half-spaces.
Eliminate the coordinate with largest absolute normal component \(|d_k|\).
For projected polygon area \(A\), the pyramid volume is
\(A |d|^2/(6 |d_k|)\), since the area scale is \(|d|/|d_k|\) and the
height is \(|d|/2\). Sum these volumes across the block. For \(K\) planes
and at most \(M\) vertices per polygon, one pass costs \(O(K^2 M)\)
per cell plus bin traversal. The grid uses linear storage. Fixed scratch
holds 512 planes per cell and 64 vertices per face. Overflowing cells
enter a device queue. Retry blocks share a reusable arena, initially with
1024 planes and 128 vertices per face per block. Only unresolved rows
advance to the next queue as capacities quadruple up to the geometric
bounds. The final tier can hold six box planes
plus at most eight images per other site (two choices per axis). A plane
adds at most one vertex to a convex polygon starting from four corners.
No cap point list is needed because each face is clipped independently.

### Geometry (matched twin of `thomas-fermi-electrode`)

Empty Au capacitor: 3+3 collinear sites, \(a_0 = 4.07\) Å, plane spacing
\(a_0/2\), gap 20 Å, \(\Delta\Psi = 1\) V, \(\eta = 1/0.56\) Å⁻¹,
`charge_neutrality true`, `num_pbc 2`.

Twin inputs (templates with `@LTF@` / `@VORONOI@`):
`tools/metalwalls_oracle/inputs/metalwalls/voronoi-volume-tf/mw_twin/`.

| case | `thomas_fermi_length` [bohr] | `voronoi_volume` [bohr³] |
| ---- | --------------------------- | ------------------------ |
| perfect metal | 0 | \(a_0^3/4\) (unused at \(l_{\mathrm{TF}}=0\)) |
| TF bulk \(v\) | \(2\,\mathrm{Å}/a_0\) = 3.779452249251540 | 113.741732075823890 |
| TF half \(v\) | same | 56.870866037911945 |

### Pin (numbers MetalWalls printed)

From `total_charges.out` step 0 (`|Q_top|` column):

| case | \(Q_{\mathrm{top}}\) [e] |
| ---- | ------------------------- |
| \(l_{\mathrm{TF}}=0\) | **4.354124119406114×10⁻³** |
| \(l_{\mathrm{TF}}=2\) Å, \(v=a_0^3/4\) | **3.707555065364343×10⁻³** |
| \(l_{\mathrm{TF}}=2\) Å, \(v=a_0^3/8\) | **3.321360199637453×10⁻³** |

These match the real-binary `thomas-fermi-electrode` re-pin for the
fixed-density perfect-metal / TF cases. Halved Voronoi volume hardens the
diagonal and lowers \(Q\) (metallicity ordering).

### Superseded self-golden

Wave-5 pins \(4.6209\times10^{-3}\) / \(3.9346\times10^{-3}\) /
\(3.5099\times10^{-3}\) came from `pin_voronoi_tf.py`, a numpy transcription
of ATV's own truncated elastance at `xy_image_range = 40` — **~6.13 % high**
vs the real binary (same defect as the pre-repin `thomas-fermi-electrode`
numbers; see [oracle-pin-provenance.md](https://github.com/MolCrafts/Atomiverse/blob/78e444926ce90bfb51985d702f1ecd644ab5c866/.claude/notes/oracle-pin-provenance.md)).

### Assertions

| check | tolerance |
| ----- | --------- |
| FCC Voronoi \(v_i = a_0^3/4\) | 1e-9 rel (geometry) |
| \(Q_{\mathrm{top}}\) vs MW pins above | 1 % rel |
| \(Q(v) = Q(d=4/a_0^3)\) self-consistency | 1e-10 rel |
| \(C(v/2) < C(v) < C(l_{\mathrm{TF}}=0)\) | ordering |

`xy_image_range = 1280` so the truncated image sum approaches MW's 2D-Ewald
elastance (same treatment as the TF re-pin).

### Perf

`perf_exempt` — tiny elastance; wall ratio would measure Ewald setup.
EOF
