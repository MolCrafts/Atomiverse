# Thomas–Fermi electrode metallicity

**Thomas–Fermi (TF) electrode metallicity** gives constant-potential electrodes
a finite screening length \(l_{\mathrm{TF}}\): it hardens the diagonal of the
Gaussian electrode elastance so the metal is imperfect, lowering the induced
charge and the integral capacitance at fixed potential difference. Perfect
metal is recovered at \(l_{\mathrm{TF}}=0\).

The public surface is the constant-potential component `cpu::md::ConstPotBO`
(see [constant-potential electrodes](md-constant-potential.md#const-pot-bo-parallel-plate)),
mounted on `cpu::md::MD` with `set_observer_ref` at `md::Phase::pre_force`,
with `set_thomas_fermi(l_tf, hardness)`, where `l_tf` is in Å and the second
argument is either one global site density [1/Å³] or the per-row Voronoi
volumes [Å³], and the result
accessors `total_charge(e)` and `capacitance()`. Per-site volumes come from the
[periodic tessellation](#voronoi-volume-tf) of a bulk snapshot. `l_tf > 0` with a zero density or without
volumes throws.

## Screening an open-z slab

In Python, configure `atv.md.ConstPotBO` before `MD.set_observer` as in the
[open-z example](md-constant-potential.md#open-z-ewald-cell). Both constructors
accept `bo.set_thomas_fermi(l_tf=0.5, site_density=1/16)` or
`bo.set_thomas_fermi(l_tf=0.5, site_volume=volumes)`. Each call replaces
the previous choice. Read it back with `bo.l_tf`, `bo.site_density` and
`bo.site_volume`. A zero length restores perfect-metal behavior.

In C++, if MD borrows the solver with `sim.set_observer_ref(bo)`, you can
change screening between runs. Call `sim.run(frame, 0)` to refresh charges
and forces on the same Frame without advancing time. A run with steps
refreshes them before its first half kick.

For nonzero screening, give a finite positive density or one volume per
owned input row. Electrode volumes must be finite and positive.
They follow atom tags across sorts and stay fixed when sites move. Ion
entries are ignored. The slab adds \(h_i=4\pi k_e l_{\mathrm{TF}}^2/v_i\)
to each diagonal before the neutral solve. Its stored energy includes
\(\tfrac12\sum_i h_i Q_i^2\). Fixed volumes contribute no explicit force
or virial. Add `atv.md.ChargingWork` once with the same types and potentials
to obtain the fixed-voltage potential \(U-\Psi^T Q\). Integral capacitance
is reported as zero at zero bias.

## Finite-image examples

Both examples use the same empty gold capacitor:
[`thomas-fermi-electrode`](#thomas-fermi-electrode) pins the induced charge and
capacitance with a global site density, and
[`voronoi-volume-tf`](#voronoi-volume-tf) pins the Voronoi tessellation and the
per-site-volume form.

Record of the comparison with the reference program: [`regressions/md/thomas-fermi/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/thomas-fermi).

## Two-site capacitor in Python {#python-screening}

Use `atv.md.ConstPotBO(eta)` for finite-cell screening. Here the two
electrodes are 4 Å apart in vacuum, with Gaussian width 1.2 Å⁻¹ and
potentials −0.5 and 1.5 V. A zero-step run solves for the initial charges.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
atoms = molpy.Block()
for axis in "xy":
    atoms.insert(axis, np.full(2, 20.0))
atoms.insert("z", np.array([18.0, 22.0]))
atoms.insert("tag", np.array([42, 17], dtype=np.int32))
atoms.insert("type_id", np.array([1, 2], dtype=np.uint32))
atoms.insert("mass", np.ones(2))
atoms.insert("charge", np.zeros(2))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(40.0)
atv.units.annotate(frame, "metal")

bo = atv.md.ConstPotBO(eta=1.2)
bo.add_electrode(1, -0.5)
bo.add_electrode(2, 1.5)
bo.set_thomas_fermi(l_tf=0.75, site_volume=[10.0, 25.0])
sim = atv.md.MD(dt=0.001, units="metal")
sim.set_observer(bo)
sim.set_evaluator(atv.md.FixEfield(0, 0, 0))
sim.run(frame, 0)

print(bo.total_charge(1))  # +0.05776288 e on the second registered electrode
print(bo.capacitance)  # 0.02888144 e/V
```

The volumes are static. Supply one entry in Å³ per owned atom in the
input frame, including a placeholder such as zero for every non-electrode
row. Here tag 42 gets 10 Å³ and tag 17 gets 25 Å³. Internal sorting keeps
each volume with its tag. Supply each new list in the row order of the
next `sim.run`, even when reusing the same Frame. For example, if you
reverse the rows to tags 17 and 42, use
`bo.set_thomas_fermi(0.75, site_volume=[25.0, 10.0])` to keep the same
assignment. For a common volume of 16 Å³, replace the setter call with
`bo.set_thomas_fermi(l_tf=0.75, site_density=0.0625)` (density in Å⁻³).
Each call replaces the previous setting. If the solver is already attached,
call `sim.run(frame, 0)` again to refresh charges and forces without
advancing time. Read the setting back through `bo.l_tf`,
`bo.site_density` and `bo.site_volume`. The volume list is a copy.

The screening length must be finite and nonnegative in Å. Zero restores a
perfect metal. Positive screening requires a finite positive density or a
nonempty volume list. The setter checks these conditions immediately.
At run time the solver checks the list length and requires finite positive
volumes on electrode rows. The same input rules apply to the four-argument
open-z slab constructor.

## Physics

Scalfi, Dufils, Reeves, Rotenberg, Salanne, *J. Chem. Phys.* **153**, 174704
(2020), DOI [10.1063/5.0028232](https://doi.org/10.1063/5.0028232)
(arXiv:1910.13341). The semiclassical TF self-energy is per-site,

\[
U_{\mathrm{TF}} = \sum_i \frac{l_{\mathrm{TF}}^2}{2\,\epsilon_0\,v_i}\,q_i^2
\quad\Rightarrow\quad
A_{ii}\;\mathrel{+}=\; 4\pi\,k_e\,\frac{l_{\mathrm{TF}}^{2}}{v_i}
\;=\; 4\pi\,k_e\,l_{\mathrm{TF}}^{2}\,d \quad (v_i = 1/d),
\]

in metal units (\(e\), Å, eV; \(k_e =\) `units::coulomb`,
14.399645 eV·Å/e²), with \(v_i\) the Voronoi volume of electrode atom \(i\) or \(d\) the
site number density. Larger \(l_{\mathrm{TF}}\) or smaller \(v_i\) increases
\(A_{ii}\), reduces the induced electrode charge at fixed \(\Delta\Psi\), and
therefore **lowers** the integral capacitance \(C=|Q|/|\Delta\Psi|\).

The underlying BO solve is the perfect-metal one
([`const-pot-bo-parallel-plate`](md-constant-potential.md#const-pot-bo-parallel-plate)):
Siepmann–Sprik Gaussian electrode charges of width \(\eta\), 2D \(xy\) lattice
images for planar PBC, optional electroneutrality projector

\[
Q = \Bigl(A^{-1} - \frac{A^{-1}ee^{\mathsf T}A^{-1}}{e^{\mathsf T}A^{-1}e}\Bigr)(\Psi - b)
\]

so \(\sum_i Q_i = 0\). Both sections have **no electrolyte** (\(b=0\)): an
empty vacuum capacitor.

## Reference

**MetalWalls** release 20.05, git `c8ad175d`: its per-site term
\(4\pi l_{\mathrm{TF}}^2/v\) is the atomic-unit form of the
Scalfi model, identical to Atomiverse's diagonal shift in metal units. The
inputs are twins (`num_pbc 2`, `electrode_charges matrix_inversion`,
`charge_neutrality true`); pins are `total_charges.out` verbatim. MetalWalls'
atomic unit of charge is e, so only the inputs are converted (Å→bohr,
V→hartree/e, Å⁻¹→bohr⁻¹).

## Common system — gold capacitor toy

Empty parallel-plate capacitor (no electrolyte):

| Quantity | Value |
| -------- | ----- |
| Au lattice \(a_0\) | 4.07 Å |
| Site density \(d = 4/a_0^3\) | **0.059330329963** Å⁻³ |
| Plane spacing \(a = a_0/2\) | 2.035 Å |
| Planes per electrode | 3 (1 site per plane at cell centre) |
| \(L_x = L_y\) | \(a_0 = 4.07\) Å |
| First-plane gap \(L\) | 20.0 Å |
| \(\Psi_{\mathrm{bot}},\Psi_{\mathrm{top}}\) | 0 V, 1 V (\(\Delta\Psi=1\) V) |
| Gaussian \(\eta = 1/0.56\) | **1.785714285714** Å⁻¹ (MetalWalls \(w=0.56\) Å) |
| 2D \(xy\) image half-range | 1280 (convergence knob — see below) |
| Electroneutrality | on |
| Box \(L_z\) | 80 Å (electrode path uses 2D \(xy\) images only) |

Atom \(z\) [Å]: bot `{5.0, 7.035, 9.07}`, top `{29.07, 31.105, 33.14}`
(types 1 / 2). Six Au sites total.

```cpp
constexpr double kEta = 1.0 / 0.56;              // [1/Å]
constexpr double kA0 = 4.07;                     // [Å]
constexpr double kD = 4.0 / (kA0 * kA0 * kA0);   // site density [1/Å³]
constexpr double kPlane = kA0 / 2.0;
constexpr double kLGap = 20.0;

cpu::Frame gold_capacitor() {
    cpu::Frame f(6);
    const double z_surf_bot = 5.0 + 2.0 * kPlane;
    const double z_surf_top = z_surf_bot + kLGap;
    const double z[6] = {
        z_surf_bot - 2.0 * kPlane, z_surf_bot - kPlane, z_surf_bot,
        z_surf_top, z_surf_top + kPlane, z_surf_top + 2.0 * kPlane,
    };
    const int typ[6] = {1, 1, 1, 2, 2, 2};
    for (int i = 0; i < 6; ++i) {
        f.span(kAtom_z)[i] = z[i];           // x = y = 0, q = 0
        f.span(kAtom_type)[i] = typ[i];
        f.span(kAtom_mass)[i] = 196.966553;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.box = cpu::Box::orthorhombic(kA0, kA0, 80.0);
    return f;
}

// One BO solve: ConstPotBO bound on MD (default pre_force order −50).
void solve_once(cpu::Frame& frame, cpu::md::ConstPotBO& conp) {
    cpu::md::MD sim;
    sim.set_units("metal");
    sim.set_neighbor(cpu::NeighborList<>{12.0, 0.5});
    sim.set_evaluator(cpu::PairCoulCut{12.0});
    sim.set_integrator(cpu::md::VelocityVerlet{0.0});
    sim.set_observer_ref(conp);
    sim.build();
    sim.run(frame, 1);
}
```

### The image range is a convergence knob, not a system property

The one-argument `ConstPotBO(eta)` builds \(A\) as a direct square-image lattice sum truncated at
half-range \(R\). The exact 2D-periodic elastance (MetalWalls `num_pbc 2`,
Ewald) is the \(R\to\infty\) limit, and each pair misses a lattice tail
\(\simeq \pi z_{ij}^{2}/(R L A_{\mathrm{cell}})\) — an \(O(1/R)\) error that
grows as \(z^2\). This toy's 20 Å gap over a 4.07 Å lateral cell is the worst
case:

| \(R\) | \(Q_{\mathrm{top}}(l_{\mathrm{TF}}=0)\) [e] | vs MetalWalls |
| ----: | ------------------------------------------: | ------------: |
| 40 | 4.620945546104e−03 | **+6.128 %** |
| 160 | 4.417905982930e−03 | +1.465 % |
| 320 | 4.385778337944e−03 | +0.727 % |
| 640 | 4.369898601631e−03 | +0.362 % |
| **1280** | **4.362004736725e−03** | **+0.181 %** |
| 2560 | 4.358069301166e−03 | +0.091 % |
| exact 2D Ewald | 4.354141528379e−03 | +0.0004 % |

At \(R = 40\) the truncated sum is **+6.13 % high** at every
\(l_{\mathrm{TF}}\): the sum is not converged. Both sections run at
\(R = 1280\).

## Limitations of the gold capacitor examples

- **Discrete 1-site/plane lattice.** Under-samples lateral Au density vs
  continuum capacitor formulas; continuum numbers only show the trend.
- **Finite image range.** These examples use `set_xy_image_range`. Raise
  the range until the \(O(1/R)\) error is small enough (1280 here for 0.18 %).
  The [open-z Ewald cell](md-constant-potential.md#open-z-ewald-cell)
  avoids this truncation and also accepts screening.
- **Empty vacuum only** — no electrolyte \(b\).
- **Dense \(O(N_{\mathrm{elec}}^3)\) path** for the BO solve (CG is optional on
  the same component for larger electrodes).
- Perfect-metal BO, CG large electrodes, the ASPC predictor and the piston
  \(P_z\) are on the [constant-potential](md-constant-potential.md#const-pot-bo-parallel-plate)
  page; constant-charge control on
  [constant-charge](md-constant-charge.md#const-charge-electrode).

## References

- Scalfi, Dufils, Reeves, Rotenberg, Salanne, *J. Chem. Phys.* **153**, 174704
  (2020), DOI [10.1063/5.0028232](https://doi.org/10.1063/5.0028232)
  (arXiv:1910.13341) — MetalWalls TF hardness model.
- Marin-Laflèche et al., *J. Open Source Softw.* **5**, 2373 (2020), DOI
  [10.21105/joss.02373](https://doi.org/10.21105/joss.02373) — MetalWalls,
  per-species `thomas_fermi_length` + `voronoi_volume` inputs.

## thomas-fermi-electrode — Gold capacitor, global site density {#thomas-fermi-electrode}

The gold capacitor toy with a perfect metal and with \(l_{\mathrm{TF}}=2\) Å
at one global site density \(d = 4/a_0^3\).

### Code

```cpp
for (double l_tf : {0.0, 2.0}) {
    auto frame = gold_capacitor();
    cpu::md::ConstPotBO conp(kEta);
    conp.add_electrode(/*type=*/1, /*Psi [V]=*/0.0);
    conp.add_electrode(/*type=*/2, /*Psi [V]=*/1.0);
    conp.set_xy_image_range(1280);  // O(1/R) convergence knob
    conp.set_thomas_fermi(l_tf, kD); // [Å], 0 = perfect metal; [1/Å³]
    solve_once(frame, conp);        // common system
    const double q_top = conp.total_charge(1);  // [e]
    const double c = conp.capacitance();        // [e/V]
    // frame.span(kAtom_charge)[0..5] updated for electrode rows
}
```

### MetalWalls pin

| \(l_{\mathrm{TF}}\) [Å] | \(Q_{\mathrm{top}}\) [e] | \(C=\|Q\|/\Delta\Psi\) [e/V] |
| ----------------------: | -----------------------: | ---------------------------: |
| **0.0** (perfect metal) | **+4.354124119406114e−03** | **4.354124119406114e−03** |
| **2.0** (finite metallicity) | **+3.707555065364343e−03** | **3.707555065364343e−03** |

The \(l_{\mathrm{TF}}=2\) run uses `thomas_fermi_length` 3.779452249251540
bohr. At \(R = 40\) the truncated sum gives 3.934601758679e−03 e at
\(l_{\mathrm{TF}}=2\) (+6.124 %).

Continuum cross-check (paper Eq. 8 with \(L_{\mathrm{vac}}=L-a\)):
\(C_{\mathrm{cont}}(0)\approx 5.10\times 10^{-3}\),
\(C_{\mathrm{cont}}(2)\approx 4.17\times 10^{-3}\) [e/V] on this area — same
trend (the discrete 1-site/plane lattice under-samples lateral density vs
continuum).

### Accuracy

| Quantity | Atomiverse | MetalWalls c8ad175d | Tol | Notes |
| -------- | --------------------: | --------------------------: | --- | ----- |
| \(Q_{\mathrm{top}}(l_{\mathrm{TF}}=0)\) [e] | within **1%** of pin | **+4.354124119406114e−03** | rel ≤ **0.01** | perfect metal (ATV +0.181 %) |
| \(Q_{\mathrm{top}}(l_{\mathrm{TF}}=2)\) [e] | within **1%** of pin | **+3.707555065364343e−03** | rel ≤ **0.01** | finite metallicity (ATV +0.183 %) |
| \(C(l_{\mathrm{TF}}=0)\) [e/V] | within **1%** of pin | **4.354124119406114e−03** | rel ≤ **0.01** | \(\Delta\Psi=1\) V |
| \(C(l_{\mathrm{TF}}=2)\) [e/V] | within **1%** of pin | **3.707555065364343e−03** | rel ≤ **0.01** | \(\Delta\Psi=1\) V |
| \(C(l_{\mathrm{TF}}=2) < C(l_{\mathrm{TF}}=0)\) | required | exact ordering | exact | metallicity lowers \(C\) |
| \(\lvert\sum_i Q_i\rvert\) [e] | \(\le 10^{-10}\) | ~0 (neutrality) | **1e-10** | both \(l_{\mathrm{TF}}\) |
| \(\mathrm{sign}(Q_{\mathrm{top}})\) | \(+1\) at \(\Delta\Psi=+1\) V | \(+\) | exact | capacitive polarity |
| Frame write-back \(\sum q_{\mathrm{top}}\) | equals `total_charge(1)` | — | **1e-12** | rows 3..5 |

### Performance

| Twin | \(T_{\mathrm{MetalWalls}}\) [s] | \(T_{\mathrm{ATV}}\) [s] | \(r\) | Caveat |
| ---- | ------------------------------: | -----------------------: | ----: | ------ |
| gold-cap TF BO solve (per elastance build + solve, 1 rank, `OMP_NUM_THREADS=1`) | 0.20 | 0.885 | **4.4** | MetalWalls' 0.20 s is MPI-startup dominated, so \(r\) flatters Atomiverse |

The gap is algorithmic: MetalWalls sums the 2D-periodic elastance by Ewald,
Atomiverse evaluates \(21\times2561^2\approx1.4\times10^{8}\) `erf` images per
solve to reach 0.18 %.

## voronoi-volume-tf — Voronoi site volumes for TF metallicity {#voronoi-volume-tf}

MetalWalls takes the **Voronoi volume of the electrode site** as a per-species
input (`voronoi_volume` next to `thomas_fermi_length`) instead of one global
site density. `VoronoiVolume` computes periodic cell volumes from a bulk
electrode snapshot. See the [roadmap](../../roadmap/electrodes.md#4-observers)
for backend verification. `ConstPotBO` accepts
per-site volumes through `set_thomas_fermi`, applying
\(A_{ii}\mathrel{+}= 4\pi k_e\, l_{\mathrm{TF}}^2/v_i\). The fixed-density form
of [`thomas-fermi-electrode`](#thomas-fermi-electrode) is the special case
\(v_i = 1/d\); for FCC gold \(v = a_0^3/4\) **exactly** (4 sites tile the
conventional cube; the FCC Voronoi cell is the rhombic dodecahedron). Perfect
metal (\(l_{\mathrm{TF}} = 0\)) ignores the volumes entirely.

### Tessellation

Centre the coordinates on one site. Its nearest periodic copies confine
its cell to the cuboid \(|p_d| \le L_d/2\), where \(L_d\) is the box length
on axis \(d\). A neighbor image at displacement \(a\) keeps points with
\(a\cdot p \le |a|^2/2\). If \(|a_d| \ge L_d\), shifting the image one
period toward the origin makes it at least as close to every point in the
cuboid. This leaves at most eight images per other site.

The search visits each periodic bin at most once per pass. Bins select
neighbors. The minimum image of the original coordinate difference
determines the 1e-6 Å coincidence check. The algorithm takes the
minimum image once, before enumerating translations.

When a difference times double-precision machine epsilon exceeds the
1e-12 Å plane tolerance, subtracting the input coordinates can lose a
small gap. On that axis the algorithm first centres the endpoints in
\([-L/2,L/2]\). For a gap across the seam it subtracts the signed
offsets from the two boundaries.

For a nonzero component \(d\) of the nearest displacement, the other
possible component is \(d-\operatorname{sign}(d)L\). Combining these
choices retains both bisectors even at half a period.
The search radius doubles until it reaches twice the largest remaining
vertex distance \(R\). Every unseen image then satisfies
\(a\cdot p \le |a|R \le |a|^2/2\) throughout the cell.

For \(m\) candidates in a shell, the CPU sorts the planes in
\(O(m\log m)\) time and clips the surviving faces nearest first. On the
device each face is projected along its largest normal component and
clipped against the other planes in parallel with the other faces.
This costs at most \(O(m^2 k)\) work for polygons of at most \(k\)
vertices. Adjacent CPU faces compute a shared intersection from the same
edge endpoint. The CPU uses the plane tolerance to ignore cuts within
rounding error. For an active cut, only edges crossing the plane supply
vertices of the new face. This prevents overlap with a nearly parallel
face. For projected faces the tolerance uses the projected normal so
that nearly parallel bisectors still resolve narrow cuts.
To preserve thin slabs in long boxes, both methods solve the cutting
plane equation for the coordinate with the largest absolute normal
component. If that coordinate is fixed along the edge, they instead
consider the axis with the largest change in the dot product. For a
cut \(n\cdot p=c\) with fixed coordinate \(p_j\), they solve for this
other coordinate only when \(|n_d\Delta p_d|>|c|+|n_jp_j|\).
For nearly parallel cuts, interpolating along the edge avoids dividing
a small difference by a small normal component.
On each clipped CPU face, an exit from the retained half-space connects
to the next entry in boundary order. Rounding near a corner can produce
more than two crossings. Following each connecting edge in reverse on
the new face keeps the two boundaries closed. Joining these edges at
their shared endpoints takes at most \(O(k^2)\) comparisons.
This preserves the boundary order even when distinct vertices on a
long, thin face have the same rounded polar angle.

### Precision for thin cells

A close neighbor can bound a narrow cell whose vertices lie far from
the site. Subtracting two rounded vertex coordinates can then lose most
of the width. Several such constraints can act at once, even when no
two normals point in exactly opposite directions.

Let \(D\) be the diagonal of the box. If a neighbor distance or box
edge is below \(D/2^{18}\), the calculation restarts for that site.
The ratio estimates the bits lost when subtracting box-scale coordinates.
Losing 18 bits can amplify a rounding error of \(2^{-52}\) to about
\(6\times10^{-11}\).

Two independent cuts can make the volume small even when each gap
passes this test. The CPU sums triple products of vertex coordinates.
Their absolute rounding errors scale with \(R^3\), where \(R\) is the
largest remaining vertex distance. The CPU also restarts when the
measured volume is below \(R^3/2^{18}\). The projected calculation
instead measures triangle areas relative to a vertex on each face.

The new pass includes all earlier neighbors.
It stores each displacement, offset and vertex coordinate as the sum of
two doubles. TwoSum recovers the rounding error of an addition and a
fused multiply-add recovers the error of a product.

The coincidence check uses the minimum image described above. For
clipping, both cells of a pair must use opposite displacements. Moving
a third site across the refinement distance must leave their bisector
fixed. The ordinary and refined passes therefore choose the displacement
from the same two input coordinates on each axis.

For an input separation of at most half a period, subtract the coordinates
directly. Otherwise subtract the centred endpoints, measuring offsets
from opposite sides of the seam when they straddle it. Compute the
plane distance from that displacement. The refined pass carries the
subtraction error through the image shifts and forms \(h_a=a\cdot a/2\)
without normalizing the plane.

The rounded minimum image determines whether to reject the pair and
which side of the periodic seam to use. Even near the 1e-6 Å cutoff,
clipping uses the input endpoints to form the bisector.

A common translation preserves the volumes when it preserves all
coordinate differences. In double precision, subtracting 0.1 Å from
both 0.1 Å and −2999.899999 Å rounds the second result. That small
change in the periodic gap can rotate a close pair's bisector.
Subtracting 0.125 Å from both 0.125 Å and \(-2999.875 + 2^{-20}\) Å
preserves their difference exactly.

For each face \(a\cdot p=h_a\), choose \(k\) with largest \(|a_k|\).
Write \(u,v\) for the other axes. Substitute
\(p_k=(h_a-a_u p_u-a_v p_v)/a_k\) into \(b\cdot p\le h_b\)
and multiply by \(|a_k|\). The resulting cut is \(A p_u+B p_v\le C\),
where

\[
 (A,B,C)=\operatorname{sign}(a_k)
 (a_k b_u-b_k a_u,\ a_k b_v-b_k a_v,\ a_k h_b-b_k h_a).
\]

Clip the projected box rectangle by these cuts. If both coefficients
vanish, the sign of \(C\) decides which parallel face survives. Count a
coincident face once. The ordinary device pass divides these coefficients
by \(|a_k|\) and evaluates the offset using the slack at \(a/2\).
It also requests refinement when two distant planes almost coincide.
In that scaling the test is
\(|A|L_u/2+|B|L_v/2+|C|<h_b/2^{18}\).

Sum signed triangle areas about one polygon vertex. If \(S\) is twice
this projected area, the face contributes \(|h_a S/a_k|/6\) to the
volume. The projection factor \(|a|/|a_k|\) cancels the normal length
in the pyramid height \(h_a/|a|\). Recover \(p_k\) to measure the
physical radius for the next search. Each pass over \(m\) planes uses
at most \(O(m^2 k)\) operations for at most \(k\) vertices per face.
Each active face needs two polygon buffers of \(O(k)\) coordinates.
The measured volumes sum to the box volume up to rounding.

### Independent geometry checks

Translation symmetry gives each of the 32 FCC sites below
\(4.07^3/4 = 16.85478575\) Å³, totaling 539.353144 Å³. In the three-site
example the cyclic gaps are 2, 3 and 5 Å. Half the sum of each site's
adjacent gaps times the transverse area of 16 Å² gives 56, 40 and 64 Å³.
Permuting the input rows permutes these volumes. MetalWalls consumes the
volumes as input, so the charge comparison tests the hardness term separately.

### System

1. **Bulk FCC Au**, 2×2×2 conventional cells (32 sites), \(a_0 = 4.07\) Å,
   cubic box \(2a_0\), fully periodic — input to `VoronoiVolume`.
2. **Gold capacitor toy** (common system), \(l_{\mathrm{TF}} = 2\) Å, with
   these MetalWalls inputs:

| case | `thomas_fermi_length` [bohr] | `voronoi_volume` [bohr³] |
| ---- | --------------------------- | ------------------------ |
| perfect metal | 0 | \(a_0^3/4\) (unused at \(l_{\mathrm{TF}}=0\)) |
| TF bulk \(v\) | \(2\,\mathrm{Å}/a_B\) = 3.779452249251540 | 113.741732075823890 |
| TF half \(v\) | same | 56.870866037911945 |

### Code

Use a snapshot of the bulk electrode alone. Every row participates in the
tessellation, including any ions you leave in the frame. The returned list
follows row order and uses Å³ regardless of the declared physical units.
For example, three sites with unequal periodic spacing divide this box
into slabs of widths 3.5, 2.5 and 4 Å.

```python
import molpy
import numpy as np
from atomiverse import units
from atomiverse.md import VoronoiVolume

frame = molpy.Frame()
atoms = molpy.Block()
atoms.insert("x", np.array([0.0, 2.0, 5.0]))
for axis in "yz":
    atoms.insert(axis, np.full(3, 2.0))
frame["atoms"] = atoms
frame.box = molpy.Box.ortho([10.0, 4.0, 4.0])
units.annotate(frame, "metal")
volumes = VoronoiVolume().volumes(frame)
np.testing.assert_allclose(volumes, [56, 40, 64], rtol=0, atol=1e-9)
```

For a CUDA build, use `VoronoiVolume(device="cuda").volumes(frame)`.
The default device is `"cpu"`. Device clipping uses double precision.
For FP64 input coordinates, keep `ATV_REAL_STORAGE=double` when building.
Both backends read the stored frame coordinates. Clipping cannot recover
a gap lost when those coordinates were rounded to single precision.

Cells that need more precision or exceed the initial capacity are retried
on the device. Each queued site keeps the search radius it reached.
The retry rebuilds all planes within that radius from the site coordinates,
including planes from earlier passes. It uses two doubles per scalar for
every subsequent expansion. Retries share an arena reserved at setup.
The initial workspace holds 512 planes per cell and
64 vertices per face. Retries allow up to \(6+8(N-1)\)
planes for \(N\) sites and up to four more vertices than planes per face.
A face can start with four corners and each cut can add one vertex.
The largest retry reserves one array of planes and two polygon buffers
for each of 32 parallel faces. The device must have enough memory for the
snapshot and that workspace. A failed allocation raises an error.

Use a nonempty frame with a fully periodic, zero-origin orthorhombic box
and positive finite edge lengths. Supply `atoms.x`, `atoms.y` and `atoms.z`.
Missing columns, an open axis or a nonzero origin raise `RuntimeError`.
An empty frame, missing box or tilted box raises `ValueError`. A NaN or
infinity raises `ValueError` with the zero-based index of the offending row.
Sites closer than 1e-6 Å including periodic
images raise `RuntimeError` with both row indices. The calculation leaves
the frame unchanged and needs no MD driver.

In C++, map bulk volumes to the corresponding rows of the run frame.

```cpp
// 1. Site volumes from the bulk electrode crystal (MetalWalls workflow):
//    FCC Au 2x2x2, a0 = 4.07 Å, box = cubic(2*a0).
cpu::Frame bulk_gold(32);
const double basis[4][3] = {{0, 0, 0}, {0, 0.5, 0.5}, {0.5, 0, 0.5}, {0.5, 0.5, 0}};
for (int i = 0; i < 32; ++i) {
    const int c = i / 4;  // conventional cell 0–7
    bulk_gold.span(kAtom_x)[i] = kA0 * (c % 2 + basis[i % 4][0]);
    bulk_gold.span(kAtom_y)[i] = kA0 * (c / 2 % 2 + basis[i % 4][1]);
    bulk_gold.span(kAtom_z)[i] = kA0 * (c / 4 + basis[i % 4][2]);
}
bulk_gold.box = cpu::Box::cubic(2.0 * kA0);
const auto v = cpu::VoronoiVolume{}.volumes(bulk_gold);  // [Å³]; each = a0³/4

// 2. Feed the TF hardness per site (indexed by the run frame's rows).
cpu::md::ConstPotBO conp(kEta);
conp.add_electrode(/*type=*/1, /*Psi [V]=*/0.0);
conp.add_electrode(/*type=*/2, /*Psi [V]=*/1.0);
conp.set_xy_image_range(1280);
conp.set_thomas_fermi(/*l_tf [Å]=*/2.0, std::vector<double>(6, v[0]));  // per-row v_i [Å³]
cpu::Frame frame = gold_capacitor();              // common system
solve_once(frame, conp);
const double q_top = conp.total_charge(1);        // [e]
const double c = conp.capacitance();              // [e/V]
```

Each call replaces the hardness set before. Volumes of non-electrode rows
are ignored. Solved
charges land on `kAtom_charge`.

### Pins

| Quantity | Pin | Units |
| -------- | --: | ----- |
| FCC Voronoi volume \(v = a_0^3/4\) (exact geometry) | **16.854785750000** | Å³ |
| \(Q_{\mathrm{top}}\), \(l_{\mathrm{TF}}=2\) Å, \(v_i = a_0^3/4\) (MetalWalls) | **+3.707555065364343e−03** | e |
| \(Q_{\mathrm{top}}\), \(l_{\mathrm{TF}}=2\) Å, \(v_i = a_0^3/8\) (MetalWalls) | **+3.321360199637453e−03** | e |
| \(Q_{\mathrm{top}}\), \(l_{\mathrm{TF}}=0\) (perfect metal, MetalWalls) | **+4.354124119406114e−03** | e |

The \(v_i = a_0^3/4\) and perfect-metal pins equal the
[`thomas-fermi-electrode`](#thomas-fermi-electrode) fixed-density pins: the
volume and density forms are the same algebra.

### Accuracy

| Quantity | Atomiverse | Pin | Tol | Notes |
| -------- | --------------: | ---------: | --- | ----- |
| every bulk-FCC \(v_i\) [Å³] | min & max of 32 sites | **16.854785750000** (\(a_0^3/4\)) | rel ≤ **1e−9** | rhombic dodecahedron, exact geometry |
| \(\sum_i v_i\) [Å³] | complete tessellation | \(8a_0^3\) (box volume) | rel ≤ **1e−10** | \(\sum v_i = V_{\mathrm{box}}\) by construction |
| \(Q_{\mathrm{top}}(l_{\mathrm{TF}}{=}2,\,v_i{=}a_0^3/4)\) [e] | computed \(v_i\) as site volumes | **+3.707555065364343e−03** | rel ≤ **0.01** | MetalWalls pin |
| \(Q_{\mathrm{top}}(v_i)\) vs fixed-density twin [e] | equal | \(d = 4/a_0^3\) twin | rel ≤ **1e−10** | volume ↔ density same algebra |
| \(C(v_i)\) [e/V] | `capacitance()` | **3.707555065364343e−03** | rel ≤ **0.01** | \(\Delta\Psi = 1\) V |
| \(Q_{\mathrm{top}}(v_i/2)\) [e] | halved volume | **+3.321360199637453e−03** | rel ≤ **0.01** | harder diagonal, less charge |
| \(Q_{\mathrm{top}}(l_{\mathrm{TF}}{=}0)\) [e] | volumes ignored at \(l_{\mathrm{TF}}=0\) | **+4.354124119406114e−03** | rel ≤ **0.01** | perfect-metal pin |
| \(C(v/2) < C(v) < C(l_{\mathrm{TF}}{=}0)\) | required | exact ordering | exact | metallicity lowers \(C\) |
| \(\lvert\sum_i Q_i\rvert\) [e] | each solve | ~0 (neutrality) | **1e−10** | electroneutrality projector |

### Limitations

- **Orthorhombic boxes only** for `VoronoiVolume::volumes`.
- **Static volumes.** Computed once from the bulk crystal, as MetalWalls'
  static `voronoi_volume` input; no re-tessellation during MD.
- **Plain Voronoi only** — no radical (Laguerre) weighting for multi-species
  electrodes with unequal radii.
