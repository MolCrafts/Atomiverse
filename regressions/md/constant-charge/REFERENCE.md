# md/constant-charge

The original parallel-plate case used the retired regression runner. The independent Python replay below runs directly.


## Reference — constant-charge (conq) electrode control, parallel plate

oracle: lammps  
oracle_version: 3 Nov 2022 (ELECTRODE package: madelung example log
`log.1Dec2022.madelung-ewald-ew3dc.g++.1` + `graph-il/in.conq`
`fix electrode/conq` semantics)

### What this pins

Constant-**charge** electrode control (LAMMPS ELECTRODE `fix electrode/conq`,
Ahrens-Iwers et al., *J. Chem. Phys.* **157**, 084801 (2022), DOI
[10.1063/5.0099239](https://doi.org/10.1063/5.0099239)): the total charge of
each electrode is prescribed, the per-site distribution is solved from the
Gaussian elastance matrix, and the uniform electrode potential \(\Psi_e\) is
the **response**. LAMMPS exposes the response as `f_conq[e]` and its example
observable is `v_dv = f_conq[2] - f_conq[1]`; the input notes *"symm on and
off give different electrode potentials, but identical potential
difference"* — i.e. conq is the exact inverse of the conp solve up to a
uniform shift. That inverse relation is the oracle contract used here.

### System (LAMMPS ELECTRODE madelung twin)

Same geometry as `regressions/md/constant-potential/`:

| Species | Type | z [Å] | q [e] |
| --- | --- | --- | --- |
| Bottom electrode | 1 | 8 | solved |
| Top electrode | 2 | 12 | solved |
| Electrolyte + | 3 | 9 | +0.5 |
| Electrolyte − | 3 | 11 | −0.5 |

Box \(1\times1\times20\) Å, \(\eta = 2.0\) Å⁻¹, 2D \(xy\) Gaussian image
range 250 (v1 real-space elastance — not full `ewald/electrode`).

### Offline pins

1. **LAMMPS conp anchor** (madelung log, `run 0`,
   `fix electrode/conp 0 2 couple top 1 symm on`):
   \(\Delta\Psi = 1\) V \(\Leftrightarrow Q_{\mathrm{top}} =
   +0.279214485147238\) e.
2. **conq inverse contract** (`graph-il/in.conq` semantics): feeding the conp
   totals \(\pm Q^{*}\) back as conq targets must return the conp potential
   difference exactly (uniform-shift-invariant).
3. **Literature Madelung-sum plate capacitor** (empty cell, no electrolyte,
   \(Q = \pm1\) e, \(A_{\mathrm{cell}} = 1\) Å², \(d = 4\) Å,
   \(\eta = 2\) Å⁻¹): the potential difference between the two **discrete**
   Gaussian-charge lattices is

   \[
   \Delta\Psi = 2 k_e\Bigl[\,2\pi\sigma d
     + \eta\sqrt{2/\pi} + M_\square + g(\eta)\Bigr]
   = \mathbf{651.8103\ V},
   \]

   with \(k_e = 14.399645\) eV·Å/e², sheet term \(2\pi\sigma d\)
   (Griffiths, *Introduction to Electrodynamics*, 4th ed., §2.5.4), the
   square-lattice 2D Madelung constant \(M_\square = -3.90026492\) (unit
   spacing; Glasser & Zucker, *Theoretical Chemistry: Advances and
   Perspectives* **5**, 67 (1980), lattice sums) and the rapidly convergent
   Gaussian correction \(g(\eta) = -\sum_{n\neq0}
   \operatorname{erfc}(\tfrac{\eta}{\sqrt2}\rho_n)/\rho_n = -0.195386\).
   Same Madelung-sum route as `plate_cap.py` in the LAMMPS madelung example.
   The bare-sheet textbook value \(4\pi k_e\sigma d = 723.88\) V is **not**
   the pin — it omits the on-site discrete-lattice term (−72.07 V here).
   \(R\to\infty\) numeric extrapolation of the v1 lattice sum reproduces
   651.81 V; at \(R = 250\) the real-space tail leaves −0.80%.

### What Atomiverse asserts

Public API: `cpu::md::ConstPotBO::add_electrode_charge` (Component on
`cpu::md::MD` at `pre_force`; `electrode_potential(e)` / `delta_psi()` = the
LAMMPS `f_conq[e]` / `v_dv` observables).

| Check | Tol |
| --- | --- |
| conp \(Q^{*}_{\mathrm{top}}\) vs LAMMPS pin 0.279214485147238 e | ≤ 1% (v1 A-matrix gate, same as conp regression) |
| conq group totals = targets ("Q fixed") | ≤ 1e−12 e |
| conq \(\Delta\Psi\) with targets \(\pm Q^{*}\) = 1 V (inverse contract) | ≤ 1e−8 V |
| conq per-site charges = conp per-site charges (duality) | ≤ 1e−10 e |
| conq \(\Delta\Psi\) with the raw LAMMPS \(Q_{\mathrm{pin}}\) | 1 ± 0.25 V (see error budget) |
| Empty-capacitor \(\Delta\Psi\) at \(Q=\pm1\) e vs 651.8103 V | ≤ 1.5% (R=250 tail ≈ 0.8%) |
| MD-bound path (1 Verlet step): totals exact, \(\Delta\Psi\) | ≤ 1e−10 e / ±0.05 V |

### Error budget (why the raw-\(Q_{\mathrm{pin}}\) gate is 0.25 V)

The plate stiffness is \(d\Delta\Psi/dQ = 2(a-c) \approx 4\pi k_e d /
A_{\mathrm{cell}} \approx 724\) V/e. The v1 real-space 2D-image elastance
differs from LAMMPS `ewald/electrode` by ~0.07% in \(Q\) at fixed \(V\)
(≈ 2×10⁻⁴ e), which the stiffness amplifies to ≈ 0.14 V at fixed \(Q\).
The well-conditioned oracle observable is therefore the inverse-contract
\(\Delta\Psi(\pm Q^{*}) = 1\) V (checked to 1e−8) with \(Q^{*}\) itself gated
against the LAMMPS pin at 1%; the raw-\(Q_{\mathrm{pin}}\) response is gated
coarsely at ±0.25 V to catch sign/scale regressions.

### Perf

```
perf_exempt: true
perf_exempt_reason: local lmp lacks PKG_ELECTRODE (verified 2026-07-27: installed = EXTRA-*, KSPACE, MANYBODY, MISC, MOLECULE, OPENMP, QEQ, REPLICA, RIGID); no fair fix electrode/conq twin binary
ratio_atv_over_oracle: n/a
within_10x: exempt
```

### Repro of pin (offline only — never ctest)

```bash
## Requires LAMMPS built with -D PKG_ELECTRODE=ON
cd $LAMMPS_DIR/examples/PACKAGES/electrode/madelung
lmp -in in.ewald-ew3dc            # conp: Q_top at dV = 1 V (run 0)
cd ../graph-il && lmp -in in.conq # conq: f_conq[e] potentials, v_dv
```

See also `tools/metalwalls_oracle/inputs/lammps/in.conq_madelung` (the exact
conq twin of this regression) and
`tools/metalwalls_oracle/pin_notes_const-charge-electrode.md`.

## Python MD conq closed forms

Generate the independent pins and replay with the public Python package
from this directory. Only the checker requires Atomiverse and molpy.

```bash
set -o pipefail
python3 -B pin_conq.py | python3 -B check_conq.py
```

The Gaussian model uses the ELECTRODE convention cited above. In metal
units use η = 2 Å⁻¹, k = 8.9875517923e9 × 1.602176634e−19 / 1e−10,
self coefficient a = kη√(2/π) and h(r) = k erf(ηr/√2)/r for distinct sites.
There are no image sums or applied fields. In a 40 Å cube the rows are B1
(18,20,23), A1 (18,20,18), A2 (21,20,18), B2 (21,20,23), truncated to
two, three or four sites. Register A then B with totals −0.25 and +0.25 e,
except for the four-site case where B carries +0.4 e to test precedence
over neutrality. Write c = h(3), d = h(5), f = h(√34).

* For the pair each charge equals its target. The potential on A is
  a Q_A + d Q_B. Exchange A and B for the other potential.
* For three sites equate the potentials at A1 and A2. This gives
  x = Q_A/2 − [(d−f)Q_B + b_A1 − b_A2]/[2(a−c)] at A1 and Q_A−x at A2.
  Substitute in Ψ = Aq+b with the self and mutual coefficients above.
* For aligned pairs reflection exchanges the two sites within each group,
  giving equal halves. The potential on A is
  [(a+c)Q_A + (d+f)Q_B]/2. Exchange A and B for the other potential.
* Only the ion case has nonzero b. Add a point charge +0.5 e at
  (19,20,19+0.1 step) Å to the three sites. With zero forces, velocity
  1 Å/ps along z and step size 0.1 ps, b_i = 0.5 k erf(ηr_i)/r_i at
  distance r_i. Compare successive one-step calls and fresh uninterrupted
  runs at each checkpoint.

Each formula takes constant work for the stated geometry. The checker also
evaluates every row of Aq+b−Ψ with the returned charges and potentials.
Require finite absolute errors ≤1e−13 e for each site and group (including
direct sums), ≤1e−12 V for each potential and difference, and ≤1e−10 eV/e
for both the independent infinity norm and reported residual (exactly zero
analytically). Raising Q_A by 0.01 e must fail the original pair site pin.

Printed pins from Python 3.12.3, with charges in Frame order followed by
the potentials in registration order and their difference.

```text
case step q [e]                                     psi_A [V] psi_B [V] delta [V]
pair 0 0.25 -0.25 -5.024645130235739 5.024645130235739 10.049290260471478
asymmetric 0 0.25 -0.12782206579409924 -0.12217793420590076 -2.8036179389400226 5.074788209150299 7.878406148090321
aligned 0 0.2 -0.125 -0.125 0.2 -2.4024093448041244 4.886997296439934 7.289406641244058
ion 0 0.25 -0.17927981084912528 -0.07072018915087472 1.3516718692018719 6.799882930343456 5.448211061141584
ion 1 0.25 -0.1742694298439052 -0.0757305701560948 1.1950310159597368 6.843984228674283 5.648953212714546
ion 2 0.25 -0.16969183167106075 -0.08030816832893925 1.0444154835217168 6.889911070388142 5.845495586866425
ion 3 0.25 -0.1655441462807044 -0.08445585371929559 0.9004404291277082 6.937805412025472 6.037364982897764
```
