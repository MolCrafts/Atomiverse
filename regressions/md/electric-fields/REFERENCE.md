# md/electric-fields

## Uniform fields through public MD

The standalone [replay](efield.cpp) calls `MD::run(Frame&, steps)`. Link it
against Atomiverse as C++20, or compile it as CUDA C++20 with `EFIELD_CUDA`
defined for the device driver. The default invocation prints tag-ordered JSON
records. The optional `bench` argument times 200 steps after 20 warmup steps
on 32,768 alternating unit charges.

### External reference

LAMMPS stable 22 Jul 2025 (20250722), one rank. Run
`python tools/lammps_oracle/pin_efield.py` from the repository root with
that LAMMPS Python module. The script fills the field, box, units and
integrator in [in.efield](../../../tools/lammps_oracle/inputs/efield/in.efield).
The [26 printed records](lammps.jsonl) include the version, fix scalar,
potential energy, forces, positions, signed images and all six virials.
For example, `ac/1` prints `"field": -6.235319914671564` eV and
`"pe": -6.235319914671564` eV. With zero pair energy, compare the retrieved
Frame energy independently to both quantities.

In LAMMPS `src/verlet.cpp`, setup evaluates the current step and
`Verlet::run` increments it before integration. Atomiverse increments after
dispatch, so force and post-force after drift use the next index. For
\(E(n)=A\cos(2\pi n\,dt/T+\phi)\), the equal-style variables in
`FixEfield::update_efield_variables` give the same scalar multiplier on
all axes. Evaluate it once per launch or once per block using the device
step during graph replay. This keeps the charge loop linear in atom count
and requires no per-atom potential array. The constant specialization
omits the cosine. Following `src/fix_efield.cpp`, `FixEfield::post_force`
adds \(F_i=q_i\,\mathrm{qe2f}\,E\) and
\(U=-\sum_i F_i\cdot(r_i+H m_i)\) with signed image vectors \(m_i\).
The variable path explicitly supplies the potential using unwrapped
`xu yu zu` from `compute property/atom`. Field virial is disabled.
For real units, scale the input amplitudes by 23.060549 divided by the
native electric field conversion to match `Update::set_units` exactly.
Unit tests separately check the native factor without normalization.

Compare the 33 observations by case, step and observation type, including
repeat zero-step calls, the continuous step 17 and split runs. The clock
change holds coordinates fixed, removes and remounts the field at step 1
and evaluates again with doubled dt. The moving replay below checks
in-place changes independently of this remount control. The tilted cell is static.
Compare the sampled constant limit (period equal to dt and zero phase)
also to the literal field trajectory. Require complete finite arrays,
exact images, absolute error at most \(10^{-12}\) at zero, and componentwise
relative error at most \(10^{-8}\) against LAMMPS and \(10^{-9}\) for
FP64 device versus host. The historical cases below retain their own gates.

### Moving field edits at step 3

Run `python tools/lammps_oracle/pin_efield.py --continuation` with single-rank
LAMMPS 20250722 to reproduce [25 records](continuation-lammps.jsonl).
Compile [continuation.cpp](continuation.cpp) as C++20 against Atomiverse
with MD enabled and run `./continuation`. The first 42 records use the force
slot and the next 42 use post-force. Each group tests edits to each amplitude,
period, phase, timestep and all six together, plus an unchanged schedule.
Match by case and observation. Compare `repeat` with `boundary` and both
`remount` and the corrected invalid-period `retry` with `direct`.

In LAMMPS `src/run.cpp`, `Run::command` defaults to `pre yes`. In
`src/verlet.cpp`, `Verlet::setup` calls `FixEfield::setup`, which samples
the new equal-style variables at the completed step. The boundary pin uses
`run 0 pre yes` then `run 1 pre no`. The direct pin uses `run 1 pre yes`
from an independent three-step prefix. The uninterrupted control takes
four steps. In `src/fix_nve.cpp`, `FixNVE::reset_dt` sets the same step
length \(h\) for drift and both kicks. With \(c=h\,\mathrm{ftm2v}/(2m)\),

\[
v_{1/2}=v_3+c F_{\rm new}(3),\quad x_4=x_3+h v_{1/2},\quad
v_4=v_{1/2}+c F_{\rm new}(4).
\]

A stale first force adds \(c(F_{\rm old}(3)-F_{\rm new}(3))\) to velocity
and \(h\) times that error to position. Comparing two exact triples of
schedule arguments costs constant time at each run boundary. An edit
invalidates the entire force assembly, leaving the linear field loop
unchanged. Reject an invalid schedule before clearing forces.

Apply the finite, image and LAMMPS gates above to all arrays, including
velocities. Require absolute error at most \(10^{-12}\) against remounted
controls and the analytic kick and drift using the run's native conversion.
In particular, the direct step must pass without first refreshing via
`run(frame, 0)`.

## Reference — external uniform E-field on MD charges

oracle: lammps
oracle_version: 30 Mar 2026 - Development (patch_30Mar2026-1074-g7f680de296); binary `/home/jicli594/.local/x86_64/bin/lmp`

### Physical system

Three point charges in a cubic orthorhombic box, **no pair potential**
(LAMMPS `pair_style zero`). Uniform external field applied with
`fix efield` (constant path). Metal units throughout.

| Quantity | Value |
| --- | --- |
| Box | \(L = 20\) Å cubic, PBC |
| \(\mathbf{E}\) | \((0.1,\,-0.05,\,0.2)\) V/Å |
| Atom 1 | \(q=+1\), \(\mathbf{r}=(5,10,10)\) Å |
| Atom 2 | \(q=-1\), \(\mathbf{r}=(7,10,10)\) Å |
| Atom 3 | \(q=+0.5\), \(\mathbf{r}=(10,12,8)\) Å |
| Image flags | all zero (wrapped ≡ unwrapped) |

### Offline pin (LAMMPS `run 0`)

Produced with `tools/metalwalls_oracle/inputs/lammps/in.external_efield`
(`lmp -in in.external_efield`). Dump + fix scalar:

| Atom | \(q\) | \(F_x\) | \(F_y\) | \(F_z\) [eV/Å] |
| ---: | ---: | ---: | ---: | ---: |
| 1 | +1 | 0.1 | −0.05 | 0.2 |
| 2 | −1 | −0.1 | 0.05 | −0.2 |
| 3 | +0.5 | 0.05 | −0.025 | 0.1 |

- Field energy (LAMMPS fix scalar `f_1`): \(U = -0.8\) eV  
  Formula: \(U = -\sum_i q_i \mathbf{E}\cdot\mathbf{r}_i^{\mathrm{u}}\)  
  (source: `fix_efield.cpp` constant path, `fsum[0] -= F·unwrap`).
- Pair PE = 0 (`pair_style zero`).
- Force formula: \(\mathbf{F}_i = q_i \mathbf{E}\) with metal `qe2f = 1`.

### What Atomiverse asserts

`reg_external-efield-md` builds the same Frame, runs
`cpu::Evaluate` + `cpu::md::FixEfield{0.1, -0.05, 0.2}`, and checks:

1. Per-atom forces match the table within \(10^{-12}\) eV/Å.
2. `frame.meta.get(kEnergy)` matches \(U = -0.8\) eV within \(10^{-12}\) eV.

Dual gate: **force and energy** (not a self-golden of ATV output).

### Fair wall (perf gate)

Comparable pure-efield workload (pair zero, NVE, efield only on charges):

| Engine | Workload | Wall [s] (OMP=1) |
| --- | --- | ---: |
| LAMMPS (`lmp`) | 1000 atoms, 5000 steps, `pair zero` + `fix efield 0.05 0 0` + `fix nve`, dt=1 fs | 0.21 |
| Atomiverse | 1000 atoms, 5000 steps, inert `PairLJCut` (rc=2 Å ≪ spacing) + `FixEfield{0.05,0,0}` + VV, dt=1 fs | 0.126 |

`ratio_atv_over_oracle = T_atv / T_lammps = 0.126 / 0.21 ≈ 0.60` (≤ 10).  
within_10x: true. Host: same login node, single-thread, 2026-07-23.

### Provenance

- LAMMPS docs: <https://docs.lammps.org/fix_efield.html>
- Source: `src/fix_efield.cpp` (constant efield, charge interactions).
- Map: [metalwalls-capability-map.md](https://github.com/MolCrafts/Atomiverse/blob/78e444926ce90bfb51985d702f1ecd644ab5c866/.claude/notes/metalwalls-capability-map.md) slice **E3**.


## Reference — oscillating (AC) external E-field on MD charges

oracle: lammps
oracle_version: 30 Mar 2026 - Development (patch_30Mar2026-1074-g7f680de296); binary `/home/jicli594/.local/x86_64/bin/lmp`

### Physical system

Three point charges in a cubic orthorhombic box, **no pair potential**
(LAMMPS `pair_style zero`). Time-dependent uniform field via LAMMPS
`fix efield` equal-style variable (AC cosine). Metal units in the oracle
input; Atomiverse public surface uses **fs** for time (see conversion).

| Quantity | LAMMPS (metal) | Atomiverse |
| --- | --- | --- |
| Box | \(L = 20\) Å cubic, PBC | same |
| \(\mathbf{E}_0\) | \((0,\,0,\,0.2)\) V/Å | same |
| Period \(T\) | \(1.0\) ps | \(1000\) fs |
| Timestep \(\Delta t\) | \(0.001\) ps | \(1\) fs |
| Phase \(\varphi\) | \(0\) | \(0\) |
| Atom 1 | \(q=+1\), \(\mathbf{r}=(5,10,10)\) Å | same |
| Atom 2 | \(q=-1\), \(\mathbf{r}=(7,10,10)\) Å | same |
| Atom 3 | \(q=+0.5\), \(\mathbf{r}=(10,12,8)\) Å | same |
| Image flags | all zero | same |

Field:

\[
E_z(t) = 0.2\,\cos(2\pi\, t / T),\qquad
\mathbf{F}_i = q_i\,\mathbf{E}(t),\qquad
U = -\sum_i q_i E_z(t)\, z_i
\]

(with \(t = n\Delta t\); \(T/\Delta t = 1000\) steps in both unit systems).

### Offline pin (LAMMPS `run 0` at selected steps)

Produced with
`tools/metalwalls_oracle/inputs/lammps/oscillating-efield-md/in.oscillating_efield`
(`lmp -in in.oscillating_efield`). Force from dump; energy from fix scalar
with `potential v_phi` (`phi atom "-v_Ez*z"`) so variable-path \(U\) matches
the constant-path formula at frozen \(E(t)\).

| step \(n\) | \(t\) (ps) | \(E_z\) [V/Å] | \(U\) [eV] | \(F_{z,1}\) | \(F_{z,2}\) | \(F_{z,3}\) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.2 | −0.8 | 0.2 | −0.2 | 0.1 |
| 125 | 0.125 | 0.14142135623731000 | −0.5656854249492400 | \(q_1 E_z\) | \(q_2 E_z\) | \(q_3 E_z\) |
| 250 | 0.25 | ~0 (≤ 2e−17) | ~0 | ~0 | ~0 | ~0 |
| 375 | 0.375 | −0.14142135623731000 | +0.5656854249492400 | … | … | … |
| 500 | 0.5 | −0.2 | +0.8 | −0.2 | 0.2 | −0.1 |
| 750 | 0.75 | ~0 | ~0 | ~0 | ~0 | ~0 |
| 1000 | 1.0 | 0.2 | −0.8 | 0.2 | −0.2 | 0.1 |

Regression asserts steps **0, 125, 500** (max / mid-quarter / min) with dual
force+energy gates. Analytic \(U = -4\,E_z\) for this geometry
(\(-\sum q_i z_i = -4\)).

### What Atomiverse asserts

`reg_oscillating-efield-md` builds the same Frame, constructs

```cpp
cpu::md::FixOscillatingEfield{0.0, 0.0, 0.2, /*period=*/1000.0, /*dt=*/1.0};
```

and at each pin step \(n\) launches with `ctx.step = n`, checking:

1. Per-atom forces match \(q_i E(t)\) within \(10^{-12}\) eV/Å (or \(10^{-10}\) at
   near-zero crossings).
2. `frame.meta.get(kEnergy)` matches pin \(U(t)\) within \(10^{-12}\) eV
   (looser \(10^{-10}\) near zeros).

Dual gate: **force and energy** at multiple times (not a self-golden).

### Fair wall (perf gate)

Comparable pure oscillating-efield workload (pair zero / inert, NVE, AC field
on charges):

| Engine | Workload | Wall [s] (OMP=1) |
| --- | --- | ---: |
| LAMMPS (`lmp`) | 1000 atoms, 5000 steps, `pair zero` + variable `fix efield 0 0 v_Ez` + `fix nve`, dt=0.001 ps | **0.0585** (Loop time) |
| Atomiverse | 1000 atoms, 5000 steps, inert `PairLJCut` (rc=2 Å ≪ spacing) + `FixOscillatingEfield{0,0,0.05,1000,1}` + VV, dt=1 fs | **0.124** |

`ratio_atv_over_oracle = T_atv / T_lammps = 0.124 / 0.0585 ≈ 2.12` (≤ 10).  
within_10x: true. Host: same login node, single-thread, 2026-07-24.

### Provenance

- LAMMPS docs: <https://docs.lammps.org/fix_efield.html> (equal-style variable)
- Source: `src/fix_efield.cpp` (variable path forces; potential keyword for \(U\))
- Map: [metalwalls-capability-map.md](https://github.com/MolCrafts/Atomiverse/blob/78e444926ce90bfb51985d702f1ecd644ab5c866/.claude/notes/metalwalls-capability-map.md) slice **E3** (oscillating residual)
- Constant foothold: `regressions/md/electric-fields/`


## Reference — finite-field + single electrode (3D, Dufils-style)

oracle: metalwalls
oracle_version: **MetalWalls git c8ad175d** (release branch, 2026-06-18) — the
real binary, run `mpirun -n 1`. Binary self-check: upstream
`tests/external_field/electric_field_matrix_inversion` reproduces its shipped
`charges.ref` to 1.9e-12 absolute (max |q| = 0.213 e) and its
`energies_breakdown.ref` to 6e-13 relative.

verdict: **not_expressible** — the *system this regression simulates* has no
MetalWalls counterpart; MW refuses it at input parsing, by design. The pinned
numbers and their 1e-10 / 1e-12 tolerances are **unchanged**. What the real
binary confirmed is every **convention** the pin rests on; what it exposed is a
separate fidelity gap in Atomiverse's 3D-PBC elastance (last section). No
Atomiverse code was changed.

Supersedes the wave-1 header `oracle_version: literature analytic` and the
"Why not LAMMPS" note: the reason this slug is MetalWalls-shaped is still
correct (LAMMPS ELECTRODE `ffield on` needs exactly two electrode groups), but
the fallback rationale "no MW binary available" no longer applies.

### Unit conversion used throughout

MetalWalls is entirely atomic units; the Atomiverse public surface is eV / Å /
e / V. With Bohr = 0.529177210903 Å and Ha = 27.211386245988 eV:

| quantity | ATV (public) | MW (a.u.) |
| --- | --- | --- |
| box edge | 20 Å | 37.794522492515405 bohr |
| electrode \(z\) | 10 Å | 18.897261246257703 bohr |
| \(\eta\) | 2.0 Å⁻¹ | 1.058354421806 bohr⁻¹ |
| \(\Psi\) | 0 V | 0 Ha/e |
| \(E_z\) | 0.1 V/Å | 1.944690381148888e-03 a.u. |
| elastance | 22.978508853084353 eV/e | 0.844444624958137 Ha/e² |
| polarization | 1 e/Å² | 0.529177210903² = 0.2800283 e/bohr² |

Dimensional check of the field factor (not a number match): 1 a.u. of field is
Ha/(e·bohr) = (27.211386245988 eV/Ha)/(0.529177210903 Å/bohr) = 51.4220674763
V/Å, so 0.1 V/Å = 1.9446903811e-3 a.u. Independent confirmation: MW's own
`example/electric-field` — the input distributed *as* the Dufils PRL setup —
uses `amplitude 0.00194469`, the same 0.1 V/Å to six digits.

### What this regression hard-codes

`reg_finite-field-single-electrode.cpp`, four assertions, all derived in-file
from one closed form:

| # | quantity | pinned value | tol |
| --- | --- | --- | --- |
| 1 | electrode charge \(Q\) (standalone `ConstPotBO`) | **0.043518924852505053** e | 1e-10 |
| 2 | \(P_z\) (`ClassicalPolarization`) | **5.4398656065631316e-05** e/Å² | 1e-12 |
| 3 | \(F_z\) on a \(q=+1\) ion (`FixEfield`) | **0.1** eV/Å | 1e-12 |
| 4 | \(Q\) and \(P_z\) through the MD binding path (1 VV step) | same as #1/#2 | 1e-10 |

System: cubic \(L=20\) Å, 3D PBC, **no electrolyte**, ONE Gaussian electrode
site (type 1) at \((0,0,10)\) Å, \(\eta = 2.0\) Å⁻¹, \(\Psi = 0\),
\(\mathbf E = (0,0,0.1)\) V/Å, **electroneutrality off** (free total \(Q\)),
`xy_image_range = 0` (primary cell only — no lattice sum).

Wave-1 provenance: literature analytic (Dufils et al., PRL **123**, 195501
(2019); Reed/Siepmann–Sprik Gaussian kernels),
\(A_{ii}=k_e\eta\sqrt{2/\pi}\), \(Q=(\Psi+E_z z)/A_{ii}\), \(P_z=Qz/V\).

### Conventions CONFIRMED against the real binary

Read from MetalWalls c8ad175d source, and reproduced numerically where a number
exists:

1. **External potential on the BO right-hand side.**
   `src/external_field.f90:264-297` (`Efield_elec_potential`) sets
   \(V_i=-\sum_\alpha r_{i\alpha}E_\alpha\); `src/electrode_charge.F90:88-96`
   (`setup_b`, matrix-inversion branch) forms
   \(b_i = \Psi_i-(\Phi^{\mathrm{melt}}_i+V_i)\) and solves \(AQ=b\). That is
   exactly Atomiverse's
   \((AQ)_i=\Psi_i-\Phi^{\mathrm{elyt}}_i+\mathbf E\cdot\mathbf r_i\)
   (`src/cpu/dynamics/const_pot_bo.cpp:444-447`). Sign, placement and the use of
   the **raw** (unwrapped) coordinate all match.
2. **Force on an electrolyte ion.** `src/external_field.f90:181-193`
   (`melt_forces`, `FIELD_TYPE_ELECTRIC`) is `force(i,α) += q_i*E(α)` — no
   prefactor, no cell dependence. Assertion #3 is therefore MW-exact by
   construction: \(q=1\,e\), \(E_z = 1.944690381148888\times10^{-3}\)
   Ha/(e·bohr) → \(F_z = 1.944690381148888\times10^{-3}\) Ha/bohr =
   **0.1 eV/Å** (1 Ha/bohr = 51.4220674763 eV/Å).
3. **Cell polarization.** `src/external_field.f90:448-484`
   (`elec_polarization`) is \(P_\alpha=\frac1V\sum_i q_i r_{i\alpha}\) —
   identical to `ClassicalPolarization`. Numerically, on the `neutral-2site`
   run below MW's `polarization.out` gives
   \(P_z = 8.332287442536274\times10^{-6}\) e/bohr², and
   \(\sum_i q_i z_i/V = 0.02380411088555103\times18.897261246257701/
   37.794522492515405^3 = 8.3322874425\times10^{-6}\) e/bohr² — 12 digits.
4. **External-field energy.** `src/external_field.f90:244-248` is
   \(H=-V\,\mathbf E\cdot\mathbf P=-\mathbf E\cdot\sum_i q_i\mathbf r_i\). MW
   reports −8.747849400381311e-04 Ha for `neutral-2site`; the closed form gives
   −8.747849400381312e-04 Ha.

So the *formulas* behind the pin are MetalWalls' formulas. The *number* is
another matter.

### Why MetalWalls cannot express THIS system (`mw_expressible = false`)

The literal twin is checked in at
`tools/metalwalls_oracle/inputs/metalwalls/finite-field-single-electrode/exact-atv-system/`
(one electrode site, `charge_neutrality false`, `external_field type E`, same
box/η/Ψ/E). MetalWalls **aborts before the first step**:

```
[error]...cannot use external fields without charge neutrality
          subroutine: read_system_parameters
          file: configuration.f90
```

`src/configuration.F90:624-630`:

```fortran
! External fields need charge neutrality
if ((system%field%field_type.eq.FIELD_TYPE_ELECTRIC      .or.  &
     system%field%field_type.eq.FIELD_TYPE_DISPLACEMENT) .and. &
     .not.system%electrode_charge_neutrality) then
   call MW_errors_runtime_error(..., "cannot use external fields without charge neutrality")
```

This is a **well-posedness** guard, not a missing feature — and the binary lets
us demonstrate why. Two runs of the same MW-legal system differing *only* in the
Ewald splitting (`neutral-2site`: `rcut 18`, `rtol/ktol 1e-12`;
`neutral-2site-alpha2`: `rcut 15`, `rtol/ktol 1e-14`) print these
`hessian_matrix.out` entries:

| case | \(A_{11}\) [Ha/e²] | \(A_{12}\) [Ha/e²] | \(A_{11}-A_{12}\) [Ha/e²] | solved \(Q\) [e] |
| --- | --- | --- | --- | --- |
| `neutral-2site` | 0.7701350687795038 | −0.001776185380416242 | 0.771911254159920 | 2.380411088555103e-02 |
| `neutral-2site-alpha2` | 0.7698164089820876 | −0.002094845177845544 | 0.771911254159933 | 2.380411088555063e-02 |

The **diagonal alone moves by 4.1e-4 relative** with an arbitrary numerical
parameter, while the **neutral combination is invariant to 13 digits** and so is
the solved charge. In 3D PBC only neutral combinations of \(A\) are physical. A
single-site solve with free total \(Q\) reads the diagonal directly
(\(Q=E_z z/A_{11}\)) and would inherit both that \(\alpha\) dependence *and* an
origin dependence — \(Q\propto z\), so translating the cell by one lattice
vector (a symmetry of the periodic system) would triple \(Q\). MetalWalls
refuses to emit such a number.

Dufils' actual single-electrode product keeps the *system* neutral (electrode +
electrolyte); "one electrode instead of two" removes the second wall, not
electroneutrality.

Two escape routes were tried and closed:

- **Neutrality on, one site.** The constraint then fixes \(Q\) completely
  (\(Q=-\sum q_{\mathrm{elyt}}\), field-independent). Case
  `single-site-elastance/` uses the regression's exact geometry and returns
  \(Q = +0.000000000000000\)E+000 exactly. There is no MW configuration in
  which a *single* electrode site carries a field-driven charge.
- **2D PBC.** MW also refuses a finite field with `num_pbc 2`
  (`src/configuration.F90:632-…`, "External fields needs 3D periodic boundary
  conditions"), so a slab geometry is not a way around the guard either.

**Conclusion.** 0.043518924852505053 e is a correct and exactly reproducible
property of the model this regression *declares* — an **isolated** Gaussian
conductor (`xy_image_range = 0`, no lattice sum), used to check that
\(\mathbf E\cdot\mathbf r\) reaches the BO right-hand side with the right sign
and magnitude, that the charge is written to the frame, that
`ClassicalPolarization` reads it, and that the MD binding path reproduces it. It
is **not** a 3D-periodic electrochemical observable and must not be cited as a
MetalWalls-reproducible one. Pin and tolerances kept; the claim attached to them
is narrowed.

### Real-MW cross-check on the nearest legal system (advisory, not asserted)

`tools/metalwalls_oracle/inputs/metalwalls/finite-field-single-electrode/neutral-2site/`
— same cell, same \(\eta\), same \(\Psi\), same \(E_z\), but **two** electrode
sites (\(z=5\) and \(15\) Å) and `charge_neutrality true`.

Raw MW `charges.out` (already in e — no conversion needed):

```
## Electrode atom charges in atomic unit
## step        0
-2.380411088555103E-002
+2.380411088555103E-002
```

Atomiverse `ConstPotBO(2.0)` with `electroneutrality = true` on the identical
6-atom frame (out-of-library consumer, single thread):

```
ATV neutral-2site Q(z=5)  = -2.321419645652141e-02 e
ATV neutral-2site Q(z=15) = +2.321419645652141e-02 e
ATV neutral-2site Pz      =  2.901774557065177e-05 e/A^2   (MW: 2.975513861e-05)
```

**relative_discrepancy = −2.478 %** (ATV low), same sign and size on \(P_z\).

Origin of the gap: `ConstPotBO::build_matrix_`
(`src/cpu/dynamics/const_pot_bo.cpp:305-372`) assembles the elastance as a pure
**real-space** sum — isolated Gaussian self term \(k_e\eta\sqrt{2/\pi}\) plus
\(k_e\,\mathrm{erf}(\eta_{ij}r)/r\) over the primary cell (or, with
`xy_image_range > 0`, a planar \(xy\) image lattice). There is no reciprocal
space and no background term anywhere on the electrode path. For a **3D**
periodic cell — the only geometry in which MetalWalls permits a finite field —
that is not the periodic elastance:

| | ATV | MW (c8ad175d) | ATV/MW |
| --- | --- | --- | --- |
| \(A_{11}-A_{12}\) (2-site, physical) | 0.791526905626131 Ha/e² | 0.771911254159920 Ha/e² | +2.54 % |
| \(A_{11}\) (single site) | 0.844444624958137 Ha/e² = 22.978508853084353 eV/e | 0.7701350687795038 Ha/e² = 20.956442818139610 eV/e | +9.65 % (MW value is α-dependent) |

This is a **capability gap on the E3 finite-field path, not a defect in what
this regression asserts** — the regression declares the isolated model and
reproduces it to machine precision. Closing it means giving `ConstPotBO` a
3D-Ewald elastance (reciprocal-space + background, with the α-cancellation the
table above demonstrates). That is new work, deliberately not attempted in a
re-pin, and is reported to the loop for the queue.

### Perf

```
perf_exempt: true
perf_exempt_reason: the regression's own workload (single electrode site, free total charge, finite field) aborts in MetalWalls c8ad175d during input parsing, so it has no wall-clock twin at all; on the nearest legal twin the two codes are not doing the same work (MW: 3D Ewald elastance + Ewald melt potential every step; ATV finite-field path: real-space min-image erf only, no reciprocal space), so the ratio measures the fidelity gap, not speed
ratio_atv_over_oracle: 0.0026 (advisory only)
within_10x: advisory pass
```

Measured for the record on the `neutral-2site` geometry (6 atoms, 1000 steps,
single rank, same 48-core epyc login node, `OMP_NUM_THREADS=1`):

| code | wall | notes |
| --- | --- | --- |
| MetalWalls `mpirun -n 1` | 2.37 s | 0.16 s of that is the 0-step startup baseline → ~2.2 ms/step |
| Atomiverse `md::MD` + `ConstPotBO(rebuild_matrix_every_step)` + `FixEfield` | 0.0062 s | ~6.2 µs/step |

ratio ATV/MW = 0.0026 total wall (0.0028 startup-corrected). Read this as a
measurement of the missing Ewald work, not as a speed claim.

### Repro

MetalWalls — run each case in a **clean** scratch copy (MW *reads*
`hessian_matrix.inpt` when the file exists, silently reusing a stale matrix):

```bash
bash -lc 'module load buildenv-gcc/2026.03-mpich
          export LD_LIBRARY_PATH="$LIBRARY_PATH:$LD_LIBRARY_PATH"
          cd <case-dir>
          mpirun -n 1 /…/work/opt/metalwalls/mw > run.stdout 2>&1'
```

Atomiverse pin (offline only — never ctest):

```python
import math
coulomb = 14.399645
eta, Ez, z, L = 2.0, 0.1, 10.0, 20.0
Aii = coulomb * eta * math.sqrt(2 / math.pi)   # 22.978508853084353 V/e
Q = (Ez * z) / Aii                             # 0.04351892485250505 e
Pz = Q * z / (L ** 3)                          # 5.439865606563132e-05 e/Å²
```


## displacement-dfield-md

oracle: literature
oracle_version: vacuum E ≡ D foothold (Zhang–Sprik constant-D limit P=0)
oracle_kind: analytic vacuum (intentional)

Gate: F = q E with E = D when polarization feedback is off; energy −q·D
for unit charge. No MW binary claim.

(Re-audit 2026-07-29.)


## constant-d-polarization-feedback

oracle: literature
oracle_version: Zhang & Sprik, Phys. Rev. B 93, 144201 (2016); Cox & Sprik,
J. Chem. Phys. 151, 064506 (2019) — closed-form constant-D electric enthalpy
oracle_kind: literature closed form (intentional; not a self-golden of ATV)

MetalWalls implements related finite-field machinery but not this
`FixDfield.polarization_feedback` product path as a 1:1 twin. Pins are the
paper formulas for E = D − 4π k_e P and U_D = V E²/(8π k_e).

(Re-audit 2026-07-29: kept literature; binary re-pin not applicable.)
