# md/electric-fields

Archived cases retain their individual oracle records. The standalone
`dfield.cpp` replay below runs independently of the retired regression runner.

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
with MD enabled, or as CUDA C++20 with `EFIELD_CUDA` defined. Run
`./continuation` for each build. The first 42 records use the force
slot and the next 42 use post-force. Each group tests edits to each amplitude,
period, phase, timestep and all six together, plus an unchanged schedule.
Match by case and observation. Compare `repeat` with `boundary` and both
`remount` and the corrected invalid-period `retry` with `direct`.

From this directory, run `python check_continuation.py` for the Python
replay or `python check_continuation.py cuda` for both devices and FP64
parity. Each record starts from the three-ion input above. Python copies
the integrator specification, so the C++ client alone changes its timestep
in place. The device driver publishes the new clock before checking force
revisions. The captured Verlet kernels also identify the timestep by its
exact bits, since their drift and impulse coefficients may change even
when a force kernel is in a separate graph.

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

## dfield.cpp — orthorhombic crossings and continuation

The analytic references are Zhang and Sprik, Phys. Rev. B **93**, 144201
(2016), for the constant-D electric enthalpy, and Cox and Sprik,
J. Chem. Phys. **151**, 064506 (2019), for itinerant polarization.
The vacuum case uses the uniform external-field coupling. These checks
use fixed charges at fixed volume and make no MetalWalls binary claim.

Build the standalone C++20 client against the FP64 Atomiverse library.
The single-rank CUDA replay uses `ATV::cuda::md::FixDfield` at
`post_force` and `ATV::cuda::md::ClassicalPolarization` at `end_of_step`.
Both require an orthorhombic cell. The observer and feedback require
positive volume. Only z has feedback, so x and y retain their imposed
fields. Read the two samples after `MD::run` returns.

For the CUDA replay, compile the same file as CUDA C++20 with
`DFIELD_CUDA` defined. Feed each executable the same literature records
in printed order and compare corresponding output columns using the
component tolerances below.

```sh
python3 regressions/md/electric-fields/pin_crossings.py | ./dfield
```

The periodic cell has lengths (10, 12, 14). In tag order the three unit
masses have charges (+1, −1, 0), wrapped positions (9.7, 0.3, 13.7),
(0.3, 11.7, 0.3), (5, 6, 7) and images (1, −1, 0), (0, 0, 0),
(−3, 2, −1). Initial velocities times the timestep are (1, −1, 1)
times 0.20, −0.18 and 0, respectively. LJ uses reduced units and
Δt = 0.02. Real uses Å, fs, kcal/mol, e and Δt = 0.2 fs. Metal uses Å,
ps, eV, e and Δt = 0.0002 ps. Physical fields are in V/Å. The pin input
converts SI values using e = 1.602176634e−19 C, N_A = 6.02214076e23/mol,
k_e = 8.9875517923e9 N m²/C² and 4184 J/kcal.

D = (0.125, −0.25, 0.375). The zero case sets D_z to zero with feedback
enabled. The additive case superposes a vacuum x field of 0.0625 on
feedback. Write d = qe2f D, k for the style Coulomb constant and
μ = Σ q (r + L image), P = μ/V. Vacuum gives U = −d·μ and e_z = d_z.
Feedback gives e_z = d_z − 4πkP_z and
U = −d_x μ_x − d_y μ_y + V e_z²/(8πk). Thus −∂U/∂z_i = q_i e_z,
and the reported field is e_z/qe2f. The extra field adds its own energy
and force to the totals. The direct configurational virial is zero by
convention. The six checks exclude kinetic stress.

After the first LJ vacuum step the replay assigns a fresh feedback field
with D_z = 0.5 to the borrowed fix. The next dipole must equal
μ_z(1) + 0.38 + Δt² [2 × 0.375 + 0.5 − 4π P_z(1)] within 1e−9 relative.
The two vacuum half kicks set the incoming relative velocity. The next
half kick must use the replacement field.

The device evaluates μ with one FP64 vector reduction per block of
owned atoms. Each block atomically adds its three components to a private
FP64 accumulator. Before each reduction a scalar kernel clears the accumulator and checks
the current cell. A tilt or missing required volume suppresses work until
retrieval reports the error. Factoring the
uniform field out of the sum gives the same energy above with a single
scalar addition per fix. Vacuum adds qD in the reduction pass when forces
are requested. Feedback uses a separate pass for q(d_x, d_y, e_z) once the
scalar kernel has evaluated the screened field. The observer repeats only the reductions
at its own phase so it samples the current positions and charges.
Each sample takes O(N) work and O(1) global scratch space.

For the positive-minus-negative separation s the two half kicks give
s(n+1) − 2s(n) + s(n−1) = −ω² Δt² (s(n) − s*) along feedback z,
where s* = V d_z/(4πk), ω² = 4πk times the force-to-acceleration
conversion divided by V and the reduced mass 1/2. Solving gives
s(n) = s* + (s(0) − s*) cos(nθ) + Δt v(0) sin(nθ)/sin θ with
cos θ = 1 − ω² Δt²/2. Other components use constant acceleration.
The centre drifts uniformly. Taking the floor of each unwrapped position
divided by its cell length gives independent images. Both ions cross
between steps 1 and 2. This calculation costs constant work per checkpoint.

Each line gives source and interpreter, style, mode, step, total potential,
primary field energy, E_z, primary P_z, observer P (xyz), μ (xyz),
positive-ion force (xyz) and the two charged image triples. The other
forces are its negative and zero. The neutral images stay fixed. Check
steps 1, 2 and 7 from fresh starts and repeat 2 and 7 with a run boundary
after step 1 on the same driver and Frame. Each nonzero component must
agree within 1e−9 relative and each zero within 1e−12 absolute in run
units. Missing or nonfinite values fail. Earlier gates keep their bounds.

```text
PRB93-144201+JCP151-064506/Python-3.12.16 lj vacuum 1 -13.5850875 -13.5850875 0.375 0.008202470238095238 0.011773839285714285 -0.014154821428571426 0.008202470238095238 19.78005 -23.780099999999997 13.780149999999999 0.125 -0.25 0.375 1 -1 0 0 0 0
PRB93-144201+JCP151-064506/Python-3.12.16 lj vacuum 2 -13.870349999999998 -13.870349999999998 0.375 0.00842892857142857 0.012000119047619048 -0.014381190476190476 0.00842892857142857 20.1602 -24.1604 14.160599999999999 0.125 -0.25 0.375 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 lj vacuum 7 -15.299287499999998 -15.299287499999998 0.375 0.009563898809523809 0.013132410714285713 -0.015514821428571428 0.009563898809523809 22.06245 -26.064899999999998 16.067349999999998 0.125 -0.25 0.375 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 lj feedback 1 -3.474791354935043 -3.474791354935043 0.27192501892758575 0.00820244637338914 0.011773839285714285 -0.014154821428571426 0.00820244637338914 19.78005 -23.780099999999997 13.780109907293754 0.125 -0.25 0.27192501892758575 1 -1 0 0 0 0
PRB93-144201+JCP151-064506/Python-3.12.16 lj feedback 2 -3.7202646673710165 -3.7202646673710165 0.2690801762741948 0.008428831758692058 0.012000119047619048 -0.014381190476190476 0.008428831758692058 20.1602 -24.1604 14.160437354602657 0.125 -0.25 0.2690801762741948 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 lj feedback 7 -4.933150423914692 -4.933150423914692 0.25483215123216185 0.009562653566060383 0.013132410714285713 -0.015514821428571428 0.009562653566060383 22.06245 -26.064899999999998 16.065257990981443 0.125 -0.25 0.25483215123216185 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 lj zero 1 -7.7073544272279655 -7.7073544272279655 -0.10307385907503794 0.008202357087674852 0.011773839285714285 -0.014154821428571426 0.008202357087674852 19.78005 -23.780099999999997 13.779959907293753 0.125 -0.25 -0.10307385907503794 1 -1 0 0 0 0
PRB93-144201+JCP151-064506/Python-3.12.16 lj zero 2 -7.810253036212859 -7.810253036212859 -0.10591533574301404 0.008428474616369194 0.012000119047619048 -0.014381190476190476 0.008428474616369194 20.1602 -24.1604 14.159837355500244 0.125 -0.25 -0.10591533574301404 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 lj zero 7 -8.30965051417533 -8.30965051417533 -0.12011287221233491 0.00955827867077913 0.013132410714285713 -0.015514821428571428 0.00955827867077913 22.06245 -26.064899999999998 16.057908166908938 0.125 -0.25 -0.12011287221233491 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 lj additive 1 -4.711049167435042 -3.474794479935042 0.27192501892758575 0.00820244637338914 0.011773854166666665 -0.014154821428571426 0.00820244637338914 19.780074999999997 -23.780099999999997 13.780109907293754 0.1875 -0.25 0.27192501892758575 1 -1 0 0 0 0
PRB93-144201+JCP151-064506/Python-3.12.16 lj additive 2 -4.980295917371016 -3.720277167371017 0.2690801762741948 0.008428831758692058 0.012000178571428571 -0.014381190476190476 0.008428831758692058 20.1603 -24.1604 14.160437354602657 0.1875 -0.25 0.2690801762741948 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 lj additive 7 -6.312283236414691 -4.933303548914691 0.25483215123216185 0.009562653566060383 0.01313313988095238 -0.015514821428571428 0.009562653566060383 22.063675 -26.064899999999998 16.065257990981443 0.1875 -0.25 0.25483215123216185 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 real vacuum 1 -313.2794891579988 -313.2794891579988 0.375 0.008202467099998919 0.011773838239682179 -0.014154819336507213 0.008202467099998919 19.78004824266606 -23.78009648533212 13.780144727998184 2.8825684788273787 -5.765136957654757 8.647705436482136 1 -1 0 0 0 0
PRB93-144201+JCP151-064506/Python-3.12.16 real vacuum 2 -319.8575859268432 -319.8575859268432 0.375 0.008428916019043296 0.012000114863490624 -0.014381182107933627 0.008428916019043296 20.160192970664248 -24.160385941328492 14.160578911992738 2.8825684788273787 -5.765136957654757 8.647705436482136 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 real vacuum 7 -352.8064761422454 -352.8064761422454 0.375 0.009563745042804203 0.013132359458712512 -0.015514718917425023 0.009563745042804203 22.06236389063702 -26.06472778127404 16.06709167191106 2.8825684788273787 -5.765136957654757 8.647705436482136 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 real feedback 1 -62.40953268443977 -62.40953268443977 -1.1091869384695627 0.008202135534612581 0.011773838239682179 -0.014154819336507213 0.008202135534612581 19.78004824266606 -23.78009648533212 13.779587698149136 2.8825684788273787 -5.765136957654757 -25.57845844767524 1 -1 0 0 0 0
PRB93-144201+JCP151-064506/Python-3.12.16 real feedback 2 -55.83224050337981 -55.83224050337981 -1.149979769954308 0.00842757097270066 0.012000114863490624 -0.014381182107933627 0.00842757097270066 20.160192970664248 -24.160385941328492 14.15831923413711 2.8825684788273787 -5.765136957654757 -26.519163489275584 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 real feedback 7 -18.05757966445759 -18.05757966445759 -1.352442263372491 0.009546449443228045 0.013132359458712512 -0.015514718917425023 0.009546449443228045 22.06236389063702 -26.06472778127404 16.038035064623116 2.8825684788273787 -5.765136957654757 -31.18805950265199 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 real zero 1 41.6934032701362 41.6934032701362 -1.4841713499476674 0.008202049386994613 0.011773838239682179 -0.014154819336507213 0.008202049386994613 19.78004824266606 -23.78009648533212 13.779442970150951 2.8825684788273787 -5.765136957654757 -34.2258044043026 1 -1 0 0 0 0
PRB93-144201+JCP151-064506/Python-3.12.16 real zero 2 51.53044998927237 51.53044998927237 -1.5249174171627387 0.008427226389391 0.012000114863490624 -0.014381182107933627 0.008427226389391 20.160192970664248 -24.160385941328492 14.15774033417688 2.8825684788273787 -5.765136957654757 -35.165431036225364 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 real zero 7 105.29835149455775 105.29835149455775 -1.726678679786065 0.009542229613565396 0.013132359458712512 -0.015514718917425023 0.009542229613565396 22.06236389063702 -26.06472778127404 16.030945750789865 2.8825684788273787 -5.765136957654757 -39.81815628331667 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 real additive 1 -90.91830876852818 -62.40960221583401 -1.1091869384695627 0.008202135534612581 0.011773852597618505 -0.014154819336507213 0.008202135534612581 19.78007236399909 -23.78009648533212 13.779587698149136 4.323852718241068 -5.765136957654757 -25.57845844767524 1 -1 0 0 0 0
PRB93-144201+JCP151-064506/Python-3.12.16 real additive 2 -84.88922608390243 -55.832518628956876 -1.149979769954308 0.00842757097270066 0.012000172295235935 -0.014381182107933627 0.00842757097270066 20.16028945599637 -24.160385941328492 14.15831923413711 4.323852718241068 -5.765136957654757 -26.519163489275584 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 real additive 7 -49.86082758172067 -18.060986702776432 -1.352442263372491 0.009546449443228045 0.013133062997592577 -0.015514718917425023 0.009546449443228045 22.06354583595553 -26.06472778127404 16.038035064623116 4.323852718241068 -5.765136957654757 -31.18805950265199 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 metal vacuum 1 -13.585084424665606 -13.585084424665606 0.375 0.008202467099998919 0.011773838239682179 -0.014154819336507213 0.008202467099998919 19.78004824266606 -23.78009648533212 13.780144727998184 0.125 -0.25 0.375 1 -1 0 0 0 0
PRB93-144201+JCP151-064506/Python-3.12.16 metal vacuum 2 -13.870337698662432 -13.870337698662432 0.375 0.008428916019043296 0.012000114863490624 -0.014381182107933627 0.008428916019043296 20.160192970664248 -24.160385941328492 14.160578911992738 0.125 -0.25 0.375 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 metal vacuum 7 -15.299136808614787 -15.299136808614787 0.375 0.009563745042804203 0.013132359458712512 -0.015514718917425023 0.009563745042804203 22.06236389063702 -26.06472778127404 16.06709167191106 0.125 -0.25 0.375 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 metal feedback 1 -2.706333481010133 -2.706333481010133 -1.1091869384695623 0.008202135534612581 0.011773838239682179 -0.014154819336507213 0.008202135534612581 19.78004824266606 -23.78009648533212 13.779587698149136 0.125 -0.25 -1.1091869384695623 1 -1 0 0 0 0
PRB93-144201+JCP151-064506/Python-3.12.16 metal feedback 2 -2.4211150972418665 -2.4211150972418665 -1.1499797699543075 0.00842757097270066 0.012000114863490624 -0.014381182107933627 0.00842757097270066 20.160192970664248 -24.160385941328492 14.15831923413711 0.125 -0.25 -1.1499797699543075 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 metal feedback 7 -0.783050766924168 -0.783050766924168 -1.3524422633724906 0.009546449443228045 0.013132359458712512 -0.015514718917425023 0.009546449443228045 22.06236389063702 -26.06472778127404 16.038035064623116 0.125 -0.25 -1.3524422633724906 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 metal zero 1 1.8079970856016256 1.8079970856016256 -1.4841713499476672 0.008202049386994613 0.011773838239682179 -0.014154819336507213 0.008202049386994613 19.78004824266606 -23.78009648533212 13.779442970150951 0.125 -0.25 -1.4841713499476672 1 -1 0 0 0 0
PRB93-144201+JCP151-064506/Python-3.12.16 metal zero 2 2.2345718049617105 2.2345718049617105 -1.5249174171627382 0.008427226389391 0.012000114863490624 -0.014381182107933627 0.008427226389391 20.160192970664248 -24.160385941328492 14.15774033417688 0.125 -0.25 -1.5249174171627382 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 metal zero 7 4.566168690699795 4.566168690699795 -1.7266786797860647 0.009542229613565396 0.013132359458712512 -0.015514718917425023 0.009542229613565396 22.06236389063702 -26.06472778127404 16.030945750789865 0.125 -0.25 -1.7266786797860647 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 metal additive 1 -3.9425910189267044 -2.7063364961767613 -1.1091869384695623 0.008202135534612581 0.011773852597618505 -0.014154819336507213 0.008202135534612581 19.78007236399909 -23.78009648533212 13.779587698149136 0.1875 -0.25 -1.1091869384695623 1 -1 0 0 0 0
PRB93-144201+JCP151-064506/Python-3.12.16 metal additive 2 -3.681145248908153 -2.42112715790838 -1.1499797699543075 0.00842757097270066 0.012000172295235935 -0.014381182107933627 0.00842757097270066 20.16028945599637 -24.160385941328492 14.15831923413711 0.1875 -0.25 -1.1499797699543075 2 -2 1 -1 1 -1
PRB93-144201+JCP151-064506/Python-3.12.16 metal additive 7 -2.162170124836202 -0.7831985100889813 -1.3524422633724906 0.009546449443228045 0.013133062997592577 -0.015514718917425023 0.009546449443228045 22.06354583595553 -26.06472778127404 16.038035064623116 0.1875 -0.25 -1.3524422633724906 2 -2 1 -1 1 -1
```

### Python displacement field and physical oscillation

From the repository root run

```sh
python3 regressions/md/electric-fields/pin_dfield.py > regressions/md/electric-fields/dfield.jsonl
python3 regressions/md/electric-fields/check_dfield.py cuda
```

Omit `cuda` for a host replay. The pins use Zhang and Sprik (PRB 93,
144201, 2016) and Cox and Sprik (JCP 151, 064506, 2019). The static
deck uses decimal arithmetic with e = 1.602176634e−19 C, Avogadro's
constant 6.02214076e23 and Coulomb constant 8.9875517923e9 SI.
For a cube of side 10, sum charge times unwrapped position to get M.
With c = e N_A / 4184 in real units and 1 otherwise, set d = c D.
Use k = c k_SI e / 1e−10 in physical units and 1 in LJ. Vacuum energy
is −d·M. Feedback replaces the axial term with V(d_z − 4πk M_z/V)²/(8πk).
Its negative derivative gives the screened force. The field readout divides
by c. Static absolute limits are 1e−12 in vacuum and 1e−13 with feedback.
Compare every force and all six zero virials, field diagnostics and Frame
energy. FP64 parity requires 1e−9 relative per nonzero value and 1e−12
absolute at zero.

The archived LJ driver cannot reproduce the physical table. The rounded
historical k = 14.399645 gave E_z = 0.13809744842959204 V/Å and
U = 0.052696244279044818 eV. With SI constants the metal deck gives
0.13809743640387992 V/Å and 0.05269623335027438 eV. At zero D the
unit mass pair starts at rest at z = 6 and 4. Its separation is
2 cos(ωt), ω² = 8πk ftm2v/V. Compare at 266 and 532 velocity-Verlet
steps of 0.0001 ps (0.1 fs) within 5e−5 Å, the final total energy
within 1e−6 eV and the field identity within 1e−13 V/Å. The zero-field
vacuum twin stays at rest exactly.

### Liquid displacement-field timing protocol

Use the same Verlet rebuild policy for all three runs. Construct the CPU
list with `NeighborList<>{2.5, 0.3}` and the CUDA list with
`NeighborList{2.5, 0.3}`. In LAMMPS use `neighbor 0.3 bin` and
`neigh_modify every 1 delay 0 check yes`. Each checks displacement every
step and rebuilds when an atom moves more than half the skin. Passing
`false` for the CPU check or using `check no` in LAMMPS forces a rebuild
every step, which measures a different workload from CUDA.

In LJ units place 36³ unit masses on a cubic lattice of spacing 1.08 in a
periodic cube of side 38.88. Start half a spacing from the origin, vary x
fastest, and alternate charges starting at +1. Draw x, y and z velocities
in atom order from a standard normal distribution with `std::mt19937`
seed 77 and share those exact velocities with LAMMPS. Use unshifted LJ
with unit epsilon and sigma, cutoff 2.5, and D = (0, 0, 0.375). Run each
mode from the same initial state. Record potential energy, pressure and
the itinerant dipole every step. After 20 velocity-Verlet steps at
dt = 0.001, time 100 more steps. Compare final Pz, Ez and field energy
against LAMMPS `compute dipole` and `fix efield` using the vacuum or
feedback expressions above. The closed forms remain the accuracy pins.
