# scf/dispersion

Archived oracle records and standalone cases. See the [molecular BJ replay](molecular-d3-bj/REFERENCE.md) for energy and force comparisons.


## Reference — H₂O molecular DFT-D3 (BJ) dispersion energy (PBE params)

### Method

Grimme **DFT-D3 with Becke–Johnson (rational) damping** evaluated as a
geometry-only additive correction on the fixed water geometry below, using
the **PBE** reference-functional parameters. Basis STO-3G is recorded for
protocol consistency with the molecular KS path; E_disp does not depend on
the electronic density or the basis.

Public API: `cpu::scf::D3BJ` (`include/atomiverse/cpu/scf/dftd3.h`). Mount it with
`eval.set_evaluator(cpu::scf::D3BJ{})` on a `cpu::Evaluate` driver or compose it
beside the mean-field method as a separate potential.

Formula (Grimme et al., *J. Comput. Chem.* **32**, 1456 (2011)):

\[
E_{\mathrm{disp}} = -\sum_{A<B}\left[
  \frac{s_6\,C_6^{AB}}{R_{AB}^6 + f(R_0^{AB})^6}
  + \frac{s_8\,C_8^{AB}}{R_{AB}^8 + f(R_0^{AB})^8}
\right],
\quad
f(R_0) = a_1 R_0 + a_2,\quad
R_0^{AB}=\sqrt{C_8^{AB}/C_6^{AB}}.
\]

PBE-D3(BJ) parameters: \(s_6=1\), \(s_8=0.7875\), \(a_1=0.4289\),
\(a_2=4.4407\) Bohr. Coordination numbers use the original Grimme form
(simple-dftd3 / PySCF `disp='d3bj'`); three-body ATM is off.

### Reference value

**E_disp (PBE-D3(BJ), H₂O) = −0.000359468656 Hartree**

at the pin geometry below.

Source: offline PySCF **2.14.0** + `pyscf-dispersion` (simple-dftd3 backend)
with `mf.disp = 'd3bj'`, `mf.xc = 'pbe'`. External-engine oracle — not a
golden snapshot of Atomiverse's own output. Primary literature: S. Grimme,
J. Antony, S. Ehrlich, H. Krieg, *J. Chem. Phys.* **132**, 154104 (2010)
(D3); S. Grimme, S. Ehrlich, L. Goerigk, *J. Comput. Chem.* **32**, 1456
(2011) (BJ damping).

### Geometry

PySCF oracle preset `water` from `tools/pyscf_oracle/pin_scf.py` [Å]:

| Atom | x | y | z |
|---|---|---|---|
| O | 0.000000 | 0.000000 | 0.117300 |
| H | 0.000000 | 0.757200 | −0.469200 |
| H | 0.000000 | −0.757200 | −0.469200 |

Gas-phase isolated molecule (no periodic images). A 20 Å cubic box may be
set on the Frame for SCF consumers; D3BJ ignores the box.

### Basis / angular convention

- Basis: **STO-3G** (protocol; E_disp is basis-independent)
- Angular: **Cartesian** (`cart=True`)

### Oracle: PySCF 2.14.0 (offline — nothing in CMake/ctest imports PySCF)

Interpreter: `~/work/.x86_64/bin/python` (pyscf **2.14.0**,
`pyscf-dispersion`).

#### Exact command (pin helper)

```bash
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py d3bj \
  --geom water --basis sto-3g --xc pbe
```

#### Pinned JSON excerpt (2026-07-23)

```json
{
  "basis": "sto-3g",
  "cart": true,
  "e_disp_ha": -0.0003594686557095473,
  "e_tot_no_disp_ha": -75.22556669754539,
  "e_tot_with_disp_ha": -75.22592616620109,
  "geom": "water",
  "method": "d3bj",
  "pyscf": "2.14.0",
  "xc": "pbe"
}
```

### Tolerance and its rationale

**1 × 10⁻⁶ Ha.** Job gate for the pure dispersion energy. With matching
geometry, PBE-BJ parameters, and the in-tree Grimme C6 tables, Atomiverse is
expected to track the simple-dftd3 / PySCF E_disp to micro-Hartree or better.
The window is the regression acceptance band.

### What is checked

`cpu::scf::D3BJ{}.run(frame).energy` returns E_disp [Hartree] within 1 × 10⁻⁶ Ha
of the pinned −0.000359468656 Ha. Non-finite or out-of-tolerance exits
non-zero with `got / want / tol`.


## Reference — H₂O molecular DFT-D4 dispersion energy (PBE params)

### Method

Grimme / Caldeweyher **DFT-D4** with Becke–Johnson (rational) damping
evaluated as a geometry-only additive correction on the fixed water geometry
below, using the **PBE** reference-functional parameters. Basis STO-3G is
recorded for protocol consistency with the molecular KS path; E_disp does not
depend on the electronic density or the basis.

Public API: `cpu::scf::D4` (`include/atomiverse/cpu/scf/dftd4.h`). Optional
fold-in on mean-field methods via `method.d4 = true` then
`method.energy_disp()` after `run()`.

Two-body formula (BJ damping; Caldeweyher et al., *J. Chem. Phys.* **150**,
154122 (2019)):

\[
E_{\mathrm{disp}}^{(2)} = -\sum_{A<B}\left[
  \frac{s_6\,C_6^{AB}}{R_{AB}^6 + f(R_0^{AB})^6}
  + \frac{s_8\,C_8^{AB}}{R_{AB}^8 + f(R_0^{AB})^8}
\right],
\quad
f(R_0) = a_1 R_0 + a_2,\quad
R_0^{AB}=\sqrt{3\,r_4^{A} r_4^{B}},\quad
C_8^{AB}=3\,C_6^{AB}\,r_4^{A} r_4^{B}.
\]

C6 coefficients are charge- and CN-dependent (EEQ2019 partial charges +
EN-weighted erf coordination numbers + reference polarizability
interpolation). PBE-D4 BJ parameters (SAW190103, BJ+ATM fit set):
\(s_6=1\), \(s_8=0.95948085\), \(a_1=0.38574991\), \(a_2=4.80688534\) Bohr.
The historical two-body water replay uses the default `s9 = 0`. For this geometry the
ATM contribution is ~3×10⁻¹¹ Ha and is absorbed by the 10⁻⁶ Ha gate.

### Reference value

**E_disp (PBE-D4, H₂O) = −0.000195303719 Hartree**

at the pin geometry below.

Source: offline PySCF **2.14.0** + `pyscf-dispersion` / libdftd4 backend with
`DFTD4Dispersion(mol, xc='pbe', version='d4', atm=True)` (PySCF default).
External-engine oracle — not a golden snapshot of Atomiverse's own output.
Primary literature: E. Caldeweyher, S. Ehlert, A. Hansen, H. Neugebauer,
S. Spicher, C. Bannwarth, S. Grimme, *J. Chem. Phys.* **150**, 154122 (2019).

### Geometry

PySCF oracle preset `water` from `tools/pyscf_oracle/pin_scf.py` [Å]:

| Atom | x | y | z |
|---|---|---|---|
| O | 0.000000 | 0.000000 | 0.117300 |
| H | 0.000000 | 0.757200 | −0.469200 |
| H | 0.000000 | −0.757200 | −0.469200 |

Gas-phase isolated molecule (no periodic images). A 20 Å cubic box may be
set on the Frame for SCF consumers; D4 ignores the box.

### Basis / angular convention

- Basis: **STO-3G** (protocol; E_disp is basis-independent)
- Angular: **Cartesian** (`cart=True`)

### Oracle: PySCF 2.14.0 (offline — nothing in CMake/ctest imports PySCF)

Interpreter: `~/work/.x86_64/bin/python` (pyscf **2.14.0**,
`pyscf-dispersion`).

#### Exact command (pin helper)

```bash
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py d4 \
  --geom water --basis sto-3g --xc pbe
```

#### Pinned JSON excerpt (2026-07-23)

```json
{
  "basis": "sto-3g",
  "cart": true,
  "e_disp_ha": -0.00019530371933102527,
  "geom": "water",
  "method": "d4",
  "pyscf": "2.14.0",
  "xc": "pbe"
}
```

### Tolerance and its rationale

**1 × 10⁻⁶ Ha.** Job gate for the pure dispersion energy. With matching
geometry, PBE-D4 parameters, EEQ2019 charges, and in-tree reference
polarizability tables, the comparison includes both BJ and ATM terms.
Set `s9 = 1` explicitly to match PySCF. The ATM contribution on H₂O is
only 3.34 × 10⁻¹¹ Ha, too small for this tolerance to detect its omission.

### What is checked

`cpu::scf::D4{.s9 = 1.0}.energy(frame)` returns E_disp [Hartree] within 1 × 10⁻⁶ Ha
of the pinned −0.000195303719 Ha. Non-finite or out-of-tolerance exits
non-zero with `got / want / tol`.

### Isolated PBE-D4 energies and Cartesian forces

The external pin [d4-molecular.jsonl](d4-molecular.jsonl) records the
`energy` and positive, atom-major `gradient` fields printed by standalone
dftd4 4.3.1 (multicharge 0.6.0). The XYZ decks give positions in Å and
the molecular charge in electrons. The isolated calculation ignores the
Frame box. Water uses the geometry above. The noncoplanar Br/Cl/C/O
cluster resolves the ATM term (+2.7008370443453 × 10⁻⁵ Ha), and distorted
ammonium exercises the +1 EEQ constraint.

From the repository root, with dftd4 4.3.1 on PATH, regenerate the six
records using

```sh
OMP_NUM_THREADS=1 python tools/dftd4_oracle/pin_molecular.py \
  --inputs tools/dftd4_oracle/inputs/molecular \
  --output regressions/scf/dispersion/d4-molecular.jsonl
```

Each geometry runs twice in fresh directories. Explicit BJ coefficients
keep the two-body fit fixed when switching ATM.

```sh
dftd4 --model d4 --qmodel eeq --charge "$Q" --zeta 3 2 --wfactor 6 \
  --param 1.0 0.95948085 0.38574991 4.80688534 --mbdscale "$S9" \
  --grad gradient.txt --json result.json "$XYZ"
```

Link [d4-molecular.cpp](d4-molecular.cpp) against `atomiverse` with HF
enabled. Feed each XYZ on standard input. Each line reports `s9` (0 or 1),
`D4::energy(frame)` in Ha and `D4::forces(frame)` in Ha/Bohr in XYZ order.
Require finite values, |E − E_ref| ≤ 10⁻⁶ Ha and |F + gradient_ref| ≤
10⁻⁷ Ha/Bohr for every component. Apply the same bounds to the on-minus-off
differences. These retain the molecular energy gate above and the
[analytic force gate](../../gpw/d4/REFERENCE.md) with isolated inputs.

With the HF-enabled Python package and molpy installed, run the same
checks from the repository root with
`python regressions/scf/dispersion/d4-molecular.py`. The replay calls
`atomiverse.scf.D4(charge=charge, s9=s9)` on the XYZ geometry and prints
the energy and forces for each pin. As a negative control, forcing
`s9=0` for both cluster evaluations must fail the ATM energy check by
about 2.70 × 10⁻⁵ Ha. Neutralizing ammonium and returning the gradient
instead of its negative must also fail the pin checks independently.

Run `python regressions/scf/dispersion/d4-molecular.py --backend cuda`
to evaluate the same records with `atomiverse.scf.CudaD4`. The replay
checks the same external bounds for both settings and their difference,
then compares each device result with the CPU at the FP64 bounds below.
All water x forces vanish by reflection through the yz plane. Only those
components and the oxygen y force use the absolute zero check.

For warm timings run
`python benchmarks/compare/d4_molecular.py --oracle /path/to/libdftd4.so`
with dftd4 4.3.1 or use `--cuda` for paired CPU and CUDA calls. The
isolated chain has `--waters` parallel monomers spaced 4 Å apart.
Run zero warms the models. Each sample sums separate energy and analytic
force evaluations at fixed geometry, with no self-consistency iterations.

The reference follows dftd4 `disp.f90:get_dispersion`,
`model/d4.f90:get_atomic_c6`, `damping/rational.f90:get_dispersion_derivs`
and `damping/atm.f90:get_atm_dispersion_derivs`. For R distinct element
reference states, Atomiverse evaluates the symmetric 23-point
Casimir–Polder quadrature once per state pair per call, using O(R²)
storage. Charged BJ and neutral ATM contractions share these coefficients
because only their weights change. For the multicharge
`model/eeq.f90:get_amat_0d` system M y = b, the adjoint solve
Mᵀ λ = (∂E/∂q, 0) gives the response λᵀ(db − dM y) by differentiation.
The symmetric EEQ matrix admits the same storage in row and column order.
LAPACK GESV factors it once with partial pivoting for the charges. GETRS
reuses those factors for the transpose solve in O(N²) work, avoiding a
second O(N³) factorization and a 3N × N charge Jacobian.
ATM weights use zero charges and retain the coordination derivative.

### Molecular device replay

Build the same client with CUDA and HF enabled. Run it without arguments
for the CPU and with `cuda` for `ATV::cuda::scf::D4`. Supply the same XYZ
to both invocations and check both outputs against the six pins and their
ATM differences above. Compare FP64 energies and each force component
with the CPU at 10⁻⁹ relative tolerance. For exact zeros, use 10⁻¹²
absolute in the corresponding units. For example, the water geometry
is invariant under reflection through the xz plane and exchange of the
two H atoms, so the O force along y vanishes exactly.

The device evaluates both directions of each pair. Row \(i\) contracts
the reference matrix against the weights of \(j\), then takes dot products
with the weights of \(i\) and their charge and coordination derivatives.
The energy receives half of each directed contribution. Each row owns the
full derivative with respect to its atom. The constrained EEQ matrix uses
one pivoted LU factorization for both the charge and transpose adjoint
solves. The final row reduction adds the derivatives of both coordination
numbers and the EEQ matrix.

A block scan compacts forward neighbours within 40 Bohr in index order.
For \(i<j<k\), the third edge must also satisfy the cutoff. Each triangle
adds its energy and squared-distance derivatives to its three edges.
With \(x,y,z\) the squared lengths, \(p=xyz\),
\(P=(x+y-z)(x-y+z)(-x+y+z)\), and \(f\) the ATM damping factor, the
energy is \(E=s_9\sqrt{|C_{6,ij}C_{6,jk}C_{6,ik}|}\,f
(p^{-3/2}+3Pp^{-5/2}/8)\). Differentiation uses
\(x\partial_x f=(16/6)f(1-f)\). Summing one third of each edge energy
counts every triangle once. Dividing the edge energy by twice its neutral
\(C_6\) gives the sensitivity for the coordination chain.

For \(N\) atoms, bounded reference counts and forward degrees \(d_i\),
pair work is \(O(N^2)\), triangle work is \(O(\sum_i d_i^2)\), and dense
factorization costs \(O(N^3)\). Workspace stays \(O(N^2)\) because the
device stores edge sums and visits each triangle without storing it.

### Perf (fair wall twin)

Protocol: `tools/pyscf_oracle/fair_bench.py --method d4 --geom water
--basis sto-3g --xc pbe --repeat 5 -- ./build/regressions/reg_dft-d4-h2o-pbe 2000`

Both sides loop **2000** evaluations (ATV via argv; PySCF in-process) so
process startup does not dominate the microsecond-scale kernel.

| side | median wall (5×) |
|---|---|
| Atomiverse `D4::energy` × 2000 | 0.02485 s |
| PySCF `DFTD4Dispersion.get_dispersion` × 2000 | 0.01143 s |
| **ratio** T_atv / T_pyscf | **2.17** |
| within_10x (≤ 10) | **true** |

Accuracy gate (single eval): PASS at 1e-6 Ha vs offline pin.
