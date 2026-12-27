# scf/adc

## Neutral singlets from Python

Reproduce [the short and extended spectra](ee_adc2.jsonl) with PySCF 2.15.1
and check them through the public API from the repository root.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for request in adc2:3 adc2x:3 adc2:4 adc2x:6; do
    python tools/pyscf_oracle/pin_scf.py "${request%:*}" --geom h2co --basis sto-3g \
        --cart --charge 0 --spin 0 --nstates "${request#*:}" --conv-tol 1e-12
done
for method in adc2 adc2x; do
    python tools/pyscf_oracle/pin_scf.py "$method" --geom h2co-stretched --basis sto-3g \
        --cart --charge 0 --spin 0 --nstates 4 --conv-tol 1e-12
done
python tools/pyscf_oracle/pin_scf.py adc2 --geom h2co-short --basis sto-3g \
    --cart --nstates 8 --conv-tol 1e-12
# Retain small independent Davidson directions in the extended searches.
export PYSCF_CONFIG_FILE=$(mktemp)
echo 'lib_linalg_helper_davidson_lindep = 1e-28' > "$PYSCF_CONFIG_FILE"
for request in h2co-short:12 h2co:32; do
    python tools/pyscf_oracle/pin_scf.py adc2x --geom "${request%:*}" --basis sto-3g --cart \
        --nstates "${request#*:}" --conv-tol 1e-12
done
rm "$PYSCF_CONFIG_FILE"
unset PYSCF_CONFIG_FILE
python tools/pyscf_oracle/pin_ee_water.py
export PYSCF_CONFIG_FILE=$(mktemp)
printf '%s\n' 'lib_linalg_helper_davidson_lindep = 1e-28' \
    'adc_radc_RADC_tol_residual = 1e-8' 'adc_radc_RADC_max_cycle = 200' > "$PYSCF_CONFIG_FILE"
for method in adc2 adc2x; do
    python tools/pyscf_oracle/pin_scf.py "$method" --geom h10-ring --basis sto-3g \
        --cart --nstates 10 --conv-tol 1e-12
done
rm "$PYSCF_CONFIG_FILE"
unset PYSCF_CONFIG_FILE
python regressions/scf/adc/ee_adc2.py
```

The formaldehyde geometry in Å is C(0,0,0), O(0,0,1.21), H(0,±0.943,−0.587).
PySCF uses `adc/radc.py:RADC.kernel` with `method_type="ee"` and
`adc/radc_ee.py:get_imds` and `matvec` for the singlet problem.
RHF and ADC energy tolerances are 1e-12 Ha. The Davidson residual
tolerance is 1e-5. The pin requires convergence for every requested root.

| PySCF 2.15.1 | S1 (eV) | S2 (eV) | S3 (eV) | S4 (eV) | S5 (eV) | S6 (eV) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ADC(2) | 4.535317180049 | 10.105182467933 | 13.464899171979 | 13.825987748505 | — | — |
| ADC(2)-x | 3.318442493959 | 9.264015851156 | 11.390787879381 | 11.417503340875 | 13.043828058016 | 13.256716917996 |

With `--nstates 1`, PySCF 2.15.1 gives 4.535317179759 and
3.318442442020 eV respectively. Its three-root ADC(2) run skips S3
and returns S4 instead. The first two JSON records retain the original
three-root runs as diagnostics. The replay checks every shorter request
and the full spectrum above in order, with absolute error below 1e-4 eV
per root. RHF and MP2 correlation must each be within 1e-6 Ha
of −112.353990369522 and −0.117214030417 Ha respectively.

For `h2co-stretched`, only the oxygen z coordinate changes to 1.30 Å.
PySCF 2.15.1 gives RHF −112.342107380222 Ha and MP2 correlation
−0.132132374753 Ha. Records five and six give the four ordered roots
for each method. Check requests for one through four states against
these spectra with the same tolerances. In particular, ADC(2)-x must
return 2.208710689, 8.394659416 and 10.172424599 eV within tolerance
when asked for three states. Previously that request exhausted the
iteration budget even though the four-state request converged.

For `h2co-short`, move oxygen to z = 1.15 Å. The third roots from
PySCF 2.15.1 are 14.458243684 eV and 12.352655992 eV. Check every
prefix through eight and twelve roots respectively. The eight-root
PySCF ADC(2)-x search missed S8 and returned 17.178881300 eV.
Its twelve-root search resolves both S8 (17.146656126 eV) and S9
(17.178882514 eV).

For the 1.21 Å formaldehyde geometry, select the record with `geom=h2co`,
`method=adc2x` and `nstates=32`. Compare both 16 and 32 states against this spectrum,
including S16 (19.968631899 eV) and S32 (26.100886920 eV). The extended
searches use a smaller linear dependence cutoff because PySCF reported
unconverged roots at its default. All energy and residual tolerances stand.

### Multi-root Davidson restart

When the basis grows from m to m+b columns, the leading m-by-m block
of Vᵀ M V is unchanged. Compute both new borders independently because
M is nonsymmetric. This takes D(2mb+b²) products in dimension D and
O((m+b)²) storage for the projection. A restart rotates the basis and
invalidates the entire block. Slicing the vectors for cache reuse keeps
the summation order for each dot product and Ritz vector component.

Residuals cannot reach a symmetry sector absent from the initial guesses.
Both variants seed the lowest singles diagonals up to half the Davidson
space, reserving the rest for corrections. The iterative solver refines
up to 2hv extra roots through restarts, where h and v count occupied and
virtual orbitals within 1e-8 Ha of the HOMO and LUMO respectively. Each
frontier pair can contribute a distinct symmetry component. Scaling the
two extra search directions by this multiplicity lets levels change order
as doubles mix in. A small residual alone cannot
certify the global ordering, so the replay uses larger PySCF searches.

The three-root replay exercises a restart of the nonsymmetric solver.
Right Ritz vectors need not be mutually orthogonal. For each retained
pair `(x, Mx)`, subtract `c q` from `x` and `c Mq` from its image for each
earlier orthonormal vector `q`, using the same `c = qᵀx`. Divide both by
the remaining vector norm. Linearity preserves the cached matrix products
and restores the identity overlap assumed by the projection `Vᵀ M V`.
This costs O(D k²) for k roots in dimension D and avoids extra applications
of M. Only residuals above the unchanged 1e-8 threshold expand the basis.
Restart only when these corrections would overflow the space. For searches
still active after 40 of 80 cycles, triple the space limit to retain more
correction directions between restarts. Storage for vectors and images
remains O(D k). Once every requested residual meets the threshold, stop
without requiring convergence of the unrequested neighbours.

### Degenerate frontier orbitals in H10

Place ten hydrogens at equal angles in the xy plane on a circle of radius
1.4 / (2 sin(π/10)) Å, starting on the positive x axis. Both frontier
levels are doubly degenerate. With only two extra search directions,
a request for two ADC(2)-x roots converged to S1 and S8 (6.83619441 eV).
Retaining eight extra directions resolves the S2/S3 pair at 4.84024247 eV.
PySCF 2.15.1 gives S2 at 7.20353530 eV for ADC(2). The replay uses RHF
energy and gradient thresholds of 1e-9 and compares every prefix of one
through ten roots to the ten-root PySCF runs above (Davidson residual
1e-8), with the same 1e-4 eV bound per root.

### ADC(2) and ADC(2)-x singles intermediate

In PySCF's `radc_ee.get_imds`, group the second-order terms that couple
both occupied and virtual indices by the contracted pair `ia`. Pack
`T[ID,ia] = 2 t[I,i,D,a] - t[i,I,D,a]` and
`V[ID,ia] = (ID|ai) - (iD|aI)/2`. Expanding `P = T Vᵀ` gives the four
direct and exchange coefficients 2, −1, −1 and 1/2. Interchanging the
external pairs ID and LA gives the remaining terms, so add `P + Pᵀ`
once to the singles matrix. The occupied-only and virtual-only corrections
remain separate. For o occupied and v virtual orbitals the product costs
O(o³v³) with O(o²v²) temporary storage.

### Neutral singles–doubles coupling

For both methods, write the trial singles as X and doubles as Y. For each
occupied–virtual pair JD, form the matrix
`P[JD,IC] = Σa X[I,a](JD|aC) − Σi (JD|Ii)X[i,C]`.
Adding `P[JD,IC] + P[IC,JD]` to IJCD gives the four singles-to-doubles
terms of PySCF's `radc_ee.matvec`.

For the reverse direction, the contribution to ID is

- `Σiab (2 Y[Ii,ba] − Y[Ii,ab])(ia|bD)`
- plus `Σiaj (Y[ij,Da] − 2 Y[ji,Da])(ia|jI)`.

The first product uses (ia|Db) = (ia|bD) after swapping dummy virtual
indices. The second swaps dummy occupied indices. Neither requires
symmetry of Y. Both products reuse P for their packed coefficients.
The coupling costs O(o²v³ + o³v²) per vector and uses one o²v² buffer,
shared with the extended doubles terms below.

### ADC(2)-x doubles contractions

For each trial vector, reshape its doubles part as `Y[IJ,CD]`. Occupied
indices are I, J, i, j and virtual indices are C, D, a, b. The ladder
terms of PySCF's `radc_ee.matvec` give `O Y + Y V` with
`O[IJ,ij]=(Ii|Jj)` and `V[ab,CD]=(aC|bD)`. Pack both once per solve.

For the mixed terms, let `P[IC,ia]=Y[Ii,Ca]`, `Q[IC,ia]=Y[Ii,aC]`,
`A[JD,ia]=(JD|ai)` and `B[JD,ia]=(iJ|Da)`. Compute
`T=(2P-Q) Aᵀ - P Bᵀ` and `Z=Q Bᵀ`. The contribution to IJCD is
`T[IC,JD] + T[JD,IC] - Z[ID,JC] - Z[JC,ID]`. Expanding the products
recovers the eight mixed terms without imposing pair symmetry on Y.
With o occupied and v virtual orbitals, the five products cost
O(o⁴v² + o²v⁴ + o³v³) per vector. The two packed mixed blocks and
four work arrays add six o²v² arrays of doubles.

Check three ordered roots using the same tolerances as above. Run this
PySCF input with one thread and the extended-search configuration above
(`lib_linalg_helper_davidson_lindep = 1e-28`).

```python
import pyscf
from pyscf import adc, gto, scf

chain = [("H", (0, 0, 2.54 * (i // 2) + 0.74 * (i % 2))) for i in range(40)]
h2co = "C 0 0 0; O 0 0 1.21; H 0 .943 -.587; H 0 -.943 -.587"
for atom, basis in [(h2co, "6-31g"), (chain, "sto-3g")]:
    mf = scf.RHF(gto.M(atom=atom, cart=True, basis=basis, verbose=0))
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-8, 200
    mf.chkfile = None
    mf.kernel()
    assert mf.converged
    solver = adc.ADC(mf)
    solver.method_type, solver.method = "ee", "adc(2)-x"
    solver.compute_properties = False
    solver.conv_tol, solver.tol_residual, solver.max_cycle = 1e-12, 1e-8, 80
    w = solver.kernel(nroots=3)[0]
    print(pyscf.__version__, basis, mf.e_tot, solver.e_corr, (w * 27.211386245988).tolist())
```

| PySCF 2.15.1 | RHF (Ha) | MP2 correlation (Ha) | Ordered roots (eV) |
| --- | ---: | ---: | --- |
| H2CO/6-31G | −113.807282799576 | −0.220645608437 | 3.238939372, 8.221740696, 8.650556645 |
| H40/STO-3G | −22.266622069121 | −0.268698993894 | 21.133159962, 21.294408865, 21.518851444 |

## H2CO ADC(2)/STO-3G — S1 excitation energy pin

Closed-shell **strict ADC(2)** electronic excitation (singlet EE manifold) for
the lowest root of formaldehyde / STO-3G. Product API: `ADC<RHF>::adc2(n_states)`
after `run(frame)`.

Literature / theory:

- J. Schirmer, *Beyond the random-phase approximation: A new approximation
  scheme for the polarization propagator*, Phys. Rev. A **26**, 2395 (1982).
  DOI [10.1103/PhysRevA.26.2395](https://doi.org/10.1103/PhysRevA.26.2395)
- A. B. Trofimov, J. Schirmer, *An efficient polarization propagator approach
  to valence electron excitation spectra*, J. Phys. B **28**, 2299 (1995).
  DOI [10.1088/0953-4075/28/12/003](https://doi.org/10.1088/0953-4075/28/12/003)
- Strict ADC(2) (not ADC(2)-x): second-order singles intermediate \(M_{ss}\),
  first-order singles–doubles coupling, zeroth-order doubles diagonal.
- Implementation twin: PySCF `adc.ADC` with `method='adc(2)'`,
  `method_type='ee'` (Loos et al., J. Chem. Phys. **158**, 044112 (2023)).

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂CO (formaldehyde), charge 0, singlet |
| Geometry (Å) | C(0,0,0); O(0,0,1.21); H(0,±0.943,−0.587) — `pin_scf` `h2co` preset |
| Basis | STO-3G |
| Angular convention | `cart=True` (no \(d\) shells; engine-neutral) |
| SCF | RHF, `conv_tol=1e-12` |
| ADC | `pyscf.adc.ADC(mf)`, `method='adc(2)'`, `method_type='ee'`, `nroots≥1`, `conv_tol=1e-12` |
| AO / MO | 12 AO; 8 occupied, 4 virtual spatial MOs |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py adc2 \
    --geom h2co --basis sto-3g --nstates 3 --conv-tol 1e-12
```

### Pinned values

| Quantity | Pin | Tolerance |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −112.353990369522 Ha | 1e-6 Ha (reference) |
| \(E_{\mathrm{corr}}^{\mathrm{MP2}}\) | −0.117214030417 Ha | 1e-6 Ha (diagnostic) |
| ADC(2) S1 \(\omega\) | 0.166669832218 Ha = **4.535317180049 eV** | **1e-4 eV** (product gate) |
| ADC(2) S2 \(\omega\) | 0.371358612315 Ha ≈ 10.105 eV | (diagnostic) |
| ADC(2) third returned root (S4) | 0.508095678166 Ha ≈ 13.826 eV | (diagnostic) |

CODATA \(1\,\mathrm{Ha}=27.211386245988\,\mathrm{eV}\)
(`units::kHartreeInEv`) — both sides of the eV gate use the same factor.

On this minimal basis the S1 (\(n\to\pi^*\)) is ~4.54 eV; CIS(D) on the same
geometry/basis is 4.545 eV (`reg_cisd-h2co-sto3g`). The pin is the PySCF
strict-ADC(2) root above, not an experimental band origin.

### Gates (product regression)

- ADC(2) S1: \(|\omega_{\mathrm{ours}}-\mathrm{pin}| < 10^{-4}\,\mathrm{eV}\).
- \(E_{\mathrm{RHF}}\) and MP2 \(E_{\mathrm{corr}}\): \(10^{-6}\) Ha.

### Performance

Fair wall-time protocol (`tools/pyscf_oracle/fair_bench.py`): same geom/basis,
median of ≥3 runs, ratio \(T_{\mathrm{atv}}/T_{\mathrm{pyscf}}\), target ≤ 10.

```bash
bash -lc '
  module load buildenv-gcc/2026.03-mpich
  export OPENBLAS_ROOT=$OPENBLASDIR
  export RUSTUP_TOOLCHAIN=stable-x86_64-unknown-linux-gnu
  export LD_LIBRARY_PATH=$LIBRARY_PATH:$LD_LIBRARY_PATH
  ~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
    --method adc2 --geom h2co --basis sto-3g --nstates 1 --repeat 3 \
    -- -- ./build/regressions/reg_adc2-h2co-sto3g
'
```

Recorded 2026-07-23 (login node, `OMP_NUM_THREADS=8`, Release build):

| Field | Value |
|---|---|
| PySCF median wall | 0.247 s |
| ATV median wall | 0.066 s |
| `ratio_atv_over_pyscf` | **0.267** |
| `within_10x` | **true** |

```text
~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
  --method adc2 --geom h2co --basis sto-3g --nstates 1 --repeat 3 \
  ./build/regressions/reg_adc2-h2co-sto3g
## → ratio_atv_over_pyscf=0.2669, within_10x=true
```


## H2CO ADC(2)-x/STO-3G — S1 excitation energy pin

Closed-shell **extended ADC(2)-x** electronic excitation (singlet EE manifold)
for the lowest root of formaldehyde / STO-3G. Product API:
`ADC<RHF>::adc2x(n_states)` after `run(frame)`.

Literature / theory:

- J. Schirmer, *Beyond the random-phase approximation: A new approximation
  scheme for the polarization propagator*, Phys. Rev. A **26**, 2395 (1982).
  DOI [10.1103/PhysRevA.26.2395](https://doi.org/10.1103/PhysRevA.26.2395)
- A. B. Trofimov, J. Schirmer, *An efficient polarization propagator approach
  to valence electron excitation spectra*, J. Phys. B **28**, 2299 (1995).
  DOI [10.1088/0953-4075/28/12/003](https://doi.org/10.1088/0953-4075/28/12/003)
- ADC(2)-x: same second-order singles intermediate \(M_{ss}\) and first-order
  singles–doubles coupling as strict ADC(2), plus **first-order** doubles–doubles
  (vvvv, oovv/ovvo, oooo).
- Implementation twin: PySCF `adc.ADC` with `method='adc(2)-x'`,
  `method_type='ee'` (Loos et al., J. Chem. Phys. **158**, 044112 (2023)).

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂CO (formaldehyde), charge 0, singlet |
| Geometry (Å) | C(0,0,0); O(0,0,1.21); H(0,±0.943,−0.587) — `pin_scf` `h2co` preset |
| Basis | STO-3G |
| Angular convention | `cart=True` (no \(d\) shells; engine-neutral) |
| SCF | RHF, `conv_tol=1e-12` |
| ADC | `pyscf.adc.ADC(mf)`, `method='adc(2)-x'`, `method_type='ee'`, `nroots≥1`, `conv_tol=1e-12` |
| AO / MO | 12 AO; 8 occupied, 4 virtual spatial MOs |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py adc2x \
    --geom h2co --basis sto-3g --nstates 3 --conv-tol 1e-12
```

### Pinned values

| Quantity | Pin | Tolerance |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −112.353990369522 Ha | 1e-6 Ha (reference) |
| \(E_{\mathrm{corr}}^{\mathrm{MP2}}\) | −0.117214030417 Ha | 1e-6 Ha (diagnostic) |
| ADC(2)-x S1 \(\omega\) | 0.121950512434 Ha = **3.318442496747 eV** | **1e-4 eV** (product gate) |
| ADC(2)-x S2 \(\omega\) | 0.340446186583 Ha ≈ 9.264 eV | (diagnostic) |
| ADC(2)-x S3 \(\omega\) | 0.418603691330 Ha ≈ 11.391 eV | (diagnostic) |

CODATA \(1\,\mathrm{Ha}=27.211386245988\,\mathrm{eV}\)
(`units::kHartreeInEv`) — both sides of the eV gate use the same factor.

Strict ADC(2) S1 on the same geometry/basis is 4.535 eV
(`reg_adc2-h2co-sto3g`); the −1.22 eV shift is the first-order doubles
correction. The pin is the PySCF ADC(2)-x root above, not an experimental
band origin.

### Gates (product regression)

- ADC(2)-x S1: \(|\omega_{\mathrm{ours}}-\mathrm{pin}| < 10^{-4}\,\mathrm{eV}\).
- \(E_{\mathrm{RHF}}\) and MP2 \(E_{\mathrm{corr}}\): \(10^{-6}\) Ha.

### Performance

Fair wall-time protocol (`tools/pyscf_oracle/fair_bench.py`): same geom/basis,
median of ≥3 runs, ratio \(T_{\mathrm{atv}}/T_{\mathrm{pyscf}}\), target ≤ 10.

```bash
bash -lc '
  module load buildenv-gcc/2026.03-mpich
  export OPENBLAS_ROOT=$OPENBLASDIR
  export RUSTUP_TOOLCHAIN=stable-x86_64-unknown-linux-gnu
  export LD_LIBRARY_PATH=$LIBRARY_PATH:$LD_LIBRARY_PATH
  ~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
    --method adc2x --geom h2co --basis sto-3g --nstates 1 --repeat 3 \
    -- -- ./build/regressions/reg_adc2x-h2co-sto3g
'
```

Recorded 2026-07-23 (login node, `OMP_NUM_THREADS=8`, Release build):

| Field | Value |
|---|---|
| PySCF median wall | 0.467 s |
| ATV median wall | 0.112 s |
| `ratio_atv_over_pyscf` | **0.240** |
| `within_10x` | **true** |

```text
~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
  --method adc2x --geom h2co --basis sto-3g --nstates 1 --repeat 3 \
  ./build/regressions/reg_adc2x-h2co-sto3g
## → ratio_atv_over_pyscf=0.2403, within_10x=true
```


## H2O IP-ADC(2)/STO-3G — lowest ionization potential pin

Closed-shell **strict ADC(2)** ionization potential (IP manifold, 1h / 2h1p
ISR) for the lowest root of water / STO-3G. Product API:
`ADC<RHF>::ip_adc2(n_states)` after `run(frame)`.

Literature / theory:

- J. Schirmer, *Beyond the random-phase approximation: A new approximation
  scheme for the polarization propagator*, Phys. Rev. A **26**, 2395 (1982).
  DOI [10.1103/PhysRevA.26.2395](https://doi.org/10.1103/PhysRevA.26.2395)
- J. Schirmer, L. S. Cederbaum, O. Walter, *New approach to the one-particle
  Green's function for finite Fermi systems*, Phys. Rev. A **28**, 1237 (1983).
- Strict ADC(2) (not ADC(2)-x): second-order occupied–occupied intermediate
  \(M_{ij}\), first-order 1h–2h1p coupling, zeroth-order 2h1p diagonal.
- Implementation twin: PySCF `adc.ADC` with `method='adc(2)'`,
  `method_type='ip'` (Loos et al., J. Chem. Phys. **158**, 044112 (2023)).

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂O (water), charge 0, singlet |
| Geometry (Å) | O(0,0,0.1173); H(0,±0.7572,−0.4692) — `pin_scf` `water` preset |
| Basis | STO-3G |
| Angular convention | `cart=True` (no \(d\) shells; engine-neutral) |
| SCF | RHF, `conv_tol=1e-12` |
| ADC | `pyscf.adc.ADC(mf)`, `method='adc(2)'`, `method_type='ip'`, `nroots≥1`, `conv_tol=1e-12` |
| AO / MO | 7 AO; 5 occupied, 2 virtual spatial MOs |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py ip-adc2 \
    --geom water --basis sto-3g --nstates 5 --conv-tol 1e-12 --ip-space 55
```

### Pinned values

| Quantity | Pin | Tolerance |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −74.963023138463 Ha | 1e-6 Ha (reference) |
| \(E_{\mathrm{corr}}^{\mathrm{MP2}}\) | −0.035545651647 Ha | 1e-6 Ha (diagnostic) |
| IP-ADC(2) IP1 | 0.304180883162 Ha = **8.277183500364 eV** | **1e-4 eV** (product gate) |
| IP-ADC(2) IP2 | 0.395907981066 Ha ≈ 10.773 eV | (diagnostic) |
| IP-ADC(2) IP3 | 0.604352918337 Ha ≈ 16.445 eV | (diagnostic) |
| IP-ADC(2) IP4 | 1.191953547066 Ha ≈ 32.435 eV | (diagnostic) |
| IP-ADC(2) IP5 | 1.403753901455 Ha ≈ 38.198 eV | (diagnostic) |

CODATA \(1\,\mathrm{Ha}=27.211386245988\,\mathrm{eV}\)
(`units::kHartreeInEv`) — both sides of the eV gate use the same factor.

On this minimal basis the lowest IP is ~8.28 eV (valence). The pin is the
PySCF strict IP-ADC(2) root above, not an experimental vertical IP.

### Gates (product regression)

- IP1: \(|\mathrm{IP}_{\mathrm{ours}}-\mathrm{pin}| < 10^{-4}\,\mathrm{eV}\).
- \(E_{\mathrm{RHF}}\) and MP2 \(E_{\mathrm{corr}}\): \(10^{-6}\) Ha.

### Performance

Fair wall-time protocol (`tools/pyscf_oracle/fair_bench.py`): same geom/basis,
median of ≥3 runs, ratio \(T_{\mathrm{atv}}/T_{\mathrm{pyscf}}\), target ≤ 10.

```bash
bash -lc '
  module load buildenv-gcc/2026.03-mpich
  export OPENBLAS_ROOT=$OPENBLASDIR
  export RUSTUP_TOOLCHAIN=stable-x86_64-unknown-linux-gnu
  export LD_LIBRARY_PATH=$LIBRARY_PATH:$LD_LIBRARY_PATH
  ~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
    --method ip-adc2 --geom water --basis sto-3g --nstates 1 --repeat 3 \
    -- -- ./build/regressions/reg_ip-adc2-h2o-sto3g
'
```

Recorded 2026-07-23 (login node, `OMP_NUM_THREADS=8`, Release build):

| Field | Value |
|---|---|
| PySCF median wall | 2.766 s |
| ATV median wall | 0.528 s |
| `ratio_atv_over_pyscf` | **0.191** |
| `within_10x` | **true** |

```text
~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
  --method ip-adc2 --geom water --basis sto-3g --nstates 1 --repeat 3 \
  ./build/regressions/reg_ip-adc2-h2o-sto3g
## → ratio_atv_over_pyscf=0.1907, within_10x=true
```


## H2 EA-ADC(2)/STO-3G — electron-attachment energy pin

Closed-shell **strict EA-ADC(2)** electron attachment (1p / 2p–1h manifold) for
the lowest root of H₂ / STO-3G. Product API: `ADC<RHF>::ea_adc2(n_states)` after
`run(frame)`.

Literature / theory:

- J. Schirmer, *Beyond the random-phase approximation: A new approximation
  scheme for the polarization propagator*, Phys. Rev. A **26**, 2395 (1982).
  DOI [10.1103/PhysRevA.26.2395](https://doi.org/10.1103/PhysRevA.26.2395)
- Intermediate-state representation of the electron-attachment propagator
  through second order (strict ADC(2), not ADC(2)-x): second-order singles
  intermediate \(M_{ab}\) on the virtual (1p) space, first-order
  singles–doubles coupling via \((ia|bc)\), zeroth-order 2p–1h doubles
  diagonal.
- Implementation twin: PySCF `adc.ADC` with `method='adc(2)'`,
  `method_type='ea'` (Loos et al., J. Chem. Phys. **158**, 044112 (2023)).

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (offline pin only;
**never** import/invoke PySCF from CMake, ctest, or Atomiverse C++).

### Geometry and settings

| Field | Value |
|---|---|
| Molecule | H₂, charge 0, singlet |
| Geometry (Å) | H(0,0,0); H(0,0,0.74) — `pin_scf` `h2` preset |
| Basis | STO-3G |
| Angular convention | `cart=True` (no \(d\) shells; engine-neutral) |
| SCF | RHF, `conv_tol=1e-12` |
| ADC | `pyscf.adc.ADC(mf)`, `method='adc(2)'`, `method_type='ea'`, `nroots≥1`, `conv_tol=1e-12` |
| AO / MO | 2 AO; 1 occupied, 1 virtual spatial MO |
| PySCF version | 2.14.0 |
| Pinned | 2026-07-23, venv `~/work/.x86_64` |

### Repro command

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py ea-adc2 \
    --geom h2 --basis sto-3g --cart --nstates 2 --conv-tol 1e-12
```

For new EA pins the adapter checks RHF and every requested Davidson root,
sets energy and residual thresholds to 1e-12, and requests full transition
moments. It sorts the signed energies and spin-summed pole strengths together.
Retain the H₂ bounds below. For additional roots use absolute energy error
at most 1e-7 Ha and for isolated roots compare dimensionless pole strengths
with an absolute tolerance of 1e-7.

### Pinned values

| Quantity | Pin | Tolerance |
|---|---|---|
| \(E_{\mathrm{RHF}}\) | −1.116759307396 Ha | 1e-6 Ha (reference) |
| \(E_{\mathrm{corr}}^{\mathrm{MP2}}\) | −0.013138073590 Ha | 1e-6 Ha (diagnostic) |
| EA-ADC(2) EA0 \(\omega\) | 0.684281565504 Ha = **18.620249979933 eV** | **1e-4 eV** (product gate) |
| EA-ADC(2) EA1 \(\omega\) | 1.920840843660 Ha ≈ 52.269 eV | (diagnostic) |

CODATA \(1\,\mathrm{Ha}=27.211386245988\,\mathrm{eV}\)
(`units::kHartreeInEv`) — both sides of the eV gate use the same factor.

On this minimal basis the lowest attachment eigenvalue is endothermic
(~18.62 eV): the LUMO is unbound relative to the N-electron ground state.
The pin is the PySCF strict-EA-ADC(2) root above, not an experimental EA.

### Gates (product regression)

- EA-ADC(2) EA0: \(|\omega_{\mathrm{ours}}-\mathrm{pin}| < 10^{-4}\,\mathrm{eV}\).
- \(E_{\mathrm{RHF}}\) and MP2 \(E_{\mathrm{corr}}\): \(10^{-6}\) Ha.

### Signed roots and pole strengths from Python

`ea_adc2.jsonl` records PySCF 2.15.1 output in the order below. Set the
Davidson dependence cutoff below the squared residual tolerance to keep
independent corrections near convergence. Every requested root must converge.
Run the pin commands in a PySCF environment and the replay with Atomiverse.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYSCF_CONFIG_FILE="$(mktemp)"
echo 'lib_linalg_helper_davidson_lindep = 1e-28' > "$PYSCF_CONFIG_FILE"
pin_ea() {
    python tools/pyscf_oracle/pin_scf.py ea-adc2 --cart --conv-tol 1e-12 "$@"
}
pin_ea --geom h2 --basis sto-3g --nstates 2
pin_ea --geom water --basis sto-3g --nstates 3
pin_ea --geom water --charge 2 --basis sto-3g --nstates 3
pin_ea --geom h2co --basis 6-31g --nstates 5
pin_ea --geom h2co --basis sto-3g --nstates 6
rm "$PYSCF_CONFIG_FILE"
unset PYSCF_CONFIG_FILE
python regressions/scf/adc/ea_adc2.py
```

Keep the H₂ EA0 and reference energy gates above. Require every other
root within \(10^{-7}\) Ha and every isolated spin-summed strength within
\(10^{-7}\) absolute. Water with charge +2 tests negative roots. Formaldehyde
in STO-3G requests six roots from only four virtual orbitals. The replay
must fail with either `--control sign` or `--control strength`.

For \(o\) occupied and \(v\) virtual orbitals, use PySCF
`radc_ea.get_imds` and `matvec` conventions. Let \(P\) swap particles in
\(B_{ibc,a}=(ic|ab)\), \(G=2I-P\) and
\(S=(I+P)/2+\sqrt{3}(I-P)/2\). Since \(S^2=G\) commutes with the
2p–1h diagonal, transforming by \(\mathrm{diag}(I,S)\) gives symmetric
couplings \(SB\) and \((SB)^T\). A unit Ritz vector \(y\) represents
\(U=(y_1,S^{-1}y_2)\) in the original metric. The occupied doubles
transition in `get_trans_moments_orbital` includes the antisymmetric
part, so \(-t G S^{-1}=-t S\). Combine this with \(-t_1^{(2)}\) from
`radc_amplitudes.compute_amplitudes` and the virtual identity plus
quadratic doubles correction to obtain \(2\|TU\|^2\). Packing the coupling
once costs \(O(ov^3)\) storage and each matrix application costs
\(O(ov^3)\) work. Only small or near-complete solves form a dense matrix.

A converged residual alone can miss a disconnected symmetry sector.
For linear CO₂ at 1.4 Å bond length in STO-3G, compare the partial
spectrum and strengths with all 180 roots in the Python binding test.
At convergence count roots below a shift \(x\) just below the highest
requested energy. Retain low doubles explicitly in \(A\) and eliminate
the positive block \(D-xI\) of the remaining doubles. By congruence the
negative eigenvalue count of \(A-xI-C^T(D-xI)^{-1}C\) equals that of
the full shifted operator, where \(C\) couples the blocks. If roots are
missing, restart with the Ritz vectors and negative directions \(u\)
extended by \(-(D-xI)^{-1}Cu\). This check costs \(O(ov^4)\) for the
contraction plus a diagonalization of order at most \(v+n_{states}\).

### Performance

Fair wall-time protocol (`tools/pyscf_oracle/fair_bench.py`): same geom/basis,
median of ≥3 runs, ratio \(T_{\mathrm{atv}}/T_{\mathrm{pyscf}}\), target ≤ 10.

```bash
bash -lc '
  module load buildenv-gcc/2026.03-mpich
  export OPENBLAS_ROOT=$OPENBLASDIR
  export RUSTUP_TOOLCHAIN=stable-x86_64-unknown-linux-gnu
  export LD_LIBRARY_PATH=$LIBRARY_PATH:$LD_LIBRARY_PATH
  export OMP_NUM_THREADS=8
  ~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
    --method ea-adc2 --geom h2 --basis sto-3g --nstates 1 --repeat 3 \
    ./build/regressions/reg_ea-adc2-h2-sto3g
'
```

Recorded 2026-07-23 (login node, `OMP_NUM_THREADS=8`, Release build):

| Field | Value |
|---|---|
| PySCF median wall | 0.735 s |
| ATV median wall | 0.157 s |
| `ratio_atv_over_pyscf` | **0.213** |
| `within_10x` | **true** |

```text
~/work/.x86_64/bin/python tools/pyscf_oracle/fair_bench.py \
  --method ea-adc2 --geom h2 --basis sto-3g --nstates 1 --repeat 3 \
  ./build/regressions/reg_ea-adc2-h2-sto3g
## → ratio_atv_over_pyscf=0.2135, within_10x=true
```

## Ordinary and CVS IP-ADC(2) on water and formaldehyde

The standalone C++20 client `cvs-ip-adc2.cpp` links to `atomiverse` with
HF enabled. It calls `RHF::run(const Frame&)`, then `ADC<RHF>::ip_adc2`
and `cvs_ip_adc2`. It also checks repeated projections and the identity
projection onto all occupied orbitals. Run with `--ordinary-as-cvs` for a
negative control. Exit 2 indicates a numerical mismatch on water.

With the HF Python extension and matching molpy installed, run
`python regressions/scf/adc/ip_adc2.py` from the project root. The client
reads `ip_adc2.jsonl`, the six PySCF outputs below compacted with `jq -c .`.
It checks each spectrum, the all-occupied projection, repeated CVS calls and
the unchanged Frame energy. The core weights are PySCF diagnostics only.
Add `--cuda` with an FP64 CUDA build to run each record through both
Python interfaces. Each CUDA call solves RHF on the read-only Frame.
The replay checks device execution, unchanged input columns and energy,
and agreement with CPU to 1e-9 relative with zero absolute tolerance
for RHF energy, MP2 correlation and every root. Adding `--ordinary-as-cvs`
substitutes ordinary roots on the selected backend (CUDA with `--cuda`,
CPU otherwise) and must fail with a water core IP mismatch.

Both inputs are neutral singlets in Cartesian STO-3G. Positions in Å are
O(0,0,0.1173), H(0,±0.7572,−0.4692) for water and C(0,0,0),
O(0,0,1.21), H(0,±0.943,−0.587) for formaldehyde. RHF tolerance,
PySCF ADC energy tolerance and ADC residual tolerance are 1e-12.
Also set CPU RHF `conv_tol_grad` to 1e-12 to resolve individual orbital
energies for the relative CPU comparison.
Require finite values, converged calculations, the exact root count,
absolute error <1e-4 eV per sorted root and ≤1e-6 Ha each for RHF and
all-electron MP2. Conversion uses 27.211386245988 eV/Ha.

### Pin commands

PySCF 2.15.1 reported unconverged roots for short Davidson runs. The
commands below supply complete diagonal guess spaces through `--ip-space`.
The pin checks every printed convergence flag before selecting the lowest
`--nstates` roots. Each call prints one JSON record.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pin_ip_adc() {
    set -o pipefail
    python tools/pyscf_oracle/pin_scf.py ip-adc2 --basis sto-3g --cart --conv-tol 1e-12 "$@" | jq -ce .
}
pin_ip_adc --geom water --nstates 5 --ip-space 55
pin_ip_adc --geom water --nstates 1 --ip-space 19 --ncvs 1
pin_ip_adc --geom h2co --nstates 5 --ip-space 264
pin_ip_adc --geom h2co --nstates 1 --ip-space 61 --ncvs 1
pin_ip_adc --geom h2co --nstates 2 --ip-space 114 --ncvs 2
pin_ip_adc --geom h2co --nstates 114 --ip-space 114 --ncvs 2
```

### Operator and ordering

PySCF `adc/radc.py:RADC.kernel` uses `radc_ao2mo.transform_integrals_incore`
and `radc_amplitudes.compute_amplitudes_energy` before dispatching to
`radc_ip` or `radc_ip_cvs`. The reference functions are `get_imds`,
`get_diag`, `matvec` and `get_init_guess` in those modules, followed by
`lib.linalg_helper.davidson_nosym1`.

For o occupied, v virtual and c selected occupied orbitals, retain one-hole
indices i < c and ordered triples (a,j,k) with j < c or k < c. For each a,
store c full rows followed by o−c rows of width c. This permutes PySCF's
three sectors while keeping both exchange partners. The dimension is
d = c + vc(2o−c). All occupied orbitals contribute to MP2 and to the
internal contraction in M. Only its two external indices are projected.

For each virtual d, the CPU packs the columns (l,e) of the one-hole
intermediate with l running over all occupied orbitals and e over all
virtuals. In row i define E = (t[l,i,d,e] − t[i,l,d,e])/4,
A = t[i,l,d,e]/2 − E, V = (id|el), W = (ie|dl) and Z = (ld|ei).
Collecting the coefficients of each integral in PySCF `get_imds` gives
the correction A Vᵀ + V Aᵀ + E Wᵀ + Z Eᵀ. Three matrix products per d
suffice because the first two terms are transposes. Keeping W and Z
separate preserves the check for asymmetric input. The work is O(c²ov²)
with O(cov + c²) temporary storage.

The dense CPU calculation fills the signed blocks directly. With
B[(a,j,k),i] = (ja|ki), exchange P swapping j and k, and diagonal
D = εⱼ + εₖ − εₐ, the blocks are −M, −Bᵀ(2I−P), −B and −D.
These are the columns of the projected PySCF action. After zeroing d²
entries, filling the blocks costs O(cd). The nonsymmetric dense solve
costs O(d³) time and O(d²) storage.

### Low roots and integral reuse

For a few low roots, use the same similarity transform S described below.
Let A = −M, U = SB and L = −D. For x below the smallest diagonal of L,
L − xI is positive definite. By block elimination, the number of eigenvalues
below x equals the number below x of A − Uᵀ(L − xI)⁻¹U. Each count costs
O(dc² + c³) with O(dc) space. Bisection to a bracket width of 1e-13 Ha
retains multiplicities. Use the dense operator if the estimated work of
50 counts per root exceeds the dense cost, if negative roots need filtering,
or if the requested roots cannot all be bracketed safely below the first
pole. This includes uncoupled satellites at the pole.

For a cached RHF Coulomb tensor, the CPU transform follows the block
selection in PySCF `adc/radc_ao2mo.py:transform_integrals_incore`. Two
pair contractions share the (ia|AO pair) intermediate and produce (ia|pj)
for all p and occupied j. This takes O(N⁵) work. Each half transform has ovN(N+1)/2
elements and the output has ovNo elements for o occupied,
v virtual and N total orbitals in a square basis.

Bound the discarded Cartesian Frobenius norm a using the Schwarz bound Q
of each shell pair. Give a pair weight w = mQ², with m counting ordered
Cartesian AO pairs. For pairs excluded entirely, replace Q by the screening
threshold and sum their weights into D. With R the retained weight sum,
a² = D(2R+D) + Σ wᵢwⱼ, where the sum covers ordered retained pairs i,j
whose product QᵢQⱼ fell below threshold. Each term bounds the squared
norm of its discarded quartet. Sorting by Q and accumulating prefix sums
costs O(N² log N). Let p and q be the largest Gram eigenvalues of the
occupied and virtual coefficient blocks in Cartesian coordinates.
The errors in the ovvo and ovoo tensors are at
most δ = apq and b = ap√(pq). Let G be the cached ovvo Frobenius norm and
g twice the positive occupied–virtual gap. The MP2 energy and symmetrized
M correction are bilinear contractions of ovvo with its denominator-scaled
copy. Exchange has norm one, so 2I−P has norm three. Expanding both factors
bounds either change by 3δ(2G+δ)/g. The symmetric coupling contributes at
most √3 b to the operator norm. By the symmetric eigenvalue perturbation
bound, reuse the cache only when their sum is at most 1e-8 Ha. Otherwise
transform the original working integrals.

### Device algorithm and comparison

Compile the same client as CUDA C++20 and link to `atomiverse` to exercise
`cuda::scf::ADC{gpu}.ip_adc2(frame, count)` and
`cvs_ip_adc2(frame, core, count)`. Each call solves the borrowed RHF on
the read-only Frame. Compare RHF and MP2 energies and each sorted root
to CPU at 1e-9 relative in FP64, in addition to the absolute gates above.

Write S = (I+P)/2 + √3 (I−P)/2. Since P² = I, S² = 2I−P.
D commutes with S because exchanging the holes preserves their energy
sum. Similarity by diag(I,S) therefore gives the symmetric blocks
−M, −(SB)ᵀ, −SB and −D with the same eigenvalues, including multiplicities.
For gᵢ = (ia|jb) stored by (a,j,b), form Xᵢ = [2gᵢ − (ib|ja)] /
(εᵢ + εⱼ − εₐ − εᵦ). The MP2 energy is the sum of Xᵢ·gᵢ over all i.
The correction to M is the symmetric part of Xᵀg on the selected columns,
by interchanging a and b in the exchange terms of `get_imds`.

The occupied-slice transformation costs O(o n⁴) for n AO functions.
The stored MO blocks cost O(o²v(v+c)). A panel of width m uses
O(dm + m²) scratch in addition to O(dc) operator storage. Applying the
operator costs O(dcm), projection O(dm²) and each Jacobi sweep O(m³).
Use batched cuSOLVER Jacobi through order 32 and device cyclic Jacobi
above that to avoid per-sweep host norm transfers. Use the identity panel
through d = 215. Larger operators use a 64-column
restarted Davidson space, up to 16 requested roots and 48 steps.
Start from low diagonal coordinates including two-hole configurations.
Precondition by the diagonal and reorthogonalize twice. Select the lowest
real roots strictly above −1e-6 Ha, excluding padding. Retain their
Ritz vectors at restart. Stop expanding a root at residual norm below
1e-10 Ha. All requested roots must meet this bound.

### PySCF 2.15.1 output

All six records returned `converged=true` and `adc_converged=true`.
The RHF and MP2 values are common to all projections of a molecule.
Water gave −74.96302313846287 and −0.03554565164691782 Ha, respectively.
Formaldehyde gave −112.35399036952246 and −0.11721403041668992 Ha.

For formaldehyde with c = 2, the squared one-hole amplitudes after
`radc_ip_cvs.renormalize_eigenvectors` peak at root 1 for carbon
(0.8286922953403802) and root 50 for oxygen (0.7713308431004727).
The two-root pin matches the first two rows of the complete spectrum.
Root 2 is a satellite. Indices below start at 1.

| Geometry | Core count | Root | IP (Ha) | IP (eV) |
| --- | ---: | ---: | ---: | ---: |
| water | ordinary | 1 | 0.3041808831610892 | 8.277183500342145 |
| water | ordinary | 2 | 0.3959079810655287 | 10.773204990643405 |
| water | ordinary | 3 | 0.604352918363041 | 16.44528069046676 |
| water | ordinary | 4 | 1.1919535470659655 | 32.43470835648742 |
| water | ordinary | 5 | 1.4037539014547147 | 38.19808960679681 |
| water | 1 | 1 | 19.93839854524692 | 542.5514639411591 |
| h2co | ordinary | 1 | 0.2539935792350487 | 6.911517388565868 |
| h2co | ordinary | 2 | 0.4535310959631813 | 12.341209826820375 |
| h2co | ordinary | 3 | 0.456538247722268 | 12.423038594837184 |
| h2co | ordinary | 4 | 0.5666312688678534 | 15.418822316217435 |
| h2co | ordinary | 5 | 0.7336646036345729 | 19.964030904510054 |
| h2co | 1 | 1 | 19.900246240632615 | 541.5132868441248 |
| h2co | 2 | 1 | 10.827162083283069 | 294.6220893961317 |
| h2co | 2 | 2 | 11.764438322481945 | 320.1266751601593 |
| h2co | 2 | 3 | 11.764438322481979 | 320.12667516016023 |
| h2co | 2 | 4 | 11.857852635302354 | 322.66860810721903 |
| h2co | 2 | 5 | 11.926198160558293 | 324.5283845931433 |
| h2co | 2 | 6 | 11.956635521510847 | 325.35662737833184 |
| h2co | 2 | 7 | 11.95663552151089 | 325.356627378333 |
| h2co | 2 | 8 | 12.04577937634156 | 327.7823552435866 |
| h2co | 2 | 9 | 12.045779376341631 | 327.78235524358854 |
| h2co | 2 | 10 | 12.093945340327302 | 329.093017893513 |
| h2co | 2 | 11 | 12.093945340327314 | 329.0930178935133 |
| h2co | 2 | 12 | 12.187359661989792 | 331.634951081178 |
| h2co | 2 | 13 | 12.187359661989857 | 331.63495108117974 |
| h2co | 2 | 14 | 12.211335607229467 | 332.2873697877074 |
| h2co | 2 | 15 | 12.21387344160666 | 332.3564277791736 |
| h2co | 2 | 16 | 12.213873441606717 | 332.35642777917514 |
| h2co | 2 | 17 | 12.217905523604426 | 332.46614631979025 |
| h2co | 2 | 18 | 12.28614252621943 | 334.32296975421565 |
| h2co | 2 | 19 | 12.289771029384493 | 334.42170635533495 |
| h2co | 2 | 20 | 12.304749958217974 | 334.82930377337397 |
| h2co | 2 | 21 | 12.304749958217979 | 334.82930377337414 |
| h2co | 2 | 22 | 12.375286394186954 | 336.7486979769413 |
| h2co | 2 | 23 | 12.375286394187002 | 336.7486979769426 |
| h2co | 2 | 24 | 12.40044258790549 | 337.43323288069524 |
| h2co | 2 | 25 | 12.40044258790549 | 337.43323288069524 |
| h2co | 2 | 26 | 12.403532835584382 | 337.51732280388137 |
| h2co | 2 | 27 | 12.403532835584409 | 337.5173228038821 |
| h2co | 2 | 28 | 12.492676684012336 | 339.9430504949082 |
| h2co | 2 | 29 | 12.493856909568006 | 339.975166068361 |
| h2co | 2 | 30 | 12.493856909568057 | 339.97516606836234 |
| h2co | 2 | 31 | 12.513308766989448 | 340.50447807385774 |
| h2co | 2 | 32 | 12.543380458704661 | 341.32277049219067 |
| h2co | 2 | 33 | 12.573490215733969 | 342.142098720488 |
| h2co | 2 | 34 | 12.592639732612083 | 342.66318362068245 |
| h2co | 2 | 35 | 12.660770755680243 | 344.51712320472444 |
| h2co | 2 | 36 | 12.660770755680264 | 344.517123204725 |
| h2co | 2 | 37 | 12.681783641765128 | 345.0889129641232 |
| h2co | 2 | 38 | 12.681783641765161 | 345.0889129641241 |
| h2co | 2 | 39 | 12.737896744867717 | 346.6158282861087 |
| h2co | 2 | 40 | 12.753228866351034 | 347.0330365657616 |
| h2co | 2 | 41 | 12.753228866351074 | 347.03303656576276 |
| h2co | 2 | 42 | 12.84987770363826 | 349.66298540741 |
| h2co | 2 | 43 | 12.850067068419841 | 349.668138285623 |
| h2co | 2 | 44 | 13.082735883313173 | 355.99937927508176 |
| h2co | 2 | 45 | 13.08865577874537 | 356.1604678362231 |
| h2co | 2 | 46 | 13.200126180424599 | 359.193731991312 |
| h2co | 2 | 47 | 13.200126180424613 | 359.1937319913124 |
| h2co | 2 | 48 | 13.389233127834155 | 364.3395941790732 |
| h2co | 2 | 49 | 13.400494512679757 | 364.6460320717716 |
| h2co | 2 | 50 | 19.900246357746198 | 541.5132900309477 |
| h2co | 2 | 51 | 20.95070587590314 | 570.0977497152907 |
| h2co | 2 | 52 | 20.950705875903157 | 570.0977497152911 |
| h2co | 2 | 53 | 21.044120207705376 | 572.6396831788721 |
| h2co | 2 | 54 | 21.14290307493208 | 575.3277019334641 |
| h2co | 2 | 55 | 21.142903074932153 | 575.3277019334662 |
| h2co | 2 | 56 | 21.201238535577684 | 576.9150906849293 |
| h2co | 2 | 57 | 21.232046929762834 | 577.7534297987202 |
| h2co | 2 | 58 | 21.232046929762877 | 577.7534297987213 |
| h2co | 2 | 59 | 21.280212893748434 | 579.0640924486427 |
| h2co | 2 | 60 | 21.28021289374857 | 579.0640924486463 |
| h2co | 2 | 61 | 21.37362721541098 | 581.6060256363091 |
| h2co | 2 | 62 | 21.37362721541103 | 581.6060256363105 |
| h2co | 2 | 63 | 21.397603190120304 | 582.2584451447485 |
| h2co | 2 | 64 | 21.40014099502786 | 582.3275023343051 |
| h2co | 2 | 65 | 21.40014099502789 | 582.3275023343059 |
| h2co | 2 | 66 | 21.446470645804418 | 583.5881963562277 |
| h2co | 2 | 67 | 21.472410094171664 | 584.2940447047567 |
| h2co | 2 | 68 | 21.49101751163923 | 584.800378328507 |
| h2co | 2 | 69 | 21.49101751163924 | 584.8003783285072 |
| h2co | 2 | 70 | 21.507961074303775 | 585.261436156555 |
| h2co | 2 | 71 | 21.561553947608218 | 586.7197725320744 |
| h2co | 2 | 72 | 21.561553947608264 | 586.7197725320758 |
| h2co | 2 | 73 | 21.586710141326698 | 587.4043074358269 |
| h2co | 2 | 74 | 21.586710141326716 | 587.4043074358275 |
| h2co | 2 | 75 | 21.58980038900559 | 587.488397359013 |
| h2co | 2 | 76 | 21.5898003890056 | 587.4883973590133 |
| h2co | 2 | 77 | 21.678944245616815 | 589.9141252727181 |
| h2co | 2 | 78 | 21.679444823621793 | 589.9277466941578 |
| h2co | 2 | 79 | 21.680124462989145 | 589.9462406234908 |
| h2co | 2 | 80 | 21.68012446298919 | 589.946240623492 |
| h2co | 2 | 81 | 21.729648013490785 | 591.2938450844636 |
| h2co | 2 | 82 | 21.730302423677582 | 591.3116524928198 |
| h2co | 2 | 83 | 21.77890735276091 | 592.6342599915652 |
| h2co | 2 | 84 | 21.847038309101467 | 594.4881977598566 |
| h2co | 2 | 85 | 21.847038309101556 | 594.488197759859 |
| h2co | 2 | 86 | 21.868051195186375 | 595.059987519256 |
| h2co | 2 | 87 | 21.86805119518647 | 595.0599875192586 |
| h2co | 2 | 88 | 21.869279259734355 | 595.093404858006 |
| h2co | 2 | 89 | 21.939496419772183 | 597.0041111208917 |
| h2co | 2 | 90 | 21.939496419772222 | 597.0041111208928 |
| h2co | 2 | 91 | 22.036145270594886 | 599.6340603308591 |
| h2co | 2 | 92 | 22.037216228028484 | 599.6632025672378 |
| h2co | 2 | 93 | 22.26900343804591 | 605.970453865902 |
| h2co | 2 | 94 | 22.27296249872055 | 606.0781853950908 |
| h2co | 2 | 95 | 22.38639373384587 | 609.1648065464454 |
| h2co | 2 | 96 | 22.38639373384589 | 609.1648065464459 |
| h2co | 2 | 97 | 22.537824907611302 | 613.28545870546 |
| h2co | 2 | 98 | 22.57550068872541 | 614.3106689374752 |
| h2co | 2 | 99 | 22.64750201448934 | 616.2699248230607 |
| h2co | 2 | 100 | 22.8732794908038 | 622.4136429366979 |
| h2co | 2 | 101 | 22.984722221684812 | 625.4461541310088 |
| h2co | 2 | 102 | 23.175281422337683 | 630.6315341427008 |
| h2co | 2 | 103 | 31.7240924610323 | 863.2565332605859 |
| h2co | 2 | 104 | 31.72409246103236 | 863.2565332605875 |
| h2co | 2 | 105 | 32.05359985545829 | 872.2228862412205 |
| h2co | 2 | 106 | 32.05360803670395 | 872.2231088642562 |
| h2co | 2 | 107 | 32.1709897751059 | 875.4172286861373 |
| h2co | 2 | 108 | 32.170989775106015 | 875.4172286861403 |
| h2co | 2 | 109 | 32.36010269791125 | 880.5632534727014 |
| h2co | 2 | 110 | 32.36012737161574 | 880.5639248784044 |
| h2co | 2 | 111 | 40.910360014453815 | 1113.2276078157258 |
| h2co | 2 | 112 | 41.239955326059864 | 1122.196353144705 |
| h2co | 2 | 113 | 41.35725732852715 | 1125.38830324127 |
| h2co | 2 | 114 | 41.548468202942395 | 1130.5914161994165 |

## Dense neutral singlets of water

The two water rows of `ee_adc2.jsonl` cover all ten requested roots for
O(0,0,0), H(0,±0.757,0.587) Å in Cartesian STO-3G. The pin script uses
PySCF 2.15.1 `RADCEE.gen_matvec` to form the 110-dimensional matrix M.
For orthonormal columns B spanning singles and pair-symmetric doubles,
it checks that M preserves the subspace and diagonalizes BᵀMB.
The unrestricted coordinate search admits a spurious ADC(2) root at
55.9112196269 eV. Its normalized vector differs from its pair exchange
by 0.4411 in norm. The physical S10 is 55.9895712789 eV for ADC(2)
and 32.1708279513 eV for ADC(2)-x. Each root must agree within 1e-4 eV.

For n singles the dense solver uses d = n + n(n+1)/2 coordinates.
It copies each double amplitude into both exchanged slots and averages
the two output slots. This is the same restriction in an unnormalized
basis, with d matrix actions followed by an O(d³) eigensolve.
