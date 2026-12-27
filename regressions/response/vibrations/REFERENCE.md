# response/vibrations

## Cartesian RHF matrix replay

Regenerate the unprojected PySCF 2.15.1 pins from the repository root.

```sh
v=regressions/response/vibrations
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 python tools/pyscf_oracle/pin_rhf_hessian.py --input "$v/rhf_hessian.json" > "$v/rhf_hessian_pyscf.jsonl"
```

The first geometry uses the sine and cosine expressions below at full
precision. Distorted water adds mixed-axis couplings and linear H₂ leaves
one internal mode. PySCF `hessian/rhf.py` (`HessianBase.kernel`) adds nuclear
repulsion to the electronic response. The pin reorders atom pairs and
axes with `transpose(0, 2, 1, 3)` before flattening each atom-axis pair.
Only the independent frequency calculation uses `thermo.harmonic_analysis`.

The live rows in `benchmarks/scf/bench_rhf_hessian.py` compare
`scf.RHFHessian(rhf).run(frame)` to this same PySCF calculation, including
an STO-3G chain. Both use fresh RHF with energy and gradient thresholds
of 1e-12 and 1e-10. PySCF uses `conv_tol_cpscf=1e-12`. Atomiverse solves
the singlet response in density form in `cpu/scf/internal/cphf_pack.cpp`.
The total energy must agree within 1e-8 Ha. Convert eV/Å² to Ha/Bohr² by
multiplying by the squared Bohr radius in Å and dividing by eV per Hartree.
The absolute limit is 1e-6 Ha/Bohr² on each returned entry, the antisymmetric
part H − Hᵀ and each of the three Cartesian translation residuals.
Before returning the matrix, Atomiverse averages each off-diagonal pair
as (Hᵢⱼ + Hⱼᵢ)/2 in `cphf_pack.cpp`. The symmetry check therefore tests
the public result, not the unsymmetrized CPHF assembly. The benchmark
compares the unprojected matrices without further averaging.

Run the eight-water chain (24 atoms, 152 Cartesian 6-31G* orbitals) with
both Python packages installed. Each repeat starts fresh from MINAO,
runs Atomiverse then PySCF, and reports SCF iterations and wall times.
The final record gives the best time for each engine.

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 python -m benchmarks.compare.rhf_hessian --system water_chain8 --repeat 5
```

For the independent frequency replay build with HF and VIB enabled.
With Ninja, GCC and OpenBLAS in `build/hf`, reuse its public compile and link flags.

```sh
cd build/hf
flags=$(ninja -t commands atv_tests | sed -n '/test_response.cpp.o .* -c /{s/.*\/c++ //;s/ -MD .*//;p;q;}')
c++ $flags ../../regressions/response/vibrations/h2o_rhf_freq.cpp -o h2o_rhf_freq libatomiverse.a _deps/spdlog-build/libspdlog.a -lopenblas -fopenmp libmolpy_cxx.a libmolcxx.a -ldl -lpthread
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 ./h2o_rhf_freq
```


## Reference — H₂O HF/6-31G* harmonic frequencies (analytic CPHF Hessian)

### Method

Analytic RHF nuclear Hessian via coupled-perturbed Hartree-Fock (CPHF)
linear response, HF/6-31G* (`Pople631Gs`, Cartesian d functions — the
Pople convention, PySCF `cart=True`), fed through the existing vib
pipeline (`cpu::vib::MassWeighting` → `cpu::vib::HessianDiagonalizer`) to
harmonic frequencies. Two gates:

1. **First gate (in-house self-consistency):** the analytic frequencies
   against the finite-difference production line — the `cpu::vib::Hessian`
   driver (central differences of the analytic forces, step 10⁻³ Å) with
   the same `cpu::scf::RHF` bound at `vib::Phase::force` — mode-by-mode
   ≤ 1 cm⁻¹. Both producers are in-house; they meet at the same
   `vib::HessianResult` consumer.
2. **External oracle:** the pinned PySCF `hessian.RHF` frequencies below,
   mode-by-mode ≤ 1 cm⁻¹.

### Geometry

The repository's standard water case geometry (identical to
`regressions/scf/rhf`, `h2o_rhf_dipole`, `h2o_charges_pyscf`):
R(O–H) = 0.95 Å, ∠H–O–H = 104.5°; O at the origin, both H symmetric about
+z in the xz-plane (half-angle 52.25°):

| Atom | x [Å] | y [Å] | z [Å] |
|---|---|---|---|
| O | 0.00000000 | 0.0 | 0.00000000 |
| H | +0.75115510 | 0.0 | 0.58160642 |
| H | −0.75115510 | 0.0 | 0.58160642 |

20 Å cubic box (gas phase; the box does not enter the molecular SCF).
Note this is NOT the equilibrium HF/6-31G* geometry, so the frequencies
below are *this geometry's* harmonic frequencies, not literature
equilibrium values — the oracle is the pinned external run at exactly
this geometry.

### Pinned PySCF oracle

PySCF **2.14.0** (`~/work/.x86_64/bin/python`), run 2026-07-21, commands
verbatim:

```python
import numpy as np, math
from pyscf import gto, scf, hessian
from pyscf.hessian import thermo

r_oh = 0.95
half = 0.5 * 104.5 * math.pi / 180.0
hx = r_oh * math.sin(half); hz = r_oh * math.cos(half)
mol = gto.M(atom=f"O 0 0 0; H {hx:.16f} 0 {hz:.16f}; H {-hx:.16f} 0 {hz:.16f}",
            basis="6-31g*", cart=True, unit="Angstrom", verbose=0)
mf = scf.RHF(mol); mf.conv_tol = 1e-12; mf.kernel()
h = hessian.RHF(mf).kernel()
res = thermo.harmonic_analysis(mol, h)
print(mf.e_tot)                  # -76.0107068004 Ha
print(res['freq_wavenumber'])    # [1843.7084 4036.1737 4146.3782] cm^-1
```

Pinned values at this geometry:

| Quantity | Value |
|---|---|
| E_RHF/6-31G* (cart) | −76.0107068004 Ha |
| ν₁ (bend, a₁) | 1843.7084 cm⁻¹ |
| ν₂ (sym stretch, a₁) | 4036.1737 cm⁻¹ |
| ν₃ (asym stretch, b₂) | 4146.3782 cm⁻¹ |

### Tolerance and its rationale

**1 cm⁻¹ per mode, both gates.** The analytic Hessian and PySCF's
`hessian.RHF` evaluate the same closed-form CPHF expressions; residual
differences are SCF/CPHF convergence noise and the harmonic-analysis
projection, well below 1 cm⁻¹. The FD gate carries the additional
O(h²) truncation of the central difference at 10⁻³ Å, also ≪ 1 cm⁻¹ for
water. This is a deliberately tight parity band — a sign/factor error in
any CPHF piece (skeleton derivatives, B^x, the response coupling) moves
frequencies by tens to hundreds of cm⁻¹.

### References

- J. A. Pople, R. Krishnan, H. B. Schlegel, J. S. Binkley,
  *Int. J. Quantum Chem. Symp.* **13**, 225 (1979),
  DOI 10.1002/qua.560160825 — CPHF and analytic HF second derivatives.
- P. Pulay, *Mol. Phys.* **17**, 197 (1969) — forces and derivative
  methods.
- T. Helgaker, P. Jørgensen, J. Olsen, *Molecular Electronic-Structure
  Theory* (Wiley, 2000), response-theory chapter.
- P. C. Hariharan, J. A. Pople, *Theor. Chim. Acta* **28**, 213 (1973) —
  the 6-31G* basis.

### What is checked

`cpu::scf::Hessian<RHF>{rhf}.run(frame)` →
`vib::MassWeighting` + `vib::HessianDiagonalizer` gives 3 real modes
(`n_imaginary == 0` is NOT asserted — this geometry is slightly off the
HF/6-31G* minimum, but all three vibrational modes are real and positive);
each mode within 1 cm⁻¹ of (a) the `cpu::vib::Hessian` FD production line
with the same RHF, and (b) the pinned PySCF values. Failure prints
mode-by-mode got / want / tol and exits non-zero. ≤ 60 s, single node.


## Reference — H₂O RHF/STO-3G dipole-derivative tensor (atomic polar tensor)

Oracle protocol: docs/tutorial/appendix-pyscf-oracle.md (external run, pinned).

| 字段 | 值 |
|---|---|
| 几何 (Å) | O(0, 0, 0.1173); H(0, ±0.7572, −0.4692) |
| 基组 | STO-3G (Cartesian) |
| 收敛 | `conv_tol = 1e-13`, RHF |
| PySCF 版本 | 2.14.0 |
| oracle | **finite difference** of `mf.dip_moment(unit='au')`, central, h = 1e-3 Bohr |
| 对照容差 | 元素级 1e-4 au(受 FD oracle 截断误差限制,非引擎);平移不变性 1e-6 au |

### 为什么 oracle 是 FD,不是解析

PySCF 的解析偶极导数在 `pyscf.prop.infrared` 模块,该 venv **未安装**。因此
参考值用 PySCF SCF 偶极的有限差分(每个核坐标 ±h,中心差分)。FD 截断误差
O(h²)~4e-7 au 就是 1e-4 容差的下限来源——引擎侧(CPHF 密度响应解析 + 偶极积分
块半数值导数,h=1e-4)比这个 FD oracle 更准,实测最大偏差 4.0e-7 au,即完全
落在 oracle 的 FD 噪声内。

### Pinned ∂μ_a/∂R_{A,j} [au] — [atom A][axis j][dipole a]

```
A0(O) j0: [-0.61244432,  0,           0         ]
A0(O) j1: [ 0,          -0.05805634,  0         ]
A0(O) j2: [ 0,           0,           0.03881088]
A1(H) j0: [ 0.30622222,  0,           0         ]
A1(H) j1: [ 0,           0.02902815,  0.15747119]
A1(H) j2: [ 0,           0.21470465, -0.01940554]
A2(H) j0: [ 0.30622222,  0,           0         ]
A2(H) j1: [ 0,           0.02902815, -0.15747119]
A2(H) j2: [ 0,          -0.21470465, -0.01940554]
```

Σ over atoms per (j,a) ≈ 2e-7 au (translational invariance; the FD floor).

### 物理与实现

∂μ_a/∂R_{A,j} = −Tr[∂P/∂R_{A,j}·r_a] − Tr[P·∂r_a/∂R_{A,j}] + Z_A δ_{aj}。
∂P/∂R 是 CPHF 密度响应(`CphfPack::density_response`,已在 test_cphf.cpp 对
FD 验证);∂⟨μ|r_a|ν⟩/∂R 用偶极积分块中心差分(半数值,同 ECP 梯度模式)。
IR 强度 I_k ∝ Σ_a (Σ_x ∂μ_a/∂R_x · L_{x,k})²(投影到简正模 `normal_modes`);
本回归门控 APT 张量本身——IR 强度的载重物理。逐模强度的 km/mol 投影需
`pyscf.prop` oracle 方能验证,留作后续。

文献:Wilson, Decius, Cross, *Molecular Vibrations* (1955)(APT / IR 强度);
Helgaker, Jørgensen, Olsen §10(CPHF / 分子性质导数);PySCF
`pyscf/prop/infrared`(解析实现参考)。


## Reference — harmonic oscillator driver matrix

### Potential

Isotropic classical harmonic oscillator (engineering units: eV, Å, amu, fs):

```text
U(r) = ½ k |r − r₀|²
F(r) = −k (r − r₀)
```

Cartesian Hessian (single free atom): `H = k I_3` [eV/Å²].

Angular frequency from Newton’s law in Atomiverse metal coupling:

```text
a [Å/fs²] = force_to_accel · F/m
ω² = force_to_accel · k / m
T  = 2π / ω  [fs]
```

with `force_to_accel = 1/103.6427` (`core/units.h`, LAMMPS metal).

### Why this case

One user-defined `Energy|Force` evaluator type is registered into four public
presets (`Evaluate`, `MD`, `Minimize`, `Hessian`) without any private header.
A user-defined `Criterion` stops the MD path by a step budget. No library
code knows these types.

### Tolerances

| Check | Tolerance | Justification |
|---|---|---|
| Evaluate U, F | `1e-12` absolute | analytic, double arithmetic |
| Minimize \|r−r₀\| | `1e-4` Å | ForceConverged ftol / k |
| Hessian eigenvalues | `1e-3` relative to k | central FD step vs exact k |
| NVE period / energy | period within 5%; \|ΔE\|/(k A²) ≤ 0.05 | VV O(dt²) at chosen dt |

### Parameters used by `reg_harmonic_driver_matrix`

`k = 1.0` eV/Å², `m = 12.0` amu, `r₀ = (0,0,0)`, initial displacement
`A = 0.1` Å along x, `dt = 0.5` fs.

## Finite differences and projected modes (harmonic bonds)

The deck in `fd_hessian.json` uses Å, amu, eV and zero-based endpoint
indices. OpenMM ReferenceHarmonicBondIxn::calculateBondIxn uses
U = k(r−l)²/2, so the Atomiverse harmonic coefficient is k/2. For
d = r_j−r_i, r = |d|, u = d/r, differentiation of k(r−l)u gives
A = k[(1−l/r)I + (l/r)uuᵀ]. Add A to both diagonal blocks and −A to
both cross blocks. At l = 0 this gives kI exactly. At equilibrium
it gives kuuᵀ. A dimer's mass-weighted stretch has eigenvalue
k(1/m₁ + 1/m₂). For the regular tetrahedron the displacements E r_i
with E symmetric give all six internal directions. Substitution in the
bond blocks yields eigenvalues k/m for traceless diagonal strains,
2k/m for symmetric off-diagonal strains and 4k/m for dilation (2,3,1).

Use h = 0.001 Å. For each contributing edge allow
6|k|l h²/(r−h)³ per entry from central differencing (the third derivative
of d/|d| along the step is bounded by 36/(r−h)³), plus 1e−10 eV/Å²
roundoff per entry. Require exact symmetry. Divide errors by √(m_i m_j)
and use the maximum absolute row sum ε to bound eigenvalue errors.
Map both endpoints through the signed square root in cm⁻¹. For each
cluster compare projectors in spectral norm within 2ε/(gap−ε).
Require orthonormality, rigid orthogonality and projected residuals
within 1e−12 in eV/Å²/amu or dimensionless as appropriate. Compare
OpenMM energy and force samples and FP64 backend results (H,
mass-weighted H, frequencies, energy, forces and applicable virials)
at 1e−9 relative with 1e−12 absolute floor. Backend projector differences
must be ≤1e−9 in spectral norm.

### External records and replay

Run from the repository root with OpenMM 8.6.1.dev-b399af4
(b399af4725573963b46d6c1083fdcf7a37615857) and PySCF 2.15.1.

```sh
V=regressions/response/vibrations
python tools/openmm_oracle/pin_fd_hessian.py --input "$V/fd_hessian.json" \
  --platform Reference --step-angstrom 0.001 > "$V/fd_hessian_openmm.jsonl"
```

The 97 OpenMM records contain equilibrium (coordinate −1) and ±h
energies and forces, with conversions in each record. For example, line 2
is the positive hydrogen x displacement. Line 14 uses PySCF
`pyscf.hessian.thermo.harmonic_analysis` on the supplied H–O curvature
block and explicit masses. It prints 1071.0191705422592 cm⁻¹.
Multiply each atom's `norm_mode` components by √mass for comparison.
The analytic frequency scale in the checker uses CODATA 2014,
√(e × 10²⁰ / amu)/(2πc) with c in cm/s.

Compile `fd_hessian.cpp` as a standalone C++20 executable linked to
`atomiverse` with VIB and POTENTIALS enabled in double precision.
Run `python regressions/response/vibrations/check_fd_hessian.py /path/to/fd_hessian`.
The client binds BondHarmonic and a read-only observer to the public
Hessian force phase. It emits the 6N samples in displacement order,
then the equilibrium sample, the symmetrized Hessian, signed frequencies
and mass-weighted mode columns. The checker also checks the projected
eigen-equation using the analytic internal basis, including the unstable
spring. The isolated atom has no internal directions. For timing use
`atv_perf run --case vibration.hessian.cpu --threads 1 --timing components`
with benchmarks enabled. This uses the same tetrahedron without sample capture.

### Paired replay

Compile the same client a second time as CUDA C++20 with separable
compilation, using the same library build. Pass the two executables in order
to `check_fd_hessian.py fd_cpu fd_gpu`. Each sample includes the six virial
entries after the energy and forces. For these non-wrapping molecules the
virial is the sum of the outer products of displaced positions and the
pinned OpenMM forces, in xx, yy, zz, xy, xz, yz order. The checker compares
each client with the pins and closed forms, then compares the full samples,
Cartesian and mass-weighted curvature, signed frequencies and spectral
projectors between clients. As a negative control, replace k/2 with k/4 in
the CUDA client. The displaced energy and force comparison must fail.

The CUDA driver accepts harmonic bonds with fixed rows. Frame upload
resolves bond endpoints by tag. For n = 3N, column j first holds F(+h)
and is then overwritten with (F(−h) − F(+h))/(2h). The last evaluation
uses the undisplaced coordinates. One thread per triangular entry writes
the symmetric curvature and its mass-weighted counterpart W. Masses and
the rigid basis follow the CPU convention in `hessian_diagonalizer.cpp`,
including the principal axes and the 1e8 and 1e−3 GHz rotor thresholds.

Both backends factor the n × r rigid block with Householder QR for rigid rank r.
If Q = [Qᵣ U], the trailing block of QᵀWQ equals UᵀWU because U spans
the orthogonal complement. Diagonalize that block and lift each eigenvector
v by applying Q to [0; v]. This gives orthonormal mass-weighted modes
without forming a dense projector. The two-sided transform and lift cost
O(r n²), the eigensolve costs O((n−r)³) and storage is O(n²), in addition
to the 2n+1 force calls. The isolated atom needs no eigensolve.

### Exact Cartesian normal modes

Run `python -m tools.openmm_oracle.pin_normal_modes` from the repository
root to reproduce `normal_modes.jsonl` (Python 3.12.16, NumPy 2.5.5).
Each group contains a signed frequency in cm⁻¹ and the mass-weighted
projector QQᵀ from the stretch or strain basis derived above. The atom
has no groups. The analytic OH stretch is 1071.0191711771558 cm⁻¹.

Compile `normal_modes.cpp` as a standalone C++20 client linked to
`atomiverse` with VIB enabled in double precision. Run
`python regressions/response/vibrations/check_normal_modes.py /path/to/normal_modes`.
The client passes the exact spring blocks in eV/Å² to
`Hessian::run_from_cartesian`. The Frame supplies positions in Å and
atomic numbers for the standard masses. No forces are evaluated.
Thermochemistry fields are unused zero placeholders.

Run the same seven cases through Python with
`python -m benchmarks run --method normal-modes --tier acceptance --threads 1 --no-snapshot --out results`.
Each case supplies the exact blocks to `Hessian.run_from_cartesian`. The
molecular row checks frequencies and projector errors. The atom row
requires a (3, 0) mode matrix, no frequencies and no imaginary modes.

Retain the signed intervals, spectral gap bounds and 1e−12 checks above.
Additionally require relative frequency error at most 1e−6 with no
absolute floor and spectral projector error below 1e−7. For Cartesian
columns X = M⁻¹ᐟ²Q check XᵀMX = I within 1e−12. Require unit absolute
overlap with the mass-weighted PySCF OH mode within 1e−12. The replay
accepts column sign changes and rotations inside a degenerate space,
and rejects double mass scaling, a reversed unstable frequency and an
exchange between distinct tetrahedral eigenspaces.

## RRHO corrections on quadratic springs

External reference: PySCF 2.15.1, `pyscf/hessian/thermo.py` functions
`harmonic_analysis` and `thermo`, with both quasi-RRHO options off and
electronic energy zero. Reproduce from the repository root with the
standalone double-precision client described above.

```sh
V=regressions/response/vibrations
python tools/pyscf_oracle/pin_rrho.py --input tools/pyscf_oracle/rrho.json > "$V/rrho_pyscf.jsonl"
python "$V/check_rrho.py" /path/to/fd_hessian
```

Lines 1–5 of `rrho_pyscf.jsonl` give the complete inputs and outputs for
triplet O₂, singlet tetrahedral C₄, doublet OH, one atom and an unstable
OH stretch. For example, line 1 gives 368.7471333455881 cm⁻¹ and
G = −0.022573195658786415 Eh at 350 K and 250000 Pa. The pin checks
isotope-averaged masses, multiplicity and the symmetry number PySCF detects.
The client takes pressure in bar and the symmetry number explicitly.

These fixed-geometry models isolate the spectrum and thermal corrections.
They do not predict equilibrium properties. Each edge has U = k|rᵢ−rⱼ|²/2,
so its two diagonal Cartesian blocks are kI and its cross blocks are −kI.
Each deck entry in `blocks` multiplies the 3×3 identity in eV/Å². The pin
converts these independent blocks by Bohr[Å]² × e/Eh[J] before projection.
For equal masses the complete graph gives k(NI−11ᵀ) ⊗ I₃, hence eigenvalue
Nk/m on the internal subspace. Central differences of linear forces are
exact up to rounding.

The client uses the Hessian force phase with BondHarmonic(k/2, 0).
With `--rrho` it reads T, P, multiplicity and symmetry number after the
edges and prints the mode counts, signed spectrum and ten thermal fields.
For R = kB/Eh and θ = 100hcν̃/kB, only positive ν̃ contribute. Each adds
Rθ/2 to ZPE, Rθ(1/2 + b) to U and H, and R[xb − ln(1−exp(−x))] to S,
where x = θ/T and b = 1/(exp(x)−1). The reduction is linear in mode count.
The checker compares ZPE, U, H, G and G−E₀ (Eh), all four entropies and
their sum (Eh/K), and each signed frequency to PySCF at 1e−9 relative
with exact zeros. It checks H−U = RT and G = H−TS. Doubling pressure,
multiplicity or symmetry number separately changes the respective entropy
by −R ln 2, +R ln 2 or −R ln 2. A second client argument also enables
field-by-field comparison to the first at the same tolerance.

For paired replay, build the two clients as above. With both executables
in the repository root, run the following command from that directory.

```sh
python regressions/response/vibrations/check_rrho.py ./fd_cpu ./fd_gpu
```

After diagonalization each CUDA thread converts one eigenvalue to a
signed wavenumber. Only positive modes contribute to the three sums
(θ, xb, xb − ln(1−exp(−x))). CUB reduces these in FP64 within each
block. Three atomic additions per block combine the partial sums in the
retired mass-weighted matrix. This takes O(m) work for m modes and no
extra global storage. A single thread adds the molecular terms, using
zero sums for an empty spectrum. Nine scalars share the final transfer with
the modes and frequencies. With E₀ = 0, G and G−E₀ use the same value.
