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

The CUDA driver keeps Frame rows fixed. Frame upload resolves bonded
endpoints by tag. For n = 3N, column j first holds F(+h)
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

The Python replay uses the same deck and the public force-driven
`atomiverse.vibration.Hessian.run(frame)`. In an environment with molpy
and a double-precision Atomiverse build, run from the repository root.

```sh
V=regressions/response/vibrations
python "$V/check_rrho.py" --record cpu cpu.jsonl
python "$V/check_rrho.py" --replay cpu.jsonl
python "$V/check_rrho.py" --record cuda cuda.jsonl
python "$V/check_rrho.py" --replay cpu.jsonl cuda.jsonl
```

Recording checks the cached spectrum and thermal values and verifies
that the input columns, cell and units survive the call. Each file has
eight ordered rows. Rows 2–4 double the O₂ pressure, multiplicity and
symmetry number in turn. Replay needs only NumPy. It checks the input
of each row, projected mode counts (1, 6, 1, 0, 1), imaginary counts
(0, 0, 0, 0, 1) and the same bounds as the executable replay. For a
negative control substitute row 4's `s_rot` for row 1's while keeping the
original input. Replay must reject O₂ against the PySCF `S_rot` pin.

For matched timings use the cubic network from
`benchmarks/perf/vibration/rrho.cpp`. The default side of 10 gives
1,000 carbons at 1 Å spacing with 2,700 nearest-neighbour springs
(k = 4 eV/Å²), 2,994 internal modes and proper rotation group order 24.
Use 298.15 K, 1.01325 bar and a singlet. PySCF receives the analytic
blocks above. Atomiverse includes 6N displaced force evaluations.
Both solve the full projected spectrum directly, with no iterative
convergence threshold. The timed calls include thermal analysis and
exclude imports, input generation and serialization.

```sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
PYTHONPATH=".:$PYTHONPATH" python "$V/time_rrho.py" cpu pyscf > host.jsonl
python "$V/time_rrho.py" cuda cpu > device.jsonl
python "$V/time_rrho.py" --check host.jsonl device.jsonl
```

Install PySCF 2.15.1 in the host environment. Omit the device file for a
host-only check. Trial zero warms each solver. The checker compares every
trial against PySCF and device results against CPU at the same bounds,
then reports the best wall time in seconds from five measured trials.
Keep the two CPU times separate. To compare across hosts, multiply the
CUDA time by the host CPU time divided by the CPU time on the GPU machine.

After diagonalization each CUDA thread converts one eigenvalue to a
signed wavenumber. Only positive modes contribute to the three sums
(θ, xb, xb − ln(1−exp(−x))). CUB reduces these in FP64 within each
block. Three atomic additions per block combine the partial sums in the
retired mass-weighted matrix. This takes O(m) work for m modes and no
extra global storage. A single thread adds the molecular terms, using
zero sums for an empty spectrum. Nine scalars share the final transfer with
the modes and frequencies. With E₀ = 0, G and G−E₀ use the same value.

## General forces and projected molecular modes

Use the same h, FP64 sample and backend tolerances, residual and projector
checks as for bonds. Independent OpenMM force differences D(s) at h, h/2,
h/4 give Richardson estimates R(s) = (4D(s/2) − D(s))/3. Reject refinement
if |R(h) − R(h/2)| exceeds 1e−8 eV/Å². Allow per entry
4|D(h) − D(h/2)|/3 + 2|R(h) − R(h/2)| + 1e−9 eV/Å² (1e−12 force
roundoff divided by h). Symmetrize the bounds and apply the weighted
row sum and signed square-root test above. Group adjacent eigenvalues
within 4ε before comparing subspaces. For periodic virials use centered
negative energy derivatives at strains 0.001, 0.0005 and 0.00025.
Require successive Richardson values to agree within 1e−8 eV and compare
to the finer value within 1e−8 eV (energy roundoff amplified by strain
division and cancellation between axes). Backend virial parity still
uses 1e−9 relative and 1e−12 absolute.

### Deck and replay

Use OpenMM 8.6.1.dev-b399af4 (b399af4725573963b46d6c1083fdcf7a37615857)
and PySCF 2.15.1. Build the standalone C++ client as above with NEIGHBOR,
EVALUATE and KSPACE also enabled. The checker runs the original bonds first, then
the general deck in both input orders. Pass both clients for backend parity.

For each general case the client also runs `Evaluate` in metal units on
independent copies of the reference Frame at ±0.0005 and ±0.00025 Å.
It prints one line per step size, with energy and Cartesian forces for
each coordinate, positive displacement first. The checker restores the
original row order and compares each sample with OpenMM. Paired replay
requires energy agreement to 1e−9 relative at all three step sizes.
For every force and virial component, an exact CPU zero requires an exact
CUDA zero. Otherwise, differences up to 1e−12 eV/Å for forces or 1e−12 eV
for virials pass to account for force quantization and cancellation.
Larger differences must satisfy 1e−9 relative to the CPU value. These
limits apply to the difference, regardless of the component magnitude.
The production Hessian and strain checks use 0.001 Å.

```sh
V=regressions/response/vibrations
python tools/openmm_oracle/pin_fd_hessian.py \
  --input tools/openmm_oracle/inputs/fd_hessian_general.json \
  --platform Reference --step-angstrom 0.001 > "$V/fd_hessian_general_openmm.jsonl"
python - "$V" <<'PYTHON'
import json, pathlib, sys
base = pathlib.Path(sys.argv[1]) / "fd_hessian_general_openmm.jsonl"
lines = base.read_text().splitlines(keepends=True)
for suffix, steps in [("_half", [0.0005]), ("_quarter", [0.00025]), ("", [0, 0.001])]:
    path = base.with_stem(base.stem + suffix)
    path.write_text("".join(line for line in lines
                            if abs(json.loads(line)["delta_angstrom"]) in steps))
PYTHON
python "$V/check_fd_hessian.py" /path/to/fd_cpu /path/to/fd_gpu
```

The 894 JSON lines contain 888 sample records and six PySCF mode records
(lines 20, 40, 60, 74, 286 and 306 of the main file). The half- and
quarter-step files each contain 294 force samples. The last main-file line gives
−77.31285789538171, −56.70521254801958 and 72.18500739505427 cm⁻¹
for the neutral cell. This is the molecular projection at fixed cell,
not a phonon calculation. Masses follow Z, with a deliberately different
Frame mass column. Tags stay with atoms when input rows reverse. Map both
coordinate indices and the displacement sequence back to deck order.
CPU disables requested row sorting. The two passes use skins of 0.5 and
0.0005 Å. The latter is shorter than the displacement and exercises neighbor rebuilds.
ZeroStress precedes the force sources. The observer reads each force
column once per pass. Reconstruct the centered stencil from the observed
samples and require agreement with the returned symmetric matrix within
1e−12 absolute and relative.

OpenMM's `Context::getState` calls `calcForcesAndEnergy`. The Reference
kernels in `platforms/reference/src/ReferenceKernels.cpp` dispatch
`ReferenceHarmonicBondIxn` and `ReferenceAngleBondIxn` (both
`calculateBondIxn`), voxel-hash neighbor search and
`ReferenceLJCoulombIxn::calculatePairIxn`. Both harmonic coefficients
are k/2 in Atomiverse. The mixed case excludes exactly the directly
bonded pairs from LJ, leaving the 1–3 interaction. Use unshifted
CutoffPeriodic LJ with zero charges, no switching or dispersion tail.
No active LJ pair wraps in these fixtures, so the isolated virial
formula above applies. The 35-atom deck includes inactive pairs.

For unit separation vector u, differentiation of U′u gives the radial
block (U′/r)I + (U″ − U′/r)uuᵀ with the bond block signs above. For
x = (σ/r)⁶, LJ gives U′/r = 24εx(1−2x)/r² and U″ = 24εx(26x−7)/r².
The equilibrium dimer stretch eigenvalue is U″(1/m₁+1/m₂). For the
equilibrium angle the term proportional to θ−θ₀ vanishes, leaving kggᵀ.
Differentiating arccos(c), c = u·v for unit arms of lengths a,b, gives
endpoint gradients (cu−v)/(a sin θ) and (cv−u)/(b sin θ), and their
negative sum at the center. The only nonzero weighted eigenvalue of
this term is k Σᵢ |gᵢ|²/mᵢ. Check the refined curvature against these
closed forms within 1e−8 eV/Å² before checking the product. PySCF
`hessian/thermo.py::harmonic_analysis` takes the finer symmetric
Richardson matrix in Hartree/Bohr² with explicit masses. Multiply
`norm_mode` by √mass and transpose. Compare unresolved modes as one
projector, including the two zero modes of the angle-only case.
A single cluster spanning the internal space must match within 1e−12.

### Electrostatics and cell derivatives

OpenMM `NonbondedForceImpl::calcEwaldParameters` uses
α = √(−ln(2 tol))/cutoff with tol = 1e−13. Use the same α and a
reciprocal accuracy of 1e−16 in KSpaceEwald. Set LJ ε to zero. Multiply
OpenMM charges by √(14.39964547848788/14.399645478425672) to match
the metal Coulomb constant in eV Å/e². The constants follow
`core/unit_constants.h` and OpenMM's `SimTKOpenMMRealType.h`.

`ReferenceLJCoulombIxn::calculateEwaldIxn` uses diagonal box lengths for
the reciprocal phases. To measure shear with this orthorhombic solver,
rotate a cubic cell into axes (eᵢ+eⱼ)/√2, (eⱼ−eᵢ)/√2 and the remaining
axis. Double the volume by scaling the first two corresponding lengths
by √2 and adding one copy translated by L eᵢ before rotation.
An axial strain along the bisector measures twice the single-cell
directional virial, Wᵢᵢ + Wⱼⱼ + 2Wᵢⱼ. Subtract both normal components
and halve. Each strain scales positions and cell together. The
`strain_ev` field stores total energies axis-first (x, y, z, xy, xz, yz),
then in deck strain order, positive before negative. These independent
derivatives include reciprocal and real space at every ±h sample and R₀.

Negative controls independently halve the angle coefficient, place
the sample observer before the reciprocal contribution, or exchange
the first two sampled x forces. Each must fail the sample comparison.
For timing use `atv_perf run --case vibration.hessian-lj.cpu --threads 1`
or the matching `--case vibration.hessian-lj.cuda`
with `--variant dense` for the full 216-atom displacement and eigensolve,
or `--variant bulk-force` for one displaced 50,653-atom Evaluate call.
Both use reduced density 0.8, cutoff 2.5σ and skin 0.3σ. The bulk case
measures one evaluation including setup, without a dense matrix.

### Row order and soft modes

The CUDA neighbor list prepares its conditional rebuild graph on the
reference geometry. At each displacement its device skin test chooses
whether to rebuild the cluster list. Hilbert sorting permutes tile slots
only. The kernels accumulate forces in Frame rows, so the difference
kernel uses the original Cartesian indices even when the tile order
changes. Direct Ewald uses the same fixed cell and reciprocal vectors at
every displacement, including the final undisplaced evaluation.

The angle-only case has two soft modes. Projection and diagonalization
can perturb a small eigenvalue by order n ε times the spectral radius,
where n = 3N and ε is FP64 machine epsilon. When |λ| is below
n √ε max|λ|, each backend re-evaluates the lifted mode q with the Cartesian
Rayleigh quotient (M⁻¹ᐟ²q)ᵀ H (M⁻¹ᐟ²q) / (qᵀq) in extended precision
before converting units. This costs O(n²) per soft mode. The quotient
equals the projected eigenvalue because q is in the internal subspace.
After lifting the QR eigenvectors, CUDA splits the Cartesian products
across row tiles and warps. Fused multiply-add recovers product errors
and TwoSum retains addition errors in both CUB reductions. The partial
quotients reuse the projection buffer. RRHO consumes the refined
frequencies, and retrieval sorts each frequency with its mode. Both input
orders retain the original frequency and subspace tolerances.

### Independent truncation bounds

For non-Ewald decks also require the analytic remainder plus 1e−9
roundoff, taking the tighter entrywise bound. Use the bond estimate
above. For each inverse power (σ/r)ᵖ, four differentiations give one
four-coordinate product, six terms with one Kronecker delta and three
with two deltas. Bounding each coordinate by r bounds the fourth
derivative by p(p+2)[(p+4)(p+6)+6(p+4)+3](σ/r)ᵖ/r⁴. Sum p = 6,12
at the minimum radius r−h and multiply by 4εh²/6.

For the angle, extend one coordinate into a complex disk of radius 0.2 Å
about any real point on the stencil. The real arms have lengths ≥1.999
and |c| ≤0.482 since |dc/dx| ≤2/1.999. Relative changes in each squared
length and the change in the dot product divided by the original length
product are ≤0.211. Thus the complex cosine changes by at most
0.211(1+0.482)/(1−0.211) < 0.397 (expand each inverse square root
in its convergent binomial series). Its modulus stays below 0.88.
Hence |sin θ| ≥ √(1−0.88²), |θ−θ₀| < 0.85 and each unit-arm component
has modulus ≤1.101/√0.789. The endpoint gradient formula bounds the
center gradient component by twice the endpoint bound, less than 5.6.
Consequently |Fᵢ| ≤5k on the disk. Cauchy's estimate bounds the third
force derivative by 3!·5k/0.2³, giving the implemented remainder.

### Supplied Cartesian matrices on both devices

From the repository root with a CUDA-enabled Python extension, capture the
public results and compare them offline. Each record contains the supplied
matrix as returned, the spectrum, modes, counts and thermal fields.

```sh
V=regressions/response/vibrations
python "$V/check_cartesian.py" cpu > cpu.jsonl
python "$V/check_cartesian.py" cuda > cuda.jsonl
python "$V/check_cartesian.py" cpu.jsonl cuda.jsonl
```

The inputs and pins are the exact Cartesian and general FD decks above.
OpenMM Reference 8.6.1.dev-b399af4 prints forces for each signed step.
For the general deck, form columns D(s) = [F(−s) − F(s)]/(2s). Symmetrize
[4D(h/4) − D(h/2)]/3 at h = 0.001 Å. This is the actual input to PySCF
2.15.1 `pyscf.hessian.thermo.harmonic_analysis` in
`tools/openmm_oracle/pin_fd_hessian.py`. Keep the independent analytic
curvature check separate. For OH use the printed block in `fd_hessian.json`.
PySCF gives 1071.0191705422592 cm⁻¹ and the CODATA 2014 spring formula
gives 1071.0191711771558 cm⁻¹. The constants differ.

With Q = [rigid, U], the trailing block of Qᵀ M⁻¹ᐟ² H M⁻¹ᐟ² Q is the
projected problem in the internal basis U. Apply QR reflectors to both
sides and then to the zero-padded eigenvectors to recover UV. This costs
O(N²) outside the O(N³) dense eigensolve and uses O(N²) storage. It avoids
diagonalizing a separate projector. For soft modes as defined above, one
Jacobi sweep also resolves mixing between mutual nearest neighbours in
the ordered spectrum (ties go left). Evaluate the two diagonal and one
cross curvature in the lifted basis with compensated products and sums,
then rotate the two columns by the same orthogonal transformation that
diagonalizes this 2 by 2 block. This adds O(N²) work per pair. For the
angle-only pin, two modes lie within roundoff of zero, so the external
comparison uses their joint projector and the archived signed intervals.

Check both atom orders after undoing the permutation. Apply the preceding
spring and general bounds, including the mass Gram and projected residual
checks. Require exact input recovery, counts, flags and zero thermal fields.
For FP64 CUDA against CPU require 1e−9 relative agreement with no absolute
floor for each signed frequency and spectral norm below 1e−9 for each
projector difference. Column signs and rotations within a degenerate
subspace carry no physical information.
