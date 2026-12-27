# scf/properties

One case; every section below is run by `atv_regressions --case scf/properties` and keeps its own oracle record.


## Reference — H2O RHF/6-31G* dipole moment

Oracle protocol: docs/tutorial/appendix-pyscf-oracle.md (external run, pinned).

| 字段 | 值 |
|---|---|
| 几何 (Å) | O(0, 0, 0.1173); H(0, ±0.7572, −0.4692) |
| 基组 | 6-31G* (cartesian-6d, the set's defining convention) |
| 收敛 | `conv_tol = 1e-12`, RHF; E = −76.01050498825705 Ha |
| PySCF 版本 | 2.14.0 |
| 命令 | `mf = scf.RHF(mol); mf.kernel(); mf.dip_moment(unit='AU')` |
| **μ (a.u.)** | **(0, 0, −0.8757858707840785)** |
| μ (Debye) | (0, 0, −2.2260255980254606) |
| 对照容差 | 1e-6 a.u. 逐分量 |

物理背景:HF 系统性高估水的偶极(≈2.23 D vs 实验 1.85 D,Szabo & Ostlund
properties 一节)— 本回归是同理论级 engine-vs-engine 对照,不是对实验。
积分内核:移位中心闭式(Obara & Saika, *J. Chem. Phys.* **84**, 3963 (1986),
DOI 10.1063/1.450106);原点约定 = 核电荷中心,随数值一并报告。


## Reference — H2O RHF/6-31G* Löwdin + MK/CHELPG ESP 电荷

Oracle protocol: docs/tutorial/appendix-pyscf-oracle.md(外部运行、钉定);
本用例的钉定脚本:`tools/pin_charges_oracle.py`(只在外部 venv 里跑,
绝不进 CMake/ctest)。

| 字段 | 值 |
|---|---|
| 几何 (Å) | O(0, 0, 0.1173); H(0, ±0.7572, −0.4692) |
| 基组 | 6-31G* (cartesian-6d) |
| 收敛 | `conv_tol = 1e-12`, RHF; E = −76.010504988257 Ha |
| PySCF 版本 | 2.14.0 |
| Löwdin 命令 | `S=mf.get_ovlp(); P=mf.make_rdm1();` 先单位归一化 AO(S̄=DSD, P̄=D⁻¹PD⁻¹, D=diag(1/√S_ii)),再 `S12=U√s Uᵀ; q=Z−diag(S12·P̄·S12)` 按原子聚合 |
| **Löwdin q (e)** | **O −0.7284015337; H +0.3642007669; H +0.3642007669** |
| ESP 神谕 | PySCF `mol.intor('int1e_grids')` 密度 ESP,拟合在 Atomiverse 文档化格点上(见下)|
| **MK q (e)** | **O −0.8070921421; H₁ +0.4040081384; H₂ +0.4030840037**(364 点)|
| **CHELPG q (e)** | **O −0.8050061239; H₁ +0.4020088594; H₂ +0.4029972644**(8485 点)|
| 对照容差 | Löwdin ≤1e-6 e;MK/CHELPG ≤1e-3 e;Σq ≤1e-10;两 H 差 ≤2e-3 e |

### 格点约定(两侧逐字相同;esp_charges.h 里的正式定义)

- **MK**:每原子、每壳层因子 s ∈ {1.4, 1.6, 1.8, 2.0},半径 r = s·r_Bondi,
  黄金角 Fibonacci 球面 N = ceil(1.0·4πr²) 点;点落入任一其它原子的同因子
  壳层内(|p−R_B| < s·r_Bondi(B))则弃。
- **CHELPG**:0.3 Å 立方格点,包围盒每轴外扩 2.8 Å;保留"处处在 vdW 面外
  且距至少一个原子 vdW 面 ≤2.8 Å"的点。
- Bondi 半径 (1964):H 1.20、C 1.70、N 1.55、O 1.52、F 1.47 等(静态表,
  不支持元素抛异常)。
- 格点两侧都以 Å 定义(单位漂移为零);ESP 与拟合在原子单位进行。

### Löwdin 的 AO 归一化约定

Löwdin 布居对逐 AO 缩放**不**不变(Mulliken/ESP 则不变),而笛卡尔 d 函数
的工程归一化各码不同:PySCF cart 的裸 libcint d AO 自重叠为 2.513/0.838,
Atomiverse 引擎为 3/1。两侧都先把每个 AO 单位归一(S_ii = 1)再做对称正交
化,数值即与工程约定无关 —— 上表钉的就是这个约定下的值(两侧同一步骤,
lowdin.cpp 与 pin 脚本中都有文档)。

### 已知偏差(有意为之,已文档化)

确定性格点不精确镜像对称(Fibonacci 螺旋相位、格点原点相对分子对称面偏
移),故对称 H 的拟合电荷只在格点离散化水平(~1e-3 e)相等 —— PySCF 神谕
在同一格点上给出同样的不对称,两侧逐点对照仍到 ≤1e-3 e。

PySCF 无内置 MK/CHELPG:神谕 = PySCF 密度 ESP + 本仓库文档化格点与约束
LSQ 的 numpy 复刻(命令与算法见 tools/pin_charges_oracle.py)。

物理背景:HF/6-31G* 类的 CHELPG 水氧电荷 ≈ −0.74…−0.8 e(Breneman &
Wiberg 1990 表 III 一带);MK 类似(Besler, Merz, Kollman 1990)。Löwdin
比 Mulliken 对基组更稳,但两者都是"轨道空间划分",与 ESP 拟合电荷
(再现分子外静电势的有效点电荷)是不同的可观测目标。

引文:
- Löwdin, *J. Chem. Phys.* **18**, 365 (1950), DOI 10.1063/1.1747632。
- Besler, Merz, Kollman, *J. Comput. Chem.* **11**, 431 (1990),
  DOI 10.1002/jcc.540110404(MK 嵌套 vdW 壳层)。
- Breneman, Wiberg, *J. Comput. Chem.* **11**, 361 (1990),
  DOI 10.1002/jcc.540110311(CHELPG 立方格点)。
- Bondi, *J. Phys. Chem.* **68**, 441 (1964)(vdW 半径表)。


## Reference: `wannier-centers`

### Method

Foster–Boys localization (Foster & Boys, *Rev. Mod. Phys.* **32**, 300
(1960)) of occupied closed-shell RHF/STO-3G MOs via Jacobi pair rotations.
Public API: `cpu::scf::WannierCenters::compute(MeanFieldOutputs, Frame)`.

### Pins (no CP2K binary)

| System | Check | Source |
| ------ | ----- | ------ |
| H₂ (0.74 Å) | 1 center at bond midpoint \(z=0.37\) Å (±1e-4) | unit algebra / symmetry of \(\langle z\rangle\) for \(\sigma_g\) |
| H₂O | 5 centers; \(\Omega_\mathrm{tot}\) decreases vs canonical | Boys functional definition |
| H₂O | classic Boys geometry: O-core, 2 OH-bond, 2 rabbit-ear LP | textbook MLWF of water (e.g. Marzari et al. reviews; PySCF/CP2K qualitative) |
| H₂O | \(\sum_i x_i=\sum_i y_i=0\) (C₂ᵥ) | symmetry |

CP2K `LOCALIZE` numerical centers may be collected offline when a binary is
available; this regression is **`perf_exempt`** and does not require it.

### Geometry

H₂O same as `h2o_rhf_dipole` (Å):

```
O  0.0000   0.0000   0.1173
H  0.0000   0.7572  -0.4692
H  0.0000  -0.7572  -0.4692
```


## Reference — H₂O RHF/STO-3G static polarizability (CPHF)

Oracle protocol: docs/tutorial/appendix-pyscf-oracle.md (external run, pinned).
No live PySCF at ctest time.

| Field | Value |
|---|---|
| Geometry (Å) | O(0, 0, 0.1173); H(0, ±0.7572, −0.4692) |
| Basis | STO-3G (Cartesian; pure s/p — identical to spherical for this set) |
| Method | RHF, `conv_tol = 1e-14` |
| E₀ | −74.96302313846286 Ha |
| PySCF version | 2.14.0 |
| Observable | Static dipole polarizability α_ab = ∂μ_a/∂F_b [a.u.] |
| Origin | Center of nuclear charge (origin = 0 for this geometry) |
| Oracle path | Analytic CPHF on PySCF MOs/ERIs: ¹(A+B)·U^{F_b} = −r_b^{vo}, α_ab = −4 Σ_ai U^b_ai ⟨a\|r_a\|i⟩; cross-checked by finite-field dμ/dF and −∂²E/∂F² (h = 2×10⁻⁴ a.u., h1 = F·⟨r⟩ matching Atomiverse `ExternalField`) |
| **α_xx** | **0.04190863** a.u. |
| **α_yy** | **5.20973255** a.u. |
| **α_zz** | **2.12715820** a.u. |
| Off-diagonal | ~0 (C₂v molecular plane yz) |
| Gate | 1×10⁻⁵ a.u. per diagonal component |

### Pin commands (offline; never in ctest)

```bash
bash tools/setup_pyscf_env.sh
## Analytic CPHF (PySCF MOs + ao2mo ERI) and finite-field dμ/dF with the
## repository water geometry; see agent pin log 2026-07-23.
```

### Theory notes

- Closed-shell CPHF electric-field response: S^{(F)} = 0; skeleton Fock
  derivative is the length-gauge dipole matrix (electron charge −1 a.u.
  ⇒ h += F·r). Helgaker, Jørgensen, Olsen, *Molecular Electronic-Structure
  Theory*, response chapter; Pople et al. for the nuclear CPHF twin used
  by `Hessian<RHF>`.
- STO-3G lacks diffuse / polarization functions — α_xx (out of plane) is
  unphysically small (~0.04 a.u.). The regression is engine-vs-engine at
  identical theory level, not a comparison to experiment (~9–10 a.u.
  isotropic for water).

## Static RHF response from independent fields (PySCF 2.15.1)

The earlier 2.14.0 water pin remains a separate diagonal check. Reproduce the
additional dipoles from the repository root with

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python tools/pyscf_oracle/pin_rhf_polarizability.py \
  --input tools/pyscf_oracle/inputs/rhf-polarizability.json \
  --output regressions/scf/properties/rhf-polarizability-pyscf.json
```

Each case records neutral singlet atoms in Å, basis, Cartesian flag, AO count
and highest angular momentum. The Gaussian tables in
`include/atomiverse/cpu/scf/basis_data/` use PySCF contractions.
Each `records` entry gives the version, applied field, RHF energy (Ha,
without nuclear field coupling), convergence and dipole (a.u.). PySCF
`scf/hf.py` functions `kernel` and `dip_moment` use the original core plus
$F\cdot r$ with `int1e_r` about the center of nuclear charge. Each archived
solve uses energy tolerance $10^{-14}$ Ha, gradient tolerance $10^{-10}$
and 200 cycles. Nuclei stay fixed.

For each normalized direction $d$ in deck order, the four records are
$+h,-h,+h/2,-h/2$ with $h=0.0002$ a.u. Set
$D(h)=[\mu(hd)-\mu(-hd)]/(2h)$. Compare every component of
$\alpha d$ with $[4D(h/2)-D(h)]/3$ at absolute tolerance $10^{-5}$ a.u.
The first three directions test all nine tensor entries. The two oblique
directions use their own fields. The maximum change between step sizes
over all cases was $7.91\times10^{-7}$ a.u. or less.

| Case | Basis and AO count | Richardson diagonal (a.u.) |
|---|---|---|
| water | Cartesian STO-3G, 7 | 0.04190869, 5.20973255, 2.12715818 |
| rotated asymmetric water | Cartesian STO-3G, 7 | 4.10134691, 1.58166048, 1.55538496 |
| axial H₂ | Cartesian STO-3G, 2 | 0, 0, 3.06629533 |
| cart_d | Cartesian 6-31G*, 19 | 5.90343985, 4.42058803, 3.94896703 |
| pure_d | spherical def2-SVP, 24 | 5.90655899, 4.47624279, 4.06418728 |
| pure_f (Ar) | spherical def2-TZVP, 37 | 6.34712324, 6.34712319, 6.34712335 |

The standalone `static-polariz-h2o.cpp` checks both water pins. The public
Python call `RHF(...).polarizability(frame)` and the live benchmark in
`benchmarks/scf/bench_polarizability.py` use one zero-field RHF reference.
The standalone client uses $10^{-12}$ Ha and the default
$\sqrt{\mathrm{tol}}$ DIIS threshold. The benchmark row sets $10^{-14}$ Ha,
a $10^{-11}$ orbital gradient threshold and 200 cycles for CPU and PySCF,
including each independent finite-field calculation. CUDA uses the row's
energy threshold and cycle limit with its fixed $10^{-11}$ orbital threshold.
The CPU–CUDA parity replay uses $10^{-13}$ Ha and a $10^{-11}$ CPU orbital
threshold, checking every
tensor entry at relative tolerance $10^{-9}$ with a $10^{-12}$ a.u.
absolute floor for zeros. The dense equivalent of PySCF
`scf/cphf.py:solve_nos1` uses $B_b=C_v^T r_b C_o$, the singlet orbital
Hessian $H$, and one factorization for $HU=-B$ with three columns.
This costs $O((n_o n_v)^3)$ for the solve and $O((n_o n_v)^2)$ Hessian
storage. The closed-shell density derivative gives $\alpha=-4B^T U$.
Require finite matrices, $\|HU+B\|_\infty\le10^{-11}
(\|H\|_\infty\|U\|_\infty+\|B\|_\infty)$ (exact zero at zero scale)
and maximum raw $|\alpha_{ab}-\alpha_{ba}|\le10^{-10}$ a.u. before averaging.

For the long-chain parity check, repeat the first water from
`benchmarks/systems/hf.json` (`water_chain16`) 22 times at 4 Å intervals
along x with STO-3G and a 200-cycle budget. Check both energy thresholds
above with the same orbital threshold. Reflection through the chain
midpoint reverses x and preserves z, so $\alpha_{xz}=\alpha_{zx}=0$.
Compare the computed entries directly, including these zeros.

CUDA centers the nuclei at the center of nuclear charge before evaluating
integrals. This evaluates $r_d-R_d$ directly and avoids subtracting
$R_d S$ from large first moments. For all response bases, compensated
Fock formation and orthonormal CDIIS preserve the physical Fock matrix
for the energy trace at the input density. A Newton polar step corrects
orbital orthogonality before rebuilding the density. When the previous
orthonormal commutator norm falls below $10^{-12}$, the response cycle
uses $P_{k+1}=P_k+(2C_o C_o^T-P_k)/16$ for the next Fock build.
This $O(n^2)$ update damps numerical noise from rotations within nearly
degenerate occupied spaces and preserves the fixed point. Energy and density
changes are checked on successive physical iterates. The commutator and
response use the undamped orbitals, including the final canonical check.

The CUDA calculation contracts Cartesian first moments by raising one
Gaussian exponent in the overlap recurrence, retaining its original
normalization. For spherical bases two strided batches form Tᵀ R_d T
for all three axes using the normalized RHF transform T.
Each panel contains up to eight occupied orbitals. One matrix product
contracts the first AO index for the panel. A second product and two
strided batches transform the remaining indices. For each occupied i they form
(i p | a q) for all orbitals p,q and virtual a. This tile contains both
(ia|jb) and (ij|ab) and their exchange permutations, so it supplies the
same singlet Hessian as CPU with O(n³) temporary storage and O(n⁵) total
transform work. With m occupied-virtual pairs, pivoted LU solves all three
columns of H U = −B in O(m³) work and O(m²) storage. The reported tensor
is −4 BᵀU, subject to the CPU residual and reciprocity checks.
Each panel writes columns of the symmetric Hessian with contiguous row
indices. Each of the nine tensor entries uses block reductions over the
occupied–virtual pairs and an atomic sum of the partials.
Threads accumulate absolute Hessian row sums across 16-column tiles.
A parallel maximum gives the infinity norm for the residual bound.

Run `python -m pytest python/tests/test_rhf_polarizability.py` with the
HF extension. To run all six independent comparisons with PySCF 2.15.1,
run this command from the repository root:

```sh
python -m benchmarks.scf.bench_polarizability --tier acceptance --out polar-results --no-snapshot
```

`--out` names the directory for local results, including `matrix.html`.
The default smoke tier runs only water.

## Water ESP replay with PySCF 2.15.1

Run `python tools/pin_charges_oracle.py --esp-dir <scratch-directory>`
with PySCF 2.15.1. The water input in `main` uses O, H, H in the order above,
neutral singlet, Cartesian 6-31G*, RHF tolerance 1e-12 and at most 200 cycles.
The two files `h2o_mk_pyscf_2.15.1.dat` and `h2o_chelpg_pyscf_2.15.1.dat`
record ordered x, y, z in Å and the potential in Hartree/e before fitting.
The original 2.14.0 record above remains separate.

```text
PySCF 2.15.1 H2O RHF converged E_Ha -76.01050498825704
PySCF 2.15.1 MK: n_pts = 364
PySCF 2.15.1 MK q [e]: -0.8070921420826791 0.40400813835520338 0.40308400372747571 | sum = 0.00e+00
PySCF 2.15.1 CHELPG: n_pts = 8485
PySCF 2.15.1 CHELPG q [e]: -0.80500612385678549 0.40200885942968734 0.40299726442709821 | sum = 5.55e-17
```

PySCF's `scf/hf.py` RHF kernel and `make_rdm1` supply the spin-summed
density P. `gto/mole.py::Mole.intor("int1e_grids")` supplies the positive
Coulomb matrices I. For distances in Bohr and D[k,A] = 1/r[k,A], the
external potential is V[k] = (DZ)[k] − tr(P I[k]). The native
`nuclear_block` already includes the minus sign for a unit probe.
The printed charges are a derived comparison using the pin script's
constrained fit. Stationarity of ‖Dq − V‖² with sum(q) = Q gives
(DᵀD)q + λ1 = DᵀV. Here Q = 0. The independent analytic unit cases use
V = Dq*, so a feasible q* attains zero residual and is unique for full
column rank. Identical columns leave only the sum determined. Minimizing
q₁² + q₂² at sum 0.6 e gives 0.3 e each.

Each `.residual` file gives q in its header and Dq − V in probe order.
For the original pins, call `fit_esp(data[:, :3].copy(), data[:, 3].copy(),
coords, 0.0)` on the archived `np.loadtxt` data. Recomputing RHF can
change the final digits. The separately named `_tight` files use the same
input with PySCF `conv_tol_grad=1e-11` instead of the default 1e-6.

```text
PySCF 2.15.1 H2O tight RHF converged E_Ha -76.010504988257082
PySCF 2.15.1 MK_tight: n_pts = 364
PySCF 2.15.1 MK_tight q [e]: -0.80709214131674056 0.40400813794999341 0.40308400336674716 | sum = 0
PySCF 2.15.1 MK_tight residual [Hartree/e] RMS 0.0021812508316580298 max 0.0068395673937689545
PySCF 2.15.1 CHELPG_tight: n_pts = 8485
PySCF 2.15.1 CHELPG_tight q [e]: -0.80500612300232122 0.4020088590144496 0.40299726398787167 | sum = 5.5511151231257827e-17
PySCF 2.15.1 CHELPG_tight residual [Hartree/e] RMS 0.0023124636681799908 max 0.021642166529783104
```

Link `h2o_esp.cpp` as a standalone C++20 client against the HF-enabled
`atomiverse` target and run it from this directory. It checks exact counts
and coordinate order to 1e-12 Å, then compares both `fit_potential` (explicit
Hartree/e and Å) and `fit` (RHF result handle) to the printed vectors.
Each charge must be finite and within 1e-3 e, the absolute total within
1e-10 e and the hydrogen difference at most 2e-3 e.

### CPU molecular potential

For a spherical basis the CPU transforms the density once as Pcart = C P Cᵀ.
For each primitive pair with exponents α, β, let γ = α + β and
U = (αA + βB)/γ. The CPU contracts the same Hermite coefficients as
`nuclear_block` before visiting probes. For normalized contraction
coefficients cα and cβ the stored weights are

    w = −2π cα cβ exp(−αβ |A−B|² / γ) / γ
    H[t,u,v] = w Σ(i≥j) P̃[i,j] Ex[i,j,t] Ey[i,j,u] Ez[i,j,v]

Here P̃ is Pcart on the diagonal and Pcart[i,j] + Pcart[j,i] elsewhere.
At each probe r the electronic term is the sum of H[t,u,v] R⁰[t,u,v]
over all pairs and indices. The recurrence starts at
Rᵐ[0,0,0] = (−2γ)ᵐ Fm(γ |U−r|²). Interchanging these finite sums preserves
the unit-probe attraction and needs only t+u+v ≤ lA+lB. The CPU evaluates
independent probe tiles with SIMD lanes across probes. For bounded shells
and contraction lengths, setup and stored weights cost O(N²) for N Cartesian
AOs. Evaluating G probes costs O(G N²) with O(G) output and fixed scratch
per worker. The spherical transform adds O(N³) work.

The constrained fit stores each design column contiguously. Workers own
distinct rows of the lower triangle of DᵀD and the corresponding entries
of DᵀV. Two adjacent dot products share a column read. Each product still
accumulates in probe order in extended precision before conversion to
double. For G probes and M sites the products cost O(G M²) time and
the design occupies O(G M) space. The SVD cutoff and minimum-norm solve
also apply to coincident sites.

For uniform s/p contractions the CUDA RHF integral build shares Gaussian
products across a tile of 128 bra pairs and two ket pairs. A product stores γ,
1/(2γ), U, U−A, U−B and exp(−αβ |A−B|² / γ). Each row supplies one
bra primitive product per column in each pass. The two rows read both
products before the block advances. Each ket caches up to 16 products,
broadcast across its row, and evaluates further products directly.
Inactive lanes still participate in loading and both barriers. Each product also
stores the nonnegative decay exponent αβ |A−B|² / γ. The [MP2 screening
bound](../mp2/REFERENCE.md) applies to the sum of the two exponents.
When the bra exponent alone exceeds the cutoff, the lane skips the entire
ket loop. Otherwise it checks each sum before the Boys recurrence.
The surviving terms retain their order and all eight ERI symmetries.
For each Cartesian axis an s/p pair starts with (1, 0) or (U−A, h),
where h = 1/(2γ). A p on B maps (a, b) to ((U−B)a+b, ha+(U−B)b, hb).
This evaluates the same Hermite recurrence with three coefficients per
axis. Force derivatives can raise a p to d and retain the general recurrence.
With P primitives per shell, each quartet still costs O(P⁴) work.

### Python molecular replay

With the HF extension installed, run
`python regressions/scf/properties/h2o_esp.py` from the repository root.
It uses one Cartesian RHF/6-31G* solve with the tight thresholds above.
For each estimator it compares all ordered probe coordinates to the tight
`.dat` file and the fitted charges to the corresponding `.residual` header
using the bounds above. It also checks that both fits leave the RHF
energy and iteration count unchanged. The C++ replay separately checks
the supplied potentials and residuals.

### CUDA replay and density convergence

For this replay only, define `ATV_ESP_REPLAY` on the CPU and CUDA
`observe/esp_charges` translation units and add this directory to their
include path. The diagnostic captures the actual converted samples before
the CPU solve and at final CUDA retrieval. Production builds omit it.
With HF and CUDA enabled, compile the same client as CUDA C++20 and link
against `atomiverse`. Run beside the data and residual files. The CUDA `fit` call
takes a configured RHF method and runs it on the read-only geometry. It
consumes the density before the workspace is released. The supplied
potential path runs without RHF. Both paths check every charge against
PySCF as above and against CPU to 1e-9 relative. Both RHF runs use the
1e-12 energy threshold and 200-cycle limit. Both backends tighten
the orbital gradient limit to 1e-11 because the default √tol can leave the density
underconverged for this comparison. CUDA RHF also requires a density
change below 1e-12. For a closed-shell projector the orthonormal
commutator has two opposite transpose blocks ±2 F_vo. Its Frobenius
norm is √2 times the gradient norm. CUDA measures this before DIIS
and again with the physical Fock on the final unmixed step.

For spherical AOs, the normalized Cartesian-to-spherical matrix C from
RHF setup gives tr(P Cᵀ I C) = tr((C P Cᵀ) I). Two GEMMs transform the
density once. CUDA contracts the density into primitive-pair tiles,
weighting diagonal integrals by Pᵢᵢ and the rest by Pᵢⱼ + Pⱼᵢ.
Lanes evaluate probes and a segmented sum combines the tile contributions.
The existing nuclear attraction recurrence gives the
positive unit-probe integral before multiplication by −Z in the RHF
Hamiltonian. Subtracting the contraction from DZ gives the molecular
potential. Reversing this subtraction is the sign control.

SYRK and GEMV form the lower triangle and right side of the symmetric
KKT problem. For K = U diag(d) Uᵀ, apply U diag(d⁺) Uᵀ to the right side.
Use d⁺ = 1/d for |d| > 1e-12 max|d| and zero otherwise. SYEVD sorts
the spectrum, so only the two endpoints are needed for this maximum.
The singular values of symmetric K are |d|, giving the CPU minimum-norm
cutoff while retaining the sign of the constraint mode.

For G probes, A sites and N Cartesian AOs at bounded shell size and
contraction length, the fit costs O(G N² + G A² + A³), plus O(N³) for
a spherical transform. Additional storage is O(G A + A² + N²). Supplied
potentials omit both AO terms.

### Pointwise acceptance

Run `fit_potential` against both records and molecular `fit` only against
the tight record on each backend. Compare every probe and charge at
1e-9 relative to the reference. Use the larger of this bound and the
listed absolute floor where one applies.

| Quantity | Reference | Absolute floor (Hartree/e) |
| --- | --- | --- |
| Molecular V | Tight PySCF | 1e-9 |
| Molecular Dq − V with captured or pinned V | Tight PySCF residual | 1e-12 |
| Molecular CUDA V and Dq − V with captured V | CPU | 1e-12 |
| Supplied V and both supplied residuals | Corresponding PySCF record or CPU | None |
| All fitted charges (e) | Corresponding PySCF record or CPU | None |

Without a floor, exact zeros retain the absolute 1e-12 check in the
quantity's units. The molecular residual floor accounts for cancellation
near zero when the converged densities differ in their final digits.
The replay prints RMS, maximum magnitude, charge defect and the infinity norm of
Dᵀr + λ1 for r = Dq − V and λ = −mean(Dᵀr) (limit 1e-10 in atomic units).
Reversing the electronic sign and perturbing one supplied sample by
1e-6 Hartree/e must each fail the pointwise comparison.

The two RHF records cannot both pass for one density. For example, MK
probe 28 (zero-based) has −8.290280493650215e-6 and −8.290443816338922e-6
Hartree/e in the default and tight PySCF 2.15.1 records. The separation of
1.63323e-10 Hartree/e exceeds 1e-9 times the sum of the magnitudes.
Under that historical relative test the intervals were disjoint at
299 MK and 6,209 CHELPG probes. The default-gradient molecular result
is retained here for history only.
The CPU fit accumulates one triangle of DᵀD and DᵀV in extended precision
before the existing double-precision solve to reduce cancellation in Dq − V.

CUDA performs one step of iterative refinement after the eigensolve.
For x = (q, λ), form b − Kx = (Dᵀ(V − Dq) − λ1, Q − sum(q)) directly
from D and V and add K⁺(b − Kx) to x. This avoids subtracting large
rounded Gram products. The correction uses the same retained modes, so
it cannot add a discarded null-space component. It costs O(G A + A²)
and reuses probe-coordinate and eigensolver storage.

## Ordinary Löwdin charge and spin (lowdin.cpp)

Run `python tools/pin_charges_oracle.py` from the repository root with
PySCF 2.15.1. The five neutral Cartesian calculations converged with MINAO
and `conv_tol=1e-12`. Coordinates in Å follow the atom order below.
Water uses O (0, 0, 0.1173), H (0, 0.7572, −0.4692), H (0, −0.7572, −0.4692).
OH uses O at the origin and H (0, 0, 0.96966).

| PySCF 2.15.1 | (α, β) | Energy (Ha) | Charges (e) | Spin (electrons) |
| --- | --- | --- | --- | --- |
| H₂O RHF/6-31G* | (5, 5) | −76.01050498825703 | −0.7284015337457603, 0.36420076687288194, 0.36420076687288094 | 0, 0, 0 |
| H₂O RHF/STO-3G | (5, 5) | −74.96302313846292 | −0.25302172635316467, 0.126510863176583, 0.12651086317657412 | 0, 0, 0 |
| H₂O RHF/6-31G | (5, 5) | −75.98397447272197 | −0.5815654066627296, 0.29078270333136624, 0.29078270333136846 | 0, 0, 0 |
| H₂O RHF/6-31+G* | (5, 5) | −76.01744136076428 | −0.8407657822038175, 0.4203828911019002, 0.42038289110189997 | 0, 0, 0 |
| OH UHF/STO-3G | (5, 4) | −74.3626332768421 | −0.10959714722699765, 0.1095971472270092 | 1.055914870209958, −0.05591487020995972 |

The Python ECP case uses spherical RHF/def2-SVP on neutral AuH with Au
at the origin and H at (0, 0, 1.524) Å. The same script selects the
def2 potential via PySCF's `ecp={"Au": "def2-svp"}`. PySCF 2.15.1
converged with (10, 10) electrons at −135.34256700791695 Ha and printed
charges (0.13554696225967433, −0.1355469622596963) e and spin (0, 0).
The charge uses 79 − 60 = 19 for Au and 1 for H.

With the HF-enabled Python package installed, replay all six cases with
`python -m pytest python/tests/test_scf.py -k TestLowdin`. The Python
methods `lowdin_charge(frame)` and `lowdin_spin(frame)` read the converged
RHF or UHF result with `tol=1e-12` and `max_iter=200`. The five Cartesian
cases also set `conv_tol_grad=1e-12`.

Compile `lowdin.cpp` as a standalone C++20 client linked to `atomiverse`
with HF enabled. The absolute limits are 1e-6 e per charge, 1e-6 electrons
per spin population and 1e-10 for each sum in the same units. Charge sums
to zero and spin sums to α − β. Restricted spin must vanish exactly.
The original PySCF 2.14.0 water pin above still applies.

PySCF's `lo/orth.py::orth_ao` with method `lowdin`, phase adjustment off
and pre-orthogonalizer D = diag(1/√Sᵢᵢ) gives C = D (DSD)⁻¹ᐟ².
Require CᵀSC = I to exclude rank loss. With T = CᵀS, pass T P Tᵀ and I
to `scf/hf.py::mulliken_pop` or the spin-resolved `scf/uhf.py::mulliken_pop`
and `mulliken_spin_pop`. Meta-Löwdin would partition the AO space differently.

PySCF 2.15.1 printed the following AO populations (electrons, rounded).
For 6-31G* the order is O 1s, 2s, 3s, 2p(x,y,z), 3p(x,y,z),
3d(xx,xy,xz,yy,yz,zz), then 1s, 2s on each H. For STO-3G it is
O 1s, 2s, 2p(x,y,z), then 1s on each H.

```text
H2O 6-31G* total
1.977702493397 0.714179707677 0.482480712045
1.126512726254 0.745091703341 0.900491766166
0.871188614858 0.587899386386 0.740574579690
0.168703200254 0.000000000000 0.002298658888
0.203476255642 0.027721908631 0.180079820516
0.429875563373 0.205923669754 0.429875563373 0.205923669754
H2O STO-3G total
1.996016901458 1.676035174865 2.000000000000 1.100757574973 1.480212075057 0.873489136823 0.873489136823
OH STO-3G total
1.998074702996 1.848159058344 1.999544198967 1.000455801033 1.263363385887 0.890402852773
OH STO-3G spin
0.000223071188 0.014202308237 0.000455801033 0.999544198967 0.041489490784 -0.055914870210
OH pi alpha, beta off-diagonal [-1.1331613098391524e-16, 0.021344631146645365]
```

OH's degenerate π orbitals can rotate around z between solves. Compare
the O 2px, 2py block in its principal axes using the printed off-diagonal
(sum for total, difference for spin). Its eigenvalues are 1 and 2 for
population, 0 and 1 for spin. The atomic checks use the unrotated results.

### Cartesian CUDA replay

With CUDA and HF enabled the same client also runs each geometry with
`with_gradient(false).with_lowdin()` and reads `cuda::lowdin_charge` and
`cuda::lowdin_spin` from `result_handle()`. Both methods use a 200 iteration
limit. CPU uses a 1e-12 Ha energy tolerance and a 1e-12 DIIS residual.
CUDA uses a 1e-12 density residual. In addition to the PySCF and sum checks
above, each FP64 CUDA result must agree with the CPU within 1e-9 relative
error, including exact zero restricted spin. In single mode the Frame
stores coordinates in FP32. Round the input coordinates once for both
solvers in that mode so they evaluate the same geometry. Retain the
original PySCF pins and all tolerances in every mode.

For diagonal Rᵢᵢ = √Sᵢᵢ and R⁻¹ S R⁻¹ = U Λ Uᵀ, transform the occupied
columns as Y = U √Λ Uᵀ R C_occ. Squared row norms give the diagonal of
Y Yᵀ, the same transformed density used by the CPU. Concatenate UHF
occupied columns before both matrix multiplies, then sum and subtract
their spin-resolved populations. RHF uses the same row norm twice.
The Cartesian AO-to-shell and shell-to-atom maps assign populations to
nuclei. For n AOs, k occupied columns and A atoms, the eigensolve costs
O(n³), the transforms O(n²k), and the reductions O(nk + An). Scratch is
O(n² + nk + A) plus solver workspace. Only two A-element arrays and a
status word cross the device boundary for this analysis.

Compile the replay as CUDA C++20 when linking the CUDA library. For the
three cases below, the FP64 device replay printed these atomic
results in electronic units (rounded to 12 decimal places).

| Case | Charge [e] | Spin [electrons] |
| --- | --- | --- |
| Water RHF/6-31G* | −0.728401529200, 0.364200764600, 0.364200764600 | 0, 0, 0 |
| Water RHF/STO-3G | −0.253021726339, 0.126510863169, 0.126510863169 | 0, 0, 0 |
| OH UHF/STO-3G | −0.109597147000, 0.109597147000 | 1.055914866335, −0.055914866335 |

### CUDA evaluation of the molecular potential

For the s/p RHF density, index each AO pair by \(j(j+1)/2+i\) with
\(i \le j\). Each block sorts a tile of bra pairs once for both ket rows
by their two Cartesian components to reduce divergence in the Hermite
recurrence. Only bra indices at most the ket index contribute. Each
quartet writes all eight symmetry equivalents, so the dense tensor and
its quartic cost are unchanged. The sort uses only block-local scratch.

A stable flagged selection retains the Cartesian lattice order or the
atom, shell and spiral order of the MK surface. Sites and radii are in Å.
Both grids evaluate squared distances with nested fused multiply-adds
in x, y, z order. A probe exactly at the exclusion radius is retained
unless another site excludes it.
Only the retained probes enter the Bohr-space design matrix.

For primitive product exponent \(p\) and center \(P\), contract each
Hermite coefficient with \(P_{ij}+P_{ji}\) for distinct Cartesian AOs
and \(P_{ii}\) on the diagonal, including the Gaussian prefactor.
Each lane evaluates a probe \(C\) starting from
\(R^m_{000}=(-2p)^m F_m(p|P-C|^2)\). Descending degree keeps the
lower-degree terms of layer \(m+1\) live until their last use.
A segmented sum combines the tiles before subtracting the electronic
term from \(DZ\). This is the same density trace as the CPU calculation.
For fixed angular order the work scales with primitive pairs times
probes. Probe batches bound the partial sums to 64 MiB or one probe's
tiles, whichever is larger. The dense design still uses one double per
probe and site.

### CUDA molecular ESP diagonalization

The molecular fit uses the RHF density. For the device cyclic Jacobi solver,
a resident cooperative grid partitions the disjoint 2×2 matrix tiles and
eigenvector row pairs of each round. Each block reads the same pivots before
a grid barrier. The owners then apply `A_pq ← J_pᵀ A_pq J_q` and
`C_q ← C_q J_q` before the next barrier. This is the same orthogonal
similarity transform and accumulated eigenbasis used to form the occupied
density. Block reductions supply the global off-diagonal Frobenius norm.
Matrix updates cost O(n³) per sweep with O(n²) storage. Each block also
recomputes O(n²) rotation coefficients per sweep.

## RHF dipole and quadrupole reference protocol

Generate the reference from the repository root with PySCF 2.15.1.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B tools/pyscf_oracle/pin_rhf_multipoles.py > regressions/scf/properties/rhf_multipoles.jsonl
```

The input deck in the script uses the water geometry above, its rigid rotation
and translation, asymmetric H₃O⁺ and its translation. Each JSON line includes
the geometry, Cartesian basis, convergence settings and PySCF version.
The ion also uses a fixed origin of (0.4, −0.3, 0.2) Bohr as a control.

PySCF's `scf/hf.py` functions `make_rdm1`, `dip_moment` and `quad_moment`
use the spin-summed density. Relative to the nuclear charge centre, subtract
the electronic first and second moments from the nuclear moments to obtain
the dipole and second moment matrix M. Compare (3M − I tr M)/2 in the order
xx, xy, xz, yy, yz, zz. The absolute tolerance for every dipole and quadrupole
component, including zeros, is 1e-6 in atomic units.

The observer shifts shell centres to the nuclear charge centre before calling
`scf::internal::moment_block`. For each shell pair A,B it forms only the tile
P_AB = Σᵢ fᵢ (C_A u_Ai)(C_B u_Bi)ᵀ. Here u is the MO coefficient vector,
f includes spin occupancy and C is the shell's spherical-to-Cartesian map
(identity for Cartesian bases). This is the AB block of C P Cᵀ by linearity.
The same tile contracts all nine operators. Symmetry doubles off-diagonal
shell pairs. For bounded shell size and contraction length this costs
O(n² n_occ) work for n Cartesian AOs and constant scratch space.

Run `python regressions/scf/properties/rhf_multipoles.py` from the repository
root with the HF extension installed. The replay converts metal units to
atomic units, checks the archived water dipole and compares all components
with the new pins. For an origin displacement d and total charge q it adds
ΔM = qddᵀ − dμᵀ − μdᵀ before traceless projection and subtracts qd from μ.
The fixed-origin ion comparison must fail without this shift. Interchanging
xy and xz must also fail for the rotated water.

## Terminal OH doublet on a water chain

`uhf-lowdin-chain.jsonl` records PySCF 2.15.1 UHF for the first 89 atoms of
`benchmarks.scf.hf.thirty_two_water_chain()` in Å. Removing the last hydrogen
of the thirtieth water leaves 29 waters and OH. The neutral Cartesian STO-3G
calculation has 209 AOs and 150 α and 149 β electrons. With eight threads,
MINAO, 1e-10 Ha energy tolerance, 1e-8 orbital gradient tolerance and a
200-cycle cap, PySCF converged in 50 cycles at −2248.2499137739055 Ha.

To regenerate the populations from the repository root, run the following
with PySCF and the benchmark dependencies installed.

```python
from pyscf import gto, scf
from benchmarks.scf.hf import thirty_two_water_chain
from tools.pin_charges_oracle import lowdin_populations

c = thirty_two_water_chain()
mol = gto.M(atom=list(zip(c.atomic_numbers[:89], c.positions_angstrom[:89])),
            unit="Angstrom", basis="sto-3g", cart=True, charge=0, spin=1)
mf = scf.UHF(mol)
mf.init_guess, mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = "minao", 1e-10, 1e-8, 200
mf.kernel()
q, spin = lowdin_populations(mf)[:2]
print(q.tolist(), spin.tolist())
```

The helper applies PySCF `lo.orth.orth_ao` with ordinary Löwdin
orthogonalization after unit normalization. For T = CᵀS it transforms
each spin density from `scf.uhf.make_rdm1` as T Pσ Tᵀ. PySCF
`mulliken_pop` and `mulliken_spin_pop` then use identity overlap.

With the HF extension installed, run
`OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 python regressions/scf/properties/uhf_lowdin_chain.py`.
Each record contains the first and repeated charge and spin arrays for one
fresh determinant. The external absolute bound is 1e-6 per atom and the
totals must be within 1e-10 of zero charge and unit spin. The independent
repeatability check requires |x − r| ≤ 1e-9 |r| for every finite component,
including exact agreement at zero. The replay checks a compensating spin
perturbation on two atoms before solving. Independent solves currently fail
the spin repeatability check even when the frozen observations and external
comparison pass.
