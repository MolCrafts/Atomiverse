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
density once. Each CUDA block owns one probe and reduces triangular AO
pairs in a fixed order, weighting diagonal integrals by Pᵢᵢ and the rest
by Pᵢⱼ + Pⱼᵢ. The existing nuclear attraction recurrence gives the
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
the tight record on each backend. Only for molecular V against tight
PySCF, require |ΔV| ≤ max(1e-9 |Vref|, 1e-9 Hartree/e) at every probe.
For supplied V, all charges, both residuals and every CUDA versus CPU
comparison (including molecular V), require 1e-9 relative for nonzero
references and 1e-12 absolute for exact zeros. The replay
also checks Dq − V using pinned V independently of the captured V. It
prints RMS, maximum magnitude, charge defect and the infinity norm of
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
