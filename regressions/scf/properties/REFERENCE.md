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
