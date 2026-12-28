# scf/rhf

One case; every section below is run by `atv_regressions --case scf/rhf` and keeps its own oracle record.


## Reference — H₂O / STO-3G restricted Hartree–Fock total energy

### Method

Restricted Hartree–Fock (RHF), minimal STO-3G Gaussian basis, single-point
total electronic + nuclear-repulsion energy on a fixed water geometry. Driven
by the concrete `RHF` method through the public Frame API.

**One regression case, multi-device** (PyTorch-style): run
`reg_h2o_rhf_sto3g --device=cpu|cuda|both` (default `both` when built with
CUDA). Same geometry and literature pin on every device — not a separate
`*_cuda` sibling case.

### Reference value

**E_RHF/STO-3G(H₂O) = −74.961754 Hartree** at R(O–H) = 0.95 Å, ∠H–O–H = 104.5°.

Source: LibreTexts, *Live Textbook of Physical Chemistry* (R. Peverati),
§28.2 "Hartree–Fock Calculation for Water", which reports −74.961754063 Ha at
exactly this geometry. Cross-checked against PySCF 2.13 (`RHF`/`STO-3G` at the
same geometry reproduces the value to six decimals). The STO-3G basis itself is
from W. J. Hehre, R. F. Stewart, J. A. Pople, *J. Chem. Phys.* **51**, 2657
(1969), doi:10.1063/1.1672392. This is a cited literature value at the case
geometry, not a golden snapshot of Atomiverse's own output.

### Geometry

O at the origin; the two H symmetric about the +z axis in the xz-plane, so the
O–H bonds subtend the reference angle:

- R(O–H) = 0.95 Å
- ∠H–O–H = 104.5°

Derived Cartesian coordinates [Å], with the half-angle θ = 52.25° and
x_H = R sin θ, z_H = R cos θ — the same two formulas `reg_h2o_rhf_sto3g.cpp`
evaluates:

| Atom | x | y | z |
|---|---|---|---|
| O | 0.000000 | 0.0 | 0.000000 |
| H | +0.751155 | 0.0 | 0.581606 |
| H | −0.751155 | 0.0 | 0.581606 |

These are rounded for reading only. The case computes them in double
precision from R and the angle (0.7511550950566511 / 0.5816064160327268);
do not retype the rounded table into a consumer.

The molecule sits in a 20 Å cubic box (gas-phase; the box only supplies a
non-degenerate cell and does not enter the isolated-molecule SCF).

### Tolerance and its rationale

**1 × 10⁻³ Ha.** The citation geometry **coincides** with the case geometry, so
a tight milli-Hartree sanity window is honest: this checks that the public RHF
path reproduces the reference water energy at the very geometry the reference
quotes. (The engine in fact matches PySCF 2.13 at this geometry to below
1 × 10⁻⁵ Ha; the 1 × 10⁻³ window is a deliberately generous end-to-end sanity
band, not a high-precision benchmark — that belongs to an acceptance-time
external-engine comparison run outside this tree.)

### Provenance note (do not re-pair the old figure)

An earlier draft of this case cited **−74.9420 Ha** as a "Szabo & Ostlund"
water value. That pairing is wrong on two counts, recorded here so it does not
come back:

1. Szabo & Ostlund's worked minimal-basis STO-3G SCF example is **HeH⁺**, not
   water — the water number was misattributed.
2. −74.9420 Ha is the **Crawford Programming Project #3** water energy at a
   *stretched* geometry, R(O–H) = 1.1 Å, ∠H–O–H = 104.0° (reproduced to the
   quoted digits by PySCF 2.13). It is not an equilibrium-geometry literature
   value and does not match this case's 0.95 Å / 104.5° geometry.

The accepted equilibrium-geometry RHF/STO-3G water energy is ≈ −74.96 Ha, as
used above.

### What is checked

For each selected device, `RHF{STO3G}.run(frame)` converges and
the Frame energy `frame.meta.get(kEnergy)` [eV], converted to Hartree via
`units::kHartreeInEv`, lies within 1 × 10⁻³ Ha of the cited −74.961754 Ha.
Non-convergence, a non-finite energy, or an out-of-tolerance value exits
non-zero with `[device] got / want / tol`.

No public integral pack / solver bag: Frame + concrete RHF only.


## Reference — H2O RHF/STO-3G analytic gradient (device s/p force path)

**One case, multi-device:** `reg_h2o_rhf_sto3g_grad --device=cpu|cuda|both`
(default `both` when built with CUDA). Same PySCF pin on every device — not a
`*_cuda` sibling. Public RHF + Frame only.

**Why this case exists:** the device analytic s/p force path
(`launch_rhf_forces_sp`, `cuda::scf::RHF::forces`) is a delivered feature that
previously had only unit coverage (`tests/cuda/scf/test_rhf.cu`). This is its
e2e regression. The CUDA leg is **fail-closed**: it asserts
`last_scf_on_device()` *and* `last_force_on_device()`, so a silent host
fallback (grading `cpu::scf::RHF::forces` under a "cuda" banner) fails the
case instead of passing it. The out-of-coverage counterpart
(`scf/h2o_rhf_def2svp_grad` CUDA leg) asserts that `forces()` **throws**.

Oracle protocol: docs/tutorial/appendix-pyscf-oracle.md (external run, pinned).

| Field | Value |
|---|---|
| Geometry (Å) | O(0, 0, 0.1173); H(0, ±0.7572, −0.4692) |
| Basis | STO-3G — H2O carries s/p shells only, so Cartesian ≡ spherical |
| Convergence | `conv_tol = 1e-12`, RHF |
| PySCF version | 2.14.0 |
| Command | `~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py rhf --geom water --basis sto-3g --grad --conv-tol 1e-12` |
| **E_RHF** | **−74.963023138463 Ha** (same run as the `mp2-grad-h2o-sto3g` E_HF) |

### Pinned analytic gradient dE/dR [Ha/Bohr]

`mf.nuc_grad_method().kernel()`. Molecule lies in the yz-plane, so all x
components are numerically zero (~1e-16).

| Atom | ∂E/∂x | ∂E/∂y | ∂E/∂z |
|---|---|---|---|
| O      | 0 | 0 | −6.142775911808e-02 |
| H (+y) | 0 | −2.364133873480e-02 | +3.071387955904e-02 |
| H (−y) | 0 | +2.364133873480e-02 | +3.071387955904e-02 |

Σ over atoms ≈ (0, 0, 0) to ~1e-15 Ha/Bohr.

### Gates and their rationale

| Leg | Energy [Ha] | Element-wise vs pin [Ha/Bohr] | ‖Σ_A g_A‖ [Ha/Bohr] | Extra |
|---|---|---|---|---|
| cpu | 1e-8 | 1e-6 | 1e-8 | — |
| cuda | 1e-6 | 5e-6 | 1e-7 | `last_scf_on_device()` ∧ `last_force_on_device()`; CPU parity ≤ 2e-6 Ha/Bohr |

Both engines deliver **analytic** gradients, so the CPU leg reproduces PySCF
to well below 1e-6 Ha/Bohr; a wrong/missing Pulay or operator-derivative term
shows up at ≥ 1e-3 Ha/Bohr. The CUDA leg computes the same closed-form
quantities with device kernels whose accumulation order is not bit-identical
to the host, hence the looser 5e-6/1e-7 windows. On top of the shared external
pin the CUDA leg grades **same-settings CPU parity** at 2e-6 Ha/Bohr — the
Ha/Bohr equivalent of the 1e-4 eV/Å CUDA↔CPU force tolerance stated in
`tests/cuda/scf/test_rhf.cu` — per the sanctioned CUDA-ES rule that
same-settings CPU results are the correctness oracle.

Literature: Pulay, *Mol. Phys.* **17**, 197 (1969) (energy-weighted density /
Pulay forces); Helgaker, Jørgensen, Olsen, *Molecular Electronic-Structure
Theory* §10 (molecular gradients); Hehre, Stewart, Pople, *J. Chem. Phys.*
**51**, 2657 (1969), doi:10.1063/1.1672392 (STO-3G).

### Measurement log

| Item | Value |
| ---- | ----- |
| GH200 job id | **1039997** (node `n188`, NVIDIA GH200 120GB) — the committed tree |
| Toolchain | `GPU/buildenv-gcccuda/2026.03-cu13.0`, nvcc **13.0.88** / GNU 14.3.0; cubins sm_75 + runtime PTX JIT to ISA 90 |
| cpu leg | PASS — max element-wise err **3.870e-11** Ha/Bohr (gate 1e-6); ‖Σ_A g_A‖ 1.133e-14 (gate 1e-8) |
| cuda leg | PASS — `path=device` (both residency flags asserted true); max element-wise err **3.867e-11** Ha/Bohr (gate 5e-6); ‖Σ_A g_A‖ 4.430e-14 (gate 1e-7) |
| CUDA↔CPU parity | **3.200e-14** Ha/Bohr (gate 2e-6) |
| Job verdict | `=== ALL CUDA LEGS PASS ===` (this case + `h2o_rhf_def2svp_grad`, `--device=both`) |


## Reference — H2O RHF/def2-SVP analytic gradient, spherical harmonics (5d)

**One case, multi-device:** `reg_h2o_rhf_def2svp_grad --device=cpu|cuda|both`
(default `both` when built with CUDA). Same PySCF pin on every device — not a
`*_cuda` sibling. Public RHF + Frame only (no integral pack bag).

### Device legs — what `--device=cuda` actually exercises

The CUDA `--device=cuda` leg is a **negative envelope gate, not a gradient
result**. def2-SVP carries d shells, outside the device s/p STO-3G envelope
(`device_sp_sto3g_ok`, `src/cuda/scf/rhf.cu`), so `cuda::scf::RHF::forces`
**throws** `std::invalid_argument` with a how-to pointing at
`cpu::scf::RHF{basis}.forces(frame)`. There is no silent host-force fallback.

If the device envelope ever grows to cover def2-SVP this leg must fail
loudly — rewrite with device tolerances. The fail-closed *device* s/p
gradient e2e is `scf/h2o_rhf_sto3g_grad` (asserts the flags are true).
The PySCF pin below is the **CPU** leg.

Oracle protocol: docs/tutorial/appendix-pyscf-oracle.md (external run, pinned).

| 字段 | 值 |
|---|---|
| 几何 (Å) | O(0, 0, 0.1173); H(0, ±0.7572, −0.4692) |
| 基组 | def2-SVP, **spherical** (`cart=False`; the set's defining convention) |
| 收敛 | `conv_tol = 1e-12`, RHF |
| PySCF 版本 | 2.14.0 |
| 命令 | `gto.M(atom=..., unit='Angstrom', basis='def2-svp', cart=False)`; `mf=scf.RHF(mol); mf.conv_tol=1e-12; mf.kernel()`; `g = mf.nuc_grad_method().kernel()` |
| **E_RHF** | **−75.96098398708 Ha** (identical to the energy sibling — same run) |
| 对照容差 | 元素级 1e-6 Ha/Bohr;平移不变性 1e-8 Ha/Bohr |

### Pinned analytic gradient dE/dR [Ha/Bohr]

`mf.nuc_grad_method().kernel()` (PySCF has **no** `kick_start`; the entry point
is `.kernel()`). Molecule lies in the yz-plane, so all x components are
numerically zero (~1e-16).

| 原子 | ∂E/∂x | ∂E/∂y | ∂E/∂z |
|---|---|---|---|
| O  | 0            | 0             | +1.804450607022e-02 |
| H  | 0            | +1.107031890619e-02 | −9.022253035110e-03 |
| H  | 0            | −1.107031890619e-02 | −9.022253035110e-03 |

Σ over atoms = (−3e-30, +4.2e-15, −4.2e-15) Ha/Bohr — translationally invariant
to ~1e-15 (the regression gate is a looser 1e-8, covering the code's assembly).

`max|∂E/∂R| = 1.804450607022e-02 Ha/Bohr`.

### 为什么 1e-6 是判别阈值

PySCF 与 Atomiverse 都给**解析**梯度,同一 c2s 约定几何无关。正确的 c2s
sandwich(1e 路径)+ 密度反变换(2e 路径)复现 PySCF 到机器精度量级;错误的
约定/缺失的 Pulay 或算符导数项会产生 ≥ 1e-3 Ha/Bohr 的偏差,远高于本阈值。
d 壳层(l=2,6→5)在此几何上被激活,是约定错误最先暴露之处。

文献:Weigend & Ahlrichs, *PCCP* **7**, 3297 (2005), DOI 10.1039/B508541A
(def2-SVP 定义,球谐约定);Schlegel & Frisch, *Int. J. Quantum Chem.* **54**,
83 (1995), DOI 10.1002/qua.560540202(c2s 闭式系数);Pulay(能量加权密度 /
Pulay 力);Helgaker, Jørgensen, Olsen, *Molecular Electronic-Structure
Theory* §10(分子梯度)。

### Measurement log

GH200 job **1039997** (node `n188`, `GPU/buildenv-gcccuda/2026.03-cu13.0`,
nvcc 13.0.88): cpu leg PASS
(max element-wise err 1.681e-09 Ha/Bohr, gate 1e-6; ‖Σ_A g_A‖ 3.195e-14);
cuda leg was then a documented host-fallback. That fallback is **deleted**:
out-of-coverage `cuda::scf::RHF::forces` now throws. Re-gate the throw on
the next GH200 CUDA job.


## Reference — H2O RHF/def2-SVP, spherical harmonics (5d)

Oracle protocol: docs/tutorial/appendix-pyscf-oracle.md (external run, pinned).

| 字段 | 值 |
|---|---|
| 几何 (Å) | O(0, 0, 0.1173); H(0, ±0.7572, −0.4692) |
| 基组 | def2-SVP, **spherical** (`cart=False`; the set's defining convention) |
| 收敛 | `conv_tol = 1e-12`, RHF |
| PySCF 版本 | 2.14.0 |
| 命令 | `gto.M(atom=..., unit='Angstrom', basis='def2-svp', cart=False)`; `scf.RHF(mol).kernel()` |
| **E_RHF** | **−75.96098398708 Ha** |
| 对照容差 | 1e-8 Ha |

对照锚点(同几何、同版本):cartesian(6d)运行 `cart=True` 给
E = −75.9622197549911 Ha,nao 25 → 24;两者之差 ~1.2 mHa 即 6d 的 s-污染
分量的变分贡献 — 教程 ch04「笛卡尔与球谐高斯基」一节引用本数据。

文献:Weigend & Ahlrichs, *PCCP* **7**, 3297 (2005), DOI 10.1039/B508541A
(def2-SVP 定义,球谐约定);Schlegel & Frisch, *Int. J. Quantum Chem.* **54**,
83 (1995), DOI 10.1002/qua.560540202(c2s 闭式系数)。


## Reference — 弥散函数与阴离子:OH⁻ ε_HOMO 束缚性 + Cl⁻/H2O 总能量

Oracle protocol: docs/tutorial/appendix-pyscf-oracle.md(外部运行、钉定;
PySCF 绝不进 CMake/ctest)。

### 物理背景与文献

- 阴离子的多余电子结合松散,紧凑基组缺少慢衰减(弥散)函数,HOMO 呈非
  束缚或勉强束缚伪像;增广弥散函数恢复束缚:Kendall, Dunning, Harrison,
  *J. Chem. Phys.* **96**, 6796 (1992), DOI 10.1063/1.462569(aug-cc 增广
  弥散基组的定义文献)。
- 6-31G* 极化函数:Hariharan, Pople, *Theor. Chim. Acta* **28**, 213
  (1973), DOI 10.1007/BF00533485;6-31G 分裂价基:Ditchfield, Hehre,
  Pople, *J. Chem. Phys.* **54**, 724 (1971), DOI 10.1063/1.1674902。
- 本几何(r(OH) = 0.9640 Å)下的实测(PySCF)符号序:STO-3G 的 ε_HOMO
  为 **+0.2519 Ha(非束缚伪像)**,6-31G* 已勉强束缚(−0.0378 Ha),
  6-31+G* 弥散 sp 使其加深近 3 倍(−0.1036 Ha)。回归据此断言:STO-3G
  伪像为正、6-31+G* 严格低于 6-31G* 且与钉值同号,逐值对钉 ≤1e-6 Ha。

### 钉定值(全部 PySCF 2.14.0,`conv_tol = 1e-12`)

| 体系 | 基组(约定)| E_RHF [Ha] | ε_HOMO [Ha] | 回归容差 |
|---|---|---|---|---|
| OH⁻ | STO-3G (cart) | −74.056328130466 | **+0.251911715713** | ε ≤1e-6 |
| OH⁻ | 6-31G* (cart) | −75.326596547338 | −0.037774390226 | ε ≤1e-6 |
| OH⁻ | 6-31+G* (cart) | −75.376293363750 | −0.103579773338 | E ≤1e-7, ε ≤1e-6 |
| Cl⁻ | 6-31+G* (cart) | −459.539661044387 | (−0.150252200261) | E ≤1e-7 |
| H2O | aug-cc-pVDZ (sph) | −76.041393519987 | (−0.509406243328) | E ≤1e-7 |

约定:Pople 系(6-31G*/6-31+G*、STO-3G)在 PySCF 侧跑 `cart=True`
(笛卡尔 6d,匹配引擎的 per-set AngularConvention::Cartesian);
aug-cc-pVDZ 跑默认 `cart=False`(球谐,匹配 AngularConvention::Spherical)。

### 几何(Å;C++ 回归与 PySCF 钉定逐字相同)

- OH⁻:O(0, 0, 0); H(0, 0, 0.9640);charge = −1。
- Cl⁻:单原子 Cl(0, 0, 0);charge = −1。
- H2O:O(0, 0, 0.1173); H(0, ±0.7572, −0.4692)(与
  regressions/scf/properties / h2o_rhf_def2svp_sph 同一几何)。

### 钉定命令(逐字;venv `~/work/.x86_64/bin/python`,pyscf 2.14.0)

```python
from pyscf import gto, scf

def run(atom, basis, charge, cart):
    mol = gto.M(atom=atom, basis=basis, charge=charge, cart=cart,
                unit="Angstrom")
    mf = scf.RHF(mol); mf.conv_tol = 1e-12
    e = mf.kernel()
    homo = max(mf.mo_energy[mf.mo_occ > 0])
    return e, homo

oh = "O 0 0 0; H 0 0 0.9640"
run(oh, "sto-3g",  -1, True)   # E=-74.056328130466, eps=+0.251911715713
run(oh, "6-31g*",  -1, True)   # E=-75.326596547338, eps=-0.037774390226
run(oh, "6-31+g*", -1, True)   # E=-75.376293363750, eps=-0.103579773338
run("Cl 0 0 0", "6-31+g*", -1, True)   # E=-459.539661044387
h2o = "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692"
run(h2o, "aug-cc-pvdz", 0, False)      # E=-76.041393519987
```

### 已知偏差(有意为之,已文档化)

spec 叙事预期"6-31G* 下 ε_HOMO ≥ 0 伪像";实测该伪像出现在 STO-3G
(+0.2519 Ha),6-31G* 在本几何下已勉强束缚(−0.0378 Ha)。回归遵循
acceptance ac-006 的字面判据(逐基组对钉、6-31+G* 严格更低、与钉值同
号),并加钉 STO-3G 行以保留真实的"非束缚→束缚"符号翻转演示。见 spec
Design 的实现审计注记。


## H2/STO-3G RHF stability + broken-symmetry UHF — reference values

### Literature basis

- R. Seeger, J. A. Pople, *Self-consistent molecular orbital methods. XVIII.
  Constraints and stability in Hartree-Fock theory*, J. Chem. Phys. **66**,
  3045 (1977). DOI 10.1063/1.434318 — the internal/external classification:
  a real RHF solution is **internally** stable iff the lowest eigenvalue of
  the singlet ¹(A+B) orbital-Hessian block is ≥ 0, and **externally**
  (triplet, RHF→UHF) stable iff the lowest eigenvalue of ³(A+B) is ≥ 0.
- A. Szabo, N. S. Ostlund, *Modern Quantum Chemistry*, §3.8.7 — stretched
  H2: beyond the Coulson-Fischer point the RHF solution is a saddle point
  in the unrestricted parameter space and UHF dissociates below it.
- Closed-shell spatial-orbital blocks (real orbitals, chemist notation):
  ¹A = δδ(ε_a−ε_i) + 2(ai|jb) − (ij|ab), ¹B = 2(ai|bj) − (aj|bi);
  ³A = δδ(ε_a−ε_i) − (ij|ab),            ³B = −(aj|bi).

### Oracle: PySCF 2.14.0 (external run — nothing here reads PySCF)

Interpreter: `~/work/.x86_64/bin/python` (pyscf 2.14.0). STO-3G is run with
`cart=True` for consistency with the engine convention (Pople bases =
Cartesian), which is a no-op for the s-only H2 case.

The eigenvalue pins were produced by building (A+B) per channel **from the
formulas above** with converged-RHF MO integrals (`mol.intor('int2e')` +
einsum quarter transforms), then `numpy.linalg.eigvalsh` — i.e. an
independent implementation of the same matrices this regression's kernel
builds. PySCF's own `mf.stability(external=True, return_status=True)`
verdicts were recorded as corroboration of the sign classification (PySCF's
internal hessian operators carry different overall scale factors, so the
booleans — not its raw hop values — are the cross-check).

Command (verbatim):

```bash
~/work/.x86_64/bin/python - <<'EOF'
import numpy as np
from pyscf import gto, scf
for R in (0.735, 1.5):
    mol = gto.M(atom=f"H 0 0 0; H 0 0 {R}", basis="sto-3g", cart=True,
                unit="Angstrom", verbose=0)
    mf = scf.RHF(mol); mf.conv_tol = 1e-12
    e_rhf = mf.kernel()
    C, eps, no = mf.mo_coeff, mf.mo_energy, mol.nelectron // 2
    n = C.shape[1]; nv = n - no
    Co, Cv = C[:, :no], C[:, no:]
    eri = mol.intor("int2e")
    ovov = np.einsum("ua,vi,uvls,lb,sj->aibj", Cv, Co, eri, Cv, Co, optimize=True)
    oovv = np.einsum("ui,vj,uvls,la,sb->ijab", Co, Co, eri, Cv, Cv, optimize=True)
    de = eps[no:, None] - eps[None, :no]
    nov = no * nv
    A1 = np.zeros((nov, nov)); B1 = np.zeros((nov, nov))
    A3 = np.zeros((nov, nov)); B3 = np.zeros((nov, nov))
    for a in range(nv):
        for i in range(no):
            for b in range(nv):
                for j in range(no):
                    p, q = a * no + i, b * no + j
                    dd = de[a, i] if (a == b and i == j) else 0.0
                    A1[p, q] = dd + 2 * ovov[a, i, b, j] - oovv[i, j, a, b]
                    B1[p, q] = 2 * ovov[a, i, b, j] - ovov[a, j, b, i]
                    A3[p, q] = dd - oovv[i, j, a, b]
                    B3[p, q] = -ovov[a, j, b, i]
    w1 = np.linalg.eigvalsh(A1 + B1); w3 = np.linalg.eigvalsh(A3 + B3)
    st = mf.stability(external=True, return_status=True)
    print(R, e_rhf, w1[0], w3[0], st[2], st[3])
    if R == 1.5:
        th = np.pi / 4
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        Ca = C.copy(); Cb = C.copy()
        Ca[:, :2] = C[:, :2] @ rot; Cb[:, :2] = C[:, :2] @ rot.T
        mfu = scf.UHF(mol); mfu.conv_tol = 1e-12
        e_uhf = mfu.kernel(dm0=(Ca[:, :1] @ Ca[:, :1].T, Cb[:, :1] @ Cb[:, :1].T))
        print("UHF", e_uhf, mfu.spin_square())
EOF
```

### Pinned values (Hartree)

| Quantity | R = 0.735 Å | R = 1.5 Å |
|---|---|---|
| E_RHF | −1.1169989968 | −0.9108735546 |
| λ_min ¹(A+B) (internal) | +1.1351770407 | +0.7088965814 |
| λ_min ³(A+B) (external) | +0.4114522416 | −0.2092471629 |
| PySCF `mf.stability` verdict | stable / stable | internal stable / external **unstable** |
| E_UHF (broken symmetry) | — | −0.9577067934 (⟨S²⟩ = 0.6949) |
| E_UHF − E_RHF | — | −0.0468332388 |

### What the regression checks

1. R = 1.5 Å: engine RHF energy, internal and external lowest eigenvalues
   match the pins to 1e-6 Ha; external < 0 while internal ≥ 0 (the
   Seeger-Pople trap: internal stability does NOT imply external stability).
2. UHF seeded from `StabilityResult::rotated_C` (α density from the rotated
   coefficients, β from the unrotated RHF density, via the public
   `SCFInitialGuess`) converges to the pinned broken-symmetry energy and
   lies below RHF by ≥ 1e-4 Ha (actual margin ≈ 0.047 Ha).
3. R = 0.735 Å: both channels stable with pinned positive eigenvalues.

Tolerances: 1e-6 Ha on energies and eigenvalues (engine vs PySCF integral
parity); the UHF-below-RHF gate is the spec's 1e-4 Ha. Runtime ≪ 60 s.


## SCF convergence layer — initial guesses + far-field mixers (H2O/def2-SVP)

End-to-end case for `hf-capability-gaps-07-guess`:

1. **Guess quality** (H2O/def2-SVP RHF, equilibrium geometry): iteration
   counts must order `Hueckel < Hcore` and `SAP < Hcore`, and every guess
   must converge to the pinned RHF energy.
2. **Far-field mixer contrast** (2.6×-stretched H2O/def2-SVP UHF): plain
   CDIIS stalls within a 60-iteration budget on the *unstable*
   spin-symmetric solution, while `ADIIS→CDIIS` converges to the pinned
   broken-symmetry UHF minimum within 1e-6 Ha.

### Literature

- S. Lehtola, *Assessment of Initial Guesses for Self-Consistent Field
  Calculations. Superposition of Atomic Potentials: Simple yet Efficient*,
  J. Chem. Theory Comput. **15**, 1593 (2019).
  DOI [10.1021/acs.jctc.8b01089](https://doi.org/10.1021/acs.jctc.8b01089)
  — extended-Hückel and SAP initial guesses.
- K. N. Kudin, G. E. Scuseria, E. Cancès, *A black-box self-consistent
  field convergence algorithm: One step closer*, J. Chem. Phys. **116**,
  8255 (2002). DOI
  [10.1063/1.1470195](https://doi.org/10.1063/1.1470195) — EDIIS.
- X. Hu, W. Yang, *Accelerating self-consistent field convergence with the
  augmented Roothaan–Hall energy function*, J. Chem. Phys. **132**, 054109
  (2010). DOI [10.1063/1.3304922](https://doi.org/10.1063/1.3304922)
  — ADIIS.

### Oracle (PySCF 2.14.0, external — never a build/test dependency)

Interpreter: `~/work/.x86_64/bin/python` (pyscf 2.14.0, def2-SVP spherical).

#### Part 1 — equilibrium H2O iteration counts + energy pin

```python
from pyscf import gto, scf
mol = gto.M(atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
            basis="def2-svp", verbose=0)
for ig in ["hcore", "minao", "huckel", "sap"]:
    mf = scf.RHF(mol)
    mf.init_guess = ig
    mf.conv_tol = 1e-9
    e = mf.kernel()
    print(f"init_guess={ig:7s} cycles={mf.cycles:3d} converged={mf.converged} E={e:.11f}")
mf = scf.RHF(mol); mf.conv_tol = 1e-12
print("RHF equilibrium E(conv_tol=1e-12) =", f"{mf.kernel():.11f}")
```

Output (2026-07-21):

```
init_guess=hcore   cycles= 10 converged=True E=-75.96098398708
init_guess=minao   cycles=  8 converged=True E=-75.96098398708
init_guess=huckel  cycles=  8 converged=True E=-75.96098398708
init_guess=sap     cycles=  8 converged=True E=-75.96098398708
RHF equilibrium E(conv_tol=1e-12) = -75.96098398708
```

Pinned: **E_RHF(eq) = −75.96098398708 Ha**; PySCF guess ordering
hcore(10) > minao(8) = huckel(8) = sap(8). (PySCF's `huckel` is Lehtola's
parameter-free on-the-fly variant; Atomiverse implements the static-VSIP
extended Hückel from the same paper, so only the *ordering vs. hcore* is
comparable, not the exact count.)

#### Part 2 — stretched-H2O UHF broken-symmetry pin

Geometry = regression geometry at stretch 2.6:
`hx = 0.7572·2.6 = 1.96872`, `hz = 0.1173 − 0.5865·2.6 = −1.40760` Å.

```python
from pyscf import gto, scf
mol = gto.M(atom="O 0 0 0.1173; H 0 1.96872 -1.40760; H 0 -1.96872 -1.40760",
            basis="def2-svp", spin=0, verbose=0)
mf = scf.UHF(mol)
mf.conv_tol = 1e-12
mf.max_cycle = 500
mf.kernel()
print("first solution:", f"{mf.e_tot:.11f}", mf.converged)
for it in range(8):
    mo1 = mf.stability()[0]
    if mo1 is mf.mo_coeff:
        print("stable after", it, "rotations"); break
    mf.kernel(dm0=mf.make_rdm1(mo1, mf.mo_occ))
print("final UHF E =", f"{mf.e_tot:.11f}", "converged:", mf.converged)
print("<S^2> =", mf.spin_square()[0])
```

Output (2026-07-21):

```
first solution: -75.35728186304 True
  restarted -> -75.71896632261 True
stable after 1 rotations
final UHF E = -75.71896632261 converged: True
<S^2> = 1.9709626405956904
```

Pinned: **E_UHF(broken symmetry) = −75.71896632261 Ha** (⟨S²⟩ ≈ 1.97).
Note that PySCF's own default-guess UHF also lands first on the *unstable*
spin-symmetric solution (−75.35728186304) — the very state the plain-CDIIS
engine run oscillates around without converging, which is what makes this a
genuine far-from-convergence case rather than an engine artifact.

### Engine evidence (Atomiverse, this machine, 2026-07-21)

```
H2O/def2-SVP RHF (tol=1e-9), iterations per guess:
  hcore    iters= 16   minao iters= 16   hueckel iters= 14   sap iters= 14
2.6x-stretched H2O/def2-SVP UHF (tol=1e-9, hcore guess, damping 0,
diis_start_iter 1, budget 60):
  CDIIS alone : 60 iterations, NOT converged, E ~ -75.357 (symmetric state)
  ADIIS->CDIIS: 38 iterations, converged, E = -75.71896632 Ha
```

### Acceptance

- Every equilibrium guess converges to −75.96098398708 Ha within 1e-7.
- `iters(Hueckel) < iters(Hcore)` and `iters(SAP) < iters(Hcore)`.
- Stretched UHF: CDIIS-alone **not** converged in 60 iterations;
  ADIIS→CDIIS converged with |E − (−75.71896632261)| ≤ 1e-6 Ha.
- Runtime ≤ 60 s, single process.


## SOSCF hard cases — CIAH second-order SCF vs PySCF `mf.newton()`

End-to-end case for `hf-capability-gaps-09-soscf`:

1. **Case A (RHF pin)** — stretched N₂, R = 2.5 Å, 6-31G (Cartesian), Hcore
   guess. `soscf = true` must converge onto the PySCF `mf.newton()` solution
   (energy ≤ 1e-8 Ha, HOMO ≤ 1e-6 Ha — stretched N₂ RHF has multiple SCF
   solutions, the HOMO pins the basin), with a Newton-phase macro count
   ≤ 2× the PySCF pin, and fewer total iterations than plain CDIIS.
2. **Case B (UHF stall contrast)** — 2.6×-stretched H₂O, def2-SVP, UHF from
   the Hcore guess (the 07-link hard case, used per the spec's fallback
   allowance after stretched-N₂ RHF turned out to converge fine under the
   engine's CDIIS — no stall contrast there). Plain CDIIS oscillates around
   the unstable spin-symmetric solution for the whole 60-iteration budget;
   the DIIS-early/SOSCF-finish escalation converges onto the pinned
   broken-symmetry minimum.

### Literature

- Q. Sun, *Co-iterative augmented Hessian method for orbital optimization*,
  [arXiv:1610.08423](https://arxiv.org/abs/1610.08423) (2016) — the CIAH
  augmented-Hessian eigenproblem [[0, gᵀ],[g, H]](1; κ) = λ(1; κ) solved by
  σ-vector co-iteration; PySCF's `mf.newton()` implements it.
- T. Helgaker, P. Jørgensen, J. Olsen, *Molecular Electronic-Structure
  Theory* (Wiley, 2000), ch. 10 — orbital-rotation parameterization E(κ),
  gradient g_ai = (∂E/∂κ_ai) ∝ F_ai, second-order convergence conditions.
- R. Seeger, J. A. Pople, *Self-consistent molecular orbital methods.
  XVIII*, J. Chem. Phys. **66**, 3045 (1977).
  DOI [10.1063/1.434318](https://doi.org/10.1063/1.434318) — the stability
  rotation used to seed the PySCF broken-symmetry reference run.

### Oracle (PySCF 2.14.0, external — never a build/test dependency)

Interpreter: `~/work/.x86_64/bin/python` (pyscf 2.14.0). 6-31G is a Pople
basis → `cart=True` (engine convention); def2-SVP is spherical → default.
SOSCF macro counts are parsed from the `macro= N` lines of the verbose log:

```python
import io, re
from pyscf import gto, scf

def run_newton(mf, dm0):
    buf = io.StringIO()
    mf.verbose = 4
    mf.stdout = buf
    e = mf.kernel(dm0=dm0)
    macros = re.findall(r"macro= *(\d+)", buf.getvalue())
    return e, mf.converged, (int(macros[-1]) + 1 if macros else -1)
```

#### Case A — N₂ R = 2.5 Å, 6-31G (cart), RHF, hcore guess

```python
mol = gto.M(atom="N 0 0 0; N 0 0 2.5", basis="6-31G", cart=True, verbose=0)
mf = scf.RHF(mol)
mf.conv_tol = 1e-12
dm0 = mf.get_init_guess(key="hcore")
nt = scf.RHF(mol).newton()
nt.conv_tol = 1e-12
e, conv, n_macro = run_newton(nt, dm0)
homo = nt.mo_energy[mol.nelectron // 2 - 1]
print(conv, n_macro, f"{e:.11f}", f"{homo:.9f}")
```

Output (2026-07-21):

```
A: N2 R=2.5 6-31G cart RHF newton(hcore): conv=True macro=4 E=-108.21122307939 HOMO=-0.304093695
```

Pinned: **E = −108.21122307939 Ha, HOMO = −0.304093695 Ha, 4 macro
cycles**. (Solution multiplicity note: PySCF DIIS from the *minao* guess
lands on a different RHF solution, −108.10642431699 Ha / HOMO −0.36332151 —
the HOMO assertion is what pins the basin.)

#### Case B — H₂O 2.6×, def2-SVP, UHF broken-symmetry minimum

```python
stretch = 2.6
hx = 0.7572 * stretch
oz = 0.1173
hz = oz + (-0.4692 - oz) * stretch
mol2 = gto.M(atom=f"O 0 0 {oz}; H 0 {hx} {hz}; H 0 {-hx} {hz}",
             basis="def2-SVP", cart=False, verbose=0)

## The broken-symmetry state + its energy: newton from PySCF's own
## stability-rotated density (Seeger-Pople).
umf = scf.UHF(mol2); umf.conv_tol = 1e-12; umf.max_cycle = 200
umf.kernel()                       # -75.35728186304 (unstable, <S2>=0)
mo1 = umf.stability()[0]
dm_bs = umf.make_rdm1(mo1, umf.mo_occ)
un = scf.UHF(mol2).newton(); un.conv_tol = 1e-12
e2, conv2, n_macro2 = run_newton(un, dm_bs)   # 4 macros, warm seed

## Escalation-equivalent macro pin: engine-like mixed-Hcore guess (20-degree
## alpha HOMO/LUMO mixing = the engine's apply_homo_lumo_mixing), 6 DIIS
## warmup cycles, then newton — the protocol comparable to the engine's
## DIIS-early/SOSCF-finish escalation.
import numpy, scipy.linalg
h = mol2.intor("int1e_kin") + mol2.intor("int1e_nuc")
s_ao = mol2.intor("int1e_ovlp")
e_h, c_h = scipy.linalg.eigh(h, s_ao)
na = nb = 5
theta = 0.3490658503988659
ca = c_h.copy()
homo_c, lumo_c = ca[:, na - 1].copy(), ca[:, na].copy()
ca[:, na - 1] = numpy.cos(theta) * homo_c + numpy.sin(theta) * lumo_c
ca[:, na] = -numpy.sin(theta) * homo_c + numpy.cos(theta) * lumo_c
dm_a = ca[:, :na] @ ca[:, :na].T
dm_b = c_h[:, :nb] @ c_h[:, :nb].T
w = scf.UHF(mol2); w.conv_tol = 1e-12; w.max_cycle = 6
w.kernel(dm0=(dm_a, dm_b))
nk = scf.UHF(mol2).newton(); nk.conv_tol = 1e-12
ek, ck, mk = run_newton(nk, w.make_rdm1())    # 8 macros to the BS minimum
```

Output (2026-07-21):

```
B:   UHF newton(stability dm0):      conv=True macro=4 E=-75.71896632262 S2=1.9710
B'': UHF 6xDIIS-warmup + newton:     conv=True macro=8 E=-75.71896632262 S2=1.9710
```

Pinned: **E_BS = −75.71896632262 Ha, ⟨S²⟩ = 1.9710; escalation-equivalent
newton macro count = 8** (the regression asserts the engine's Newton-phase
count ≤ 2×8).

Seed-sensitivity record (why the escalation-equivalent pin is the honest
one — PySCF newton from colder or shallower seeds does NOT reach the BS
minimum at all):

```
newton(hcore dm0, no mixing)          : macro –, E=-75.35474626683  S2=0.00  (wrong state)
newton(mixed-hcore dm0, no warmup)    : macro 20, E=-75.44063850496 S2=1.01  (wrong state)
newton(3xDIIS warmup from mixed dm0)  : macro 6,  E=-75.35474626683 S2=0.00  (wrong state)
newton(4xDIIS warmup from mixed dm0)  : macro 7,  E=-75.39162489736 S2=0.00  (wrong state)
newton(5xDIIS warmup from mixed dm0)  : macro 4,  E=-75.35728186304 S2=0.00  (wrong state)
newton(6xDIIS warmup from mixed dm0)  : macro 8,  E=-75.71896632262 S2=1.9710 (BS minimum)
newton(stability-rotated converged dm): macro 4,  E=-75.71896632262 S2=1.9710 (BS minimum)
```

The ⟨S²⟩ check (not per-channel HOMOs) pins solution identity because the
BS minimum is a mirror-degenerate pair (α/β swap): the two members have
identical E and ⟨S²⟩ but swapped channel HOMOs (−0.60595 / −0.50190 Ha).

### Engine result (this regression, tol = 1e-9, budget 60)

```
Case A: CDIIS 13 iters conv → -108.21122307947; SOSCF 6 iters (newton 4) → -108.21122307941, HOMO -0.30409370
Case B: CDIIS 60 iters NOT converged (oscillating ~ -75.357);
        SOSCF 13 iters (newton 9) → -75.71896632262, <S2> = 1.9710
```


## Reference — staged CUDA RHF driver, H₂/STO-3G and H₂O/6-31G

### Method

Restricted Hartree–Fock total energy through the public Frame API.

- CPU: `cpu::scf::RHF{basis, charge, tol, max_iter}.run(frame)`.
- CUDA: `cuda::scf::RHF` is `cuda::Driver<scf::Phase>` (fock, mix,
  diagonalize, density, check). The H₂/STO-3G leg must report
  `last_scf_on_device()` and `last_force_on_device()`. A host ERI fill
  under a CUDA banner is not a pass.

**One regression, multi-device.** `reg_es-cuda-rhf-driver --device=cpu|cuda|both`
(default `both` when built with CUDA). The `.cpp` is the CUDA-off path.

### Oracle

Offline PySCF 2.14.0, `tools/pyscf_oracle/pin_scf.py`, `conv_tol=1e-12`,
Cartesian (`cart=True`; neither basis has a d shell, so pure vs Cartesian
does not change the energy).

```
python tools/pyscf_oracle/pin_scf.py rhf --geom h2 --basis sto-3g
python tools/pyscf_oracle/pin_scf.py rhf --geom water --basis 6-31g
```

| System | Basis | Geometry [Å] | E_RHF [Ha] |
| --- | --- | --- | --- |
| H₂ | STO-3G | H (0,0,0), H (0,0,0.74) | −1.1167593073964255 |
| H₂O | 6-31G | O (0,0,0.1173), H (0, ±0.7572, −0.4692) | −75.98397447272204 |

`oracle: pyscf` 2.14.0 (`pyscf.scf.RHF.kernel`). Not an Atomiverse measurement.

### Tolerance

Same bands as `scf/h2o_rhf_sto3g_grad` for the RHF total energy:

| Device | \|E − E_PySCF\| |
| --- | --- |
| cpu | 1e-8 Ha |
| cuda (H₂/STO-3G only) | 1e-6 Ha |

H₂O/6-31G is outside the device s/p STO-3G integral kernel (`device_sp_sto3g_ok`).
The CUDA leg does **not** run it. Grading the transitional host-ERI fill as a
device result is forbidden. The 6-31G pin is the CPU leg only.

### What is checked

Both systems converge and `energy()` [Hartree] and `kEnergy` [eV] / Ha agree
with the pin inside the device band. The CUDA H₂ leg additionally requires
the device SCF and analytic-force flags. Non-convergence, a host-integral
CUDA path, or an out-of-tolerance energy exits non-zero.


## Reference — H₂O RHF, Cartesian d (6-31G*) and Cartesian f (def2-TZVP)

**One case, multi-device:** `reg_hf-cuda-lgt1 --device=cpu|cuda|both`
(default `both` when built with CUDA). Same PySCF pins on every device.
Public `RHF` + Frame only.

### Systems

Geometry [Å], the `water` preset of `tools/pyscf_oracle/pin_scf.py`:

| Atom | x | y | z |
|---|---|---|---|
| O | 0 | 0 | 0.1173 |
| H | 0 | 0.7572 | −0.4692 |
| H | 0 | −0.7572 | −0.4692 |

20 Å cubic box (gas phase; the cell is not used by the isolated-molecule SCF).

| System | Basis | What l > 1 it exercises | PySCF `cart` | nao | E_RHF [Ha] |
|---|---|---|---|---|---|
| H₂O | 6-31G* | Cartesian d on O (6 functions) | true | 19 | −76.01050498825705 |
| H₂O | def2-TZVP | Cartesian f on O (10 functions), then the basis's spherical sandwich (7f / 5d) | false | 43 | −76.05900476057711 |

def2-TZVP is a spherical basis. The device (and the CPU) still **evaluates**
the oxygen f shell as ten Cartesian GTOs (`fill_cart_comps`, libcint order)
and the oxygen d shells as six, then applies the same `CartToSph` sandwich
as `IntegralWorkspace` (`integrals.cpp`). A Cartesian-only PySCF run
(`--cart`, nao 48) prints **−76.05941121596425 Ha** and is **not** this pin:
that number is the unsandwiched basis, which the public `BasisSet::Def2TZVP`
does not publish.

H₂ / STO-3G and H₂O / 6-31G never put l > 1 on an atom, so they are not
this case.

### Oracle

PySCF 2.14.0, `conv_tol = 1e-12`, offline:

```
python tools/pyscf_oracle/pin_scf.py rhf --geom water --basis 6-31g*
python tools/pyscf_oracle/pin_scf.py rhf --geom water --basis def2-tzvp
```

`cart` follows the script default (Pople Cartesian, def2 spherical).

CPU tolerance **1e-8 Ha**, the same window as H₂O RHF/def2-SVP
(`regressions/scf/rhf`). The CPU leg matches the pin to
~1e-12 Ha.

CUDA tolerance **1e-6 Ha**, the same window as the device H₂/STO-3G energy
pin. The device McMurchie–Davidson ERI is not bit-identical to the CPU Rys
engine; on this geometry the device is 3e-8 Ha (6-31G*) and 4e-7 Ha
(def2-TZVP) from the pin.

### Device leg

This energy-only case uses `cuda::scf::RHF` with `with_gradient(false)`.
The SCF must report `last_scf_on_device()` and must not report
`last_force_on_device()`. There is no host ERI fill.


## Reference — H₂O dimer HF/6-31G* Boys–Bernardi counterpoise

### Method

Restricted Hartree–Fock (RHF), Pople 6-31G\* (Cartesian), single-point
Boys–Bernardi counterpoise (CP) correction on a fixed water-dimer geometry.
Driven by the public `cpu::scf::Counterpoise` orchestrator over
`cpu::scf::RHF` (five serial SCFs: dimer, free A, free B, A-with-B-ghost,
B-with-A-ghost). Frame is the sole geometry currency; ghost markers live on
the method (`ghost_atoms`), never on Frame.

### Literature

Boys, S. F. & Bernardi, F. *Mol. Phys.* **19**, 553 (1970).
DOI [10.1080/00268977000101561](https://doi.org/10.1080/00268977000101561).

Sign convention (locked in code, tests, and tutorial):

\[
\mathrm{bsse} = (E_A^{AB} - E_A^{A}) + (E_B^{AB} - E_B^{B}) \le 0
\]

\[
\Delta E_{\mathrm{CP}} = E_{AB}^{AB} - E_A^{AB} - E_B^{AB}
\]

Monomer energy lowers in the larger dimer basis, so BSSE is non-positive;
\(|\mathrm{bsse}|\) is the magnitude of the basis-set superposition error.

### Geometry

Fixed water-dimer Cartesian coordinates [Å]:

| Atom | role | x | y | z |
|---|---|---:|---:|---:|
| O | A | −1.551007 | −0.114520 | 0.000000 |
| H | A | −1.934259 | 0.762503 | 0.000000 |
| H | A | −0.599677 | 0.040712 | 0.000000 |
| O | B | 1.350625 | 0.111469 | 0.000000 |
| H | B | 1.680398 | −0.373741 | −0.758561 |
| H | B | 1.680398 | −0.373741 | 0.758561 |

Monomer A = indices `{0,1,2}`; monomer B = `{3,4,5}`. Gas-phase 30 Å cubic
box (cell does not enter the isolated-molecule SCF).

### Externally pinned PySCF values

Oracle engine: **PySCF 2.14.0**, `scf.RHF`, basis `'6-31g*'`, **`cart=True`**
(matching Atomiverse Pople Cartesian convention; PySCF's default is spherical
and would disagree by ~0.01 mHa on the CP energy), `unit='Angstrom'`, ghost
atoms via the `ghost:O` / `ghost:H` element prefix. Convergence default.
Dimer AO count = 38 (Cartesian 6-31G\*).

```python
from pyscf import gto, scf

geom = """
O  -1.551007  -0.114520   0.000000
H  -1.934259   0.762503   0.000000
H  -0.599677   0.040712   0.000000
O   1.350625   0.111469   0.000000
H   1.680398  -0.373741  -0.758561
H   1.680398  -0.373741   0.758561
"""
e_dimer = scf.RHF(gto.M(atom=geom, basis="6-31g*", unit="Angstrom",
                        cart=True, verbose=0)).kernel()
## free monomers, then ghost: prefixes for A-in-AB and B-in-AB
## → e_a, e_b, e_a_ghost, e_b_ghost  (all with cart=True)
e_int_cp = e_dimer - e_a_ghost - e_b_ghost
bsse = (e_a_ghost - e_a) + (e_b_ghost - e_b)
```

Pinned scalars [Hartree] (cart=True):

| Quantity | PySCF 2.14.0 |
|---|---:|
| \(E_{AB}^{AB}\) | −152.02982896658477 |
| \(E_A^{A}\) | −76.01034691284323 |
| \(E_B^{B}\) | −76.01045593149992 |
| \(E_A^{AB}\) (B ghost) | −76.01072014609187 |
| \(E_B^{AB}\) (A ghost) | −76.01156637927771 |
| \(\Delta E_{\mathrm{raw}}\) | −0.00902612224162 |
| \(\Delta E_{\mathrm{CP}}\) | **−0.00754244121519** |
| bsse | **−0.00148368102643** (≈ 1.48 mHa) |

These are **external** pins, not golden snapshots of Atomiverse output.

### Tolerance and its rationale

**1 × 10⁻⁶ Ha** on `e_int_cp` and `bsse`. Same-geometry, same Cartesian
basis, pure HF integral path — micro-Hartree agreement with PySCF is the
honest acceptance window for this chain link. The CP correction magnitude
(~1.5 mHa) sits in the published milli-Hartree class for HF/6-31G\* water
dimer BSSE.

### What is checked

`cpu::scf::Counterpoise().run(dimer, rhf)` with
`cpu::scf::RHF rhf{Pople631Gs}` yields `e_int_cp` and `bsse` within 1e-6 Ha of the
PySCF pins above; `bsse ≤ 0`; `|bsse|` in [0.1, 50] mHa. Non-finite or
out-of-tolerance values exit non-zero with `got / want / tol`.

### Public Python replay against PySCF 2.15.1

Run from the repository root with eight threads. The archived
[`counterpoise.jsonl`](counterpoise.jsonl) holds the input, ghost labels,
AO and electron counts, cycle counts and printed energies in Ha.

```sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python -B tools/pyscf_oracle/pin_counterpoise.py --case water-dimer-631gs --tol 1e-12 --grad-tol 1e-8 --max-cycle 200
python -B tools/pyscf_oracle/pin_counterpoise.py --defaults
python -B regressions/scf/rhf/counterpoise.py < regressions/scf/rhf/counterpoise.jsonl
```

The first command generated the archive. The second reproduces the historical
default settings. The third checks all eight fields at **1e-8 Ha absolute,
zero relative**, including raw interaction. This allows for integral and SCF
roundoff across five total energies while resolving the milli-Hartree effect.
It also checks the negative sign and the interaction identity to 1e-12 Ha.
Reversing the archived BSSE sign must fail.

PySCF `gto/mole.py` retains the basis of a ghost while
`data/elements.py::charge` gives it zero nuclear charge.
Each `scf/hf.py::kernel` starts independently from the core Hamiltonian,
with eight DIIS vectors starting at cycle 1, zero shift and damping, and
no density-change gate or relaxed extra cycle. Both codes check energy
change below 1e-12 Ha and the Frobenius norm of the orthogonalized
commutator below 1e-8. Atomiverse `DensityStage` doubles the occupied
density for RHF. Its `DIISMixer::error_into` transforms the physical
commutator into an orthonormal basis. PySCF `scf/diis.py::get_err_vec_orth`
uses the complete MO coefficients for that transformation. Orthogonal
rotations leave the norm unchanged. The programs can count cycles differently
because Atomiverse measures the residual before diagonalization and PySCF
checks the updated density.



## H2O / def2-TZVP RI-JK — external oracle pins

Case: RHF with RI-JK density fitting over the def2 universal JKFIT
auxiliary basis, double-gated against (1) our own exact-ERI RHF and
(2) the externally pinned PySCF `density_fit()` energy.

### Literature basis

- Robust Coulomb-metric fit (error second order in the fitting
  residual): O. Vahtras, J. Almlöf, M. W. Feyereisen,
  *Chem. Phys. Lett.* **213**, 514 (1993),
  DOI [10.1016/0009-2614(93)89151-7](https://doi.org/10.1016/0009-2614(93)89151-7).
- RI-K and the universal JKFIT auxiliary basis: F. Weigend,
  *Phys. Chem. Chem. Phys.* **4**, 4285 (2002),
  DOI [10.1039/B204199P](https://doi.org/10.1039/B204199P).
- Accuracy of the Coulomb fit / auxiliary basis matching: F. Weigend,
  *Phys. Chem. Chem. Phys.* **8**, 1057 (2006),
  DOI [10.1039/b515623h](https://doi.org/10.1039/b515623h).

### Oracle runs (PySCF 2.14.0, `~/work/.x86_64/bin/python`, 2026-07-21)

Command, verbatim:

```python
import numpy as np
from pyscf import gto, scf, df

mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
            basis='def2-tzvp')  # spherical (PySCF default, cart=False)
mf = scf.RHF(mol); mf.conv_tol = 1e-12
e_exact = mf.kernel()
mfd = scf.RHF(mol).density_fit(auxbasis='def2-universal-jkfit')
mfd.conv_tol = 1e-12
e_df = mfd.kernel()
print('H2O/def2-TZVP  E_exact  = %.12f' % e_exact)
print('H2O/def2-TZVP  E_DF-JK  = %.12f' % e_df)
print('DF - exact = %.3e Ha' % (e_df - e_exact))
```

Output:

```
H2O/def2-TZVP  E_exact  = -76.059004760577
H2O/def2-TZVP  E_DF-JK  = -76.058999347289
DF - exact = 5.413e-06 Ha
```

### Pinned values and gates

| Quantity | Value | Gate |
|---|---|---|
| PySCF exact-ERI RHF | −76.059004760577 Ha | (context only) |
| PySCF DF (`density_fit`, def2-universal-jkfit) | **−76.058999347289 Ha** | our E(RI-JK) within **1e-6 Ha** |
| PySCF fit error (DF − exact) | +5.413e-6 Ha | our \|E(RI-JK) − E(own exact)\| ≤ **5e-5 Ha** |

Gate 1 (≤ 50 μHa vs our own exact-ERI HF) directly tests the
second-order-error claim of the Coulomb-metric robust fit with a
matched auxiliary basis; PySCF's own fit error (5.4 μHa) shows the
expected order of magnitude. Gate 2 (≤ 1e-6 Ha vs the PySCF DF pin)
proves the fit lives in the same *spherical* def2-universal-jkfit
auxiliary span — a Cartesian-span fit would pass gate 1 but drift off
gate 2.

Geometry (Å): O(0, 0, 0.1173), H(0, ±0.7572, −0.4692) — identical to
regressions/scf/h2o_rhf_sto3g.


## C10H22 / STO-3G CFMM-J — reference

### What is under test

Continuous fast multipole method (CFMM) for the HF Coulomb matrix J on
n-decane / STO-3G, with multipole order `cfmm_order = 10` and extent
threshold `cfmm_threshold = 1e-9`. Exchange (K) stays on the exact
Schwarz path.

### Oracle

**In-tree Schwarz-screened direct J** (the vacuum path already pinned by
PySCF on earlier chain links). **PySCF does not ship an FMM/CFMM** for
molecular Coulomb — its default is direct SCF + Schwarz (optional DF).
There is therefore no external FMM numerical oracle; correctness is
defined against our own Direct path.

### Citations

- White, Johnson, Gill, Head-Gordon, *Chem. Phys. Lett.* **230**, 8
  (1994), DOI [10.1016/0009-2614(94)01128-1](https://doi.org/10.1016/0009-2614(94)01128-1)
  — Gaussian extent classification and continuous FMM.
- Greengard & Rokhlin, *J. Comput. Phys.* **73**, 325 (1987) — FMM
  skeleton (tree operators from chain link 20).

### Gates

| Gate | Quantity | Tolerance |
|------|----------|-----------|
| Energy | \|E_CFMM − E_Direct\| | ≤ 1e-7 Ha |
| J matrix (unit test) | max_ij \|J_CFMM − J_direct\| on H2O/STO-3G | ≤ 1e-8 Ha |

The elementwise J hard gate lives in `tests/cpu/scf/internal/test_cfmm_j.cpp`
(out-of-library regressions cannot reach the private J matrix). This
regression pins the **converged total energy** dual gate on C10H22.

### Geometry

All-trans n-decane skeleton (C–C 1.54 Å, C–H 1.09 Å), 32 atoms, cubic
box 80 Å. Coordinates generated in `reg_c10h22_cfmm_j.cpp`.


## Reference — RHF `run(const Frame&)`, H₂/STO-3G and H₂O/STO-3G

**One section, multi-device:** `sto3g_const --device=cpu|cuda|both`
(default `both` when built with CUDA). The `.cpp` is the CUDA-off path.
Public `RHF` + Frame only.

`run(const Frame&)` is the geometry-read-only entry. It runs the same SCF
as `run(Frame&)` — PySCF `scf.hf.kernel`, with the total
`energy_elec` + nuclear repulsion (`energy_tot`) — and writes nothing.
`energy()` holds that total [Hartree]. `kEnergy`, `kEnergyElectronic`,
positions, and `kAtom_f*` keep the caller's values. On CUDA,
`compute_force` stays true and the const entry still does not call
`launch_rhf_forces_sp`.

### Oracle

Offline PySCF 2.14.0, `tools/pyscf_oracle/pin_scf.py`, `conv_tol=1e-12`
(the script default), Cartesian (`cart=True`; STO-3G has no d shell).

```
python tools/pyscf_oracle/pin_scf.py rhf --geom h2 --basis sto-3g
python tools/pyscf_oracle/pin_scf.py rhf --geom water --basis sto-3g
```

| System | Geometry [Å] | E_RHF [Ha] |
| --- | --- | --- |
| H₂ | H (0,0,0), H (0,0,0.74) — preset `h2` | −1.1167593073964255 |
| H₂O | O (0,0,0.1173), H (0, ±0.7572, −0.4692) — preset `water` | −74.96302313846289 |

`oracle: pyscf` 2.14.0 (`pyscf.scf.RHF.kernel` / `e_tot_ha`). Not an
Atomiverse measurement. Printed by PySCF 2.14.0 as `"e_tot_ha": -1.1167593073964255` (H₂) and
`"e_tot_ha": -74.96302313846289` (H₂O), both `"converged": true`.
The H₂ figure matches the `es-cuda-rhf-driver` pin.

### Tolerance

Same energy windows as `h2o_rhf_sto3g_grad` and `es-cuda-rhf-driver`:

| Device | \|E − E_PySCF\| |
| --- | --- |
| cpu | 1e-8 Ha |
| cuda | 1e-6 Ha |

The CUDA leg also requires `last_scf_on_device()` and
`last_force_on_device() == false` on both molecules. Both are STO-3G
l ≤ 1, so a host ERI fill or a force-kernel trip fails the section.

### What is checked

Both systems converge. `energy()` [Hartree] matches the pin. Sentinels
`kEnergy = 42` eV, `kEnergyElectronic = −7` eV, positions, and `kAtom_f*`
are unchanged. Non-convergence, a device-path miss, a mutated Frame, or
an out-of-tolerance energy exits non-zero with `got / want / tol`.

## Orbital g shells and RHF first derivatives

External reference from PySCF 2.15.1 with libcint 6.2.1. Regenerate the
[printed records](rhf_high_l.jsonl) from the repository root with

```sh
python tools/pyscf_oracle/pin_rhf_high_l.py tools/pyscf_oracle/inputs/rhf_high_l.json
```

The first fourteen lines give converged singlet energies (Ha) and gradients
(Ha/Bohr in input atom order). ZnH⁺ uses the first two centers of the
Bohr deck, ZnH₂ all three. Both use all-electron spherical def2-TZVPPD
with the Zn g exponent 3.617. The controls use the water and H₂ coordinates
in pin_scf.py (Å). Records 11–13 use 6-31G* water reflected in z,
rotated by π about (1,2,3), and displaced at one H to break both
axis reflections. Record 14 repeats the asymmetric ZnH₂ calculation
with cart=True (119 AOs versus 101 spherical). The client exercises records 1–14
using `BasisSet::Def2TZVPPDCartesian` for the last record. Like PySCF
`Mole._add_suffix` and `make_loc`, the selection applies to every shell.
Both paths use the same contractions. The Cartesian path retains all
15 g monomials and omits the spherical projection and density back-transform.
The spherical path projects each operator index onto nine real harmonics.
The two spaces give different variational energies.
PySCF scf/hf.py kernel used energy and orbital-gradient tolerances of
1e-12 and 1e-10 with up to 200 cycles. grad/rhf.py grad_elec and grad_nuc supply the gradient.

For matched through-g energy and force benchmarks, use 1e-12 Ha and
1e-11 for the orbital residual with at most 200 cycles. The historical
pin command above retains its original thresholds. Compare the full
orthonormal commutator norm with √2 times PySCF’s occupied–virtual
gradient norm. CUDA additionally requires the AO density change below
1e-12 and rechecks convergence with an unextrapolated Fock matrix.

For orders 33 through 215, the CUDA Jacobi solver requires cooperative
launch. A resident grid divides the O(n²) matrix and eigenvector updates
in each round, using one n² FP64 work matrix in global memory.
Blocks compute the same pivot angles from the old diagonal, then apply
A′ = Jᵀ A J and C′ = C J to disjoint tiles between grid barriers.
Scratch immediately after the work matrix holds one norm partial per block.
The sweep criterion and rotation order are unchanged.

For symmetric exchange densities the dense CPU cache contracts each
eightfold-packed ERI once. For each distinct orientation within pairs
(ab) and (cd), accumulate T(ac) += (ab|cd) P(bd), with half weight
when the packed pairs coincide. Pair interchange then gives K = T + Tᵀ,
including both diagonal contributions. Contiguous d batches share the
ERI load with the Coulomb contraction. Work remains O(n⁴) with O(n²)
scratch per worker. The SIMD sums change rounding order and use the
same energy and gradient bounds as the scalar replay.

The CPU accumulates the RHF half-trace in extended precision before
rounding the electronic energy. For ragged shells the device uses
X = U diag(s⁻¹ᐟ²) for S = U diag(s) Uᵀ, omitting the final orthogonal
rotation of the symmetric orthogonalizer. This keeps the most diffuse
direction in its own column. The tiled J/K contraction carries product
and sum roundoff into XᵀFX. After diagonalization a first-order rotation
δCᵢ = Σₐ Cₐ (Cₐᵀ H Cᵢ)/(εᵢ − εₐ) removes small residuals between
occupied i and virtual a in the orthonormal eigensystem of H. Terms
with a zero gap or a rotation of magnitude at least 1e-7 are omitted.
The correction costs O(n² nocc) and reuses density-stage buffers.
The back-transform and physical convergence checks are unchanged.

The CPU gradient assigns both symmetric entries of each one-electron AO
pair to one worker. For attraction to nucleus C, translation gives
∂C V = −(∂A V + ∂B V). At each quadrature root,
`CoreDerivatives::cartesian_pair` computes both basis derivatives and
accumulates their negative sum for C. The gradient adds contributions
that belong to the same atom. Overlap and kinetic derivatives vanish
when both basis centers move together.

For a quartet on one atom the total derivative is zero. With three
shells on one atom and one on another, evaluate only the lone shell
derivative and subtract it from the other atom. Other quartets share
one Rys grid for three derivatives. For B Cartesian tuples the bare
derivative workspace per worker holds at most 9B doubles, reused across
quartets, or 3B for the lone shell. The density and exchange weights
are unchanged.

For native CPU two-electron gradients, the Schwarz cutoff for shell
pairs dropped from 1e-10 to 1e-15 and the quartet cutoff dropped from
1e-13 to 1e-15. The Schwarz bound on an integral does not bound its
nuclear derivative.

For H₂ at 16 Bohr in STO-3G, the old pair cutoff rejected AB because
its Schwarz factor is about 5.52706e-11. With a maximum absolute density
matrix element of 1, the quartet `(AA|AB)` would have passed the old
quartet cutoff because the product of the AA and AB factors is about
4.86446e-11. Both screens now retain the contribution. PySCF 2.15.1
gives a derivative of −2.804598407587943e-11 Ha/Bohr with respect to
the z coordinate of B.

The standalone [client](rhf_high_l.cpp) links atomiverse with HF enabled.
It requires convergence at 1e-12, checks both RHF run overloads and forces,
and converts Frame eV and eV/Å to Ha and negative Ha/Bohr. Absolute limits
are 1e-8 Ha and 1e-6 Ha/Bohr for each component including symmetry zeros.
Each summed gradient component must be within 1e-8 Ha/Bohr of zero.
For records 1–14 at a CPU orbital residual tolerance of 1e-11, the 42 energies
and 120 gradient components differed from a fresh PySCF 2.15.1 replay by
at most 1.01e-11 Ha and 1.57e-11 Ha/Bohr. The Cartesian ZnH₂ energy was
−1778.9298186081824 Ha against the archived −1778.929818608181 Ha. The displaced geometry has a resolved x response
on all three centers.

The original `rhf.def2tzvppd.cartesian.forces` benchmark requested a CPU orbital
tolerance of 1e-10. At that residual the Zn z force was
0.000144658663569608 Ha/Bohr versus 0.000144658662800001 on CUDA.
The energy is stationary in the orbitals, but its nuclear derivative can
still change to first order in the orbital error. For Cartesian g RHF
forces the CPU therefore also requires the 1e-11 orbital residual used
in the replay above. The tighter solve gave 0.000144658662834640 Ha/Bohr
for the same component. The energy and force acceptance limits are unchanged.

For isolated RHF, a Cartesian reflection through p = (min x + max x)/2
must map every nucleus to one with the same charge at (2p−x, y, z),
and likewise for the other axes. At a fixed site x = p the reflected
normal force is −Fₓ, so averaging with the reflection gives exactly zero.
Both backends check the geometry in both directions without a distance
tolerance. Only fixed-site normal components within 64 FP64 epsilons
of zero in atomic units are projected, to retain resolved forces from
symmetry-broken electronic states. This costs O(N²) worst case and O(1)
scratch per axis. CUDA checks the three axes concurrently on the device
before publishing the forces. The FP64 comparison uses
|F_cuda − F_cpu| ≤ 1e-9 |F_cpu|, including when F_cpu is exactly zero.

For the same 14 records, CUDA RHF differed from PySCF 2.15.1 by at most
1.07e-11 Ha and 1.58e-11 Ha/Bohr. Across both run overloads and the force
calls, the largest relative CPU–CUDA differences were 2.81e-15 for the
42 energies and 4.85e-11 for the 84 nonzero gradient components. All 36
zero components matched exactly. This comparison covers all-electron
molecules through g. The dense CUDA path requires the fourth power of
the Cartesian AO count to fit a signed 32-bit index and excludes ECPs.
This limits the dense calculation to 215 Cartesian AOs before memory
constraints. For P shell pairs, Q unique quartets and A atoms, each
derivative axis holds S = 3PA + 4Q contributions. The segmented reduction
uses offsets within one axis. Addressing slot i on axis d uses dS + i
in pointer-sized arithmetic. For 215 one-function shells on distinct atoms,
S = 1,093,360,140 and the final index is 3,280,080,419. The indexing test
checks this boundary without allocating the tensor.

For the CUDA quartet gradient, each Cartesian axis first combines the
bra and ket Hermite coefficients as C(t) = Σᵢ₊ⱼ₌ₜ E_ab(i) (−1)ʲ E_cd(j).
For example, the x derivative contracts R(t,u,v) with C_y(u) C_z(v)
once per t, including one extra x order. Each center then contracts this
projection with its x coefficients, replacing the differentiated pair's
E by 2α E(raised) − l E(lowered) at the original exponent and normalization.
The ket sign always follows the ket index. The three projections take
O((L+1)³) work and O(L+1) thread storage for total degree L. They reuse
the same Coulomb recurrence and avoid repeating the six-index sum for
each shifted power.

Remaining records give gto.cart2sph(normalized="sp"), shell descriptors,
libcint contraction coefficients, and the first, middle and last AO tuples of
Mole.intor_by_shell blocks in Cartesian and spherical order. Shell IDs
are zero-based. The middle tuple uses floor(n/2) on each AO axis.
There are six shells per center (s,p,d,f,g, single-primitive g). The
Cartesian checks use the printed radial coefficients or gto_norm for the
single primitive. The molecular path normalizes Cartesian components
before applying the correspondingly scaled transform. Coefficients are
checked to 1e-12. The ip operators differentiate the electron, so the
basis-center derivative has opposite sign. For a nucleus of charge Z the
moving operator contributes −Z times iprinv plus its transpose.

The Rys recurrence follows libcint g2e.c CINTg0_2e_2d and angular transfers.
For order L, N = floor(L/2)+1 roots integrate Boys moments through 2N−1.
Orders 16 and 17 both use nine roots. Multiplying both Miller seeds by
the same factor preserves the recurrence ratios and cancels in F₀
normalization, avoiding loss of range near zero. For each primitive
quartet, contraction over a Cartesian block of B entries costs O(NB)
after the axis recurrences. Differentiation uses 2αG(i+1)−iG(i−1)
with the original normalization. Shell-local transforms and the dual
density contraction avoid a molecular derivative ERI tensor.

### CUDA shell tiles

Compile the same client as CUDA C++20 to exercise `cuda::scf::RHF`.
Both builds use the same deck, charge, 1e-12 SCF tolerance and checks.
The CPU client additionally sets the orbital residual tolerance to 1e-11
to resolve small force components for comparison with the device solver.
The CUDA force call must also report device SCF and device forces.

For a primitive pair with sum exponent p and product center P, the
McMurchie–Davidson expansion starts at E₀ = 1 with the pair exponential
factored out. Raising a power on A gives
E′ₜ = (P−A) Eₜ + Eₜ₋₁/(2p) + (t+1) Eₜ₊₁ along that axis.
Overlap uses the product of the three zero-order coefficients times
(π/p)^(3/2). The kinetic operator applies −½ times the Laplacian on B.

For Coulomb integrals, ρ = pq/(p+q) and Rⁿ₀₀₀ = (−2ρ)ⁿ Fₙ(ρ|P−Q|²).
Rⁿₜ₊₁,ᵤ,ᵥ = t Rⁿ⁺¹ₜ₋₁,ᵤ,ᵥ + (P−Q)ₓ Rⁿ⁺¹ₜ,ᵤ,ᵥ and likewise for y and z.
Attraction sets ρ = p and Q to the nucleus. Contracting the pair expansions
against R⁰ at the summed Hermite indices gives the original Gaussian
integral because derivatives with respect to Q supply the ket parity
(−1)^(τ+ν+φ). The simplex recurrence takes O(L⁴) work and two O(L³)
layers per active block. With B Cartesian AO tuples and H₁ and H₂ Hermite
terms per pair, the direct sum costs O(B H₁ H₂) per primitive quartet.

CUDA decodes the lower triangle of shell pairs and the lower triangle
of pair pairs. A radix sort groups equal contraction shapes. At total
degree up to three, at most 27 Cartesian tuples share a warp. Larger
products use blocks of 128 lanes. A prefix sum maps each block to a
Cartesian slice and up to 16 primitive quartets. Each slice shares the
Boys recurrence and pair expansions. With ket primitives varying fastest,
a batch computes the bra expansion once per distinct bra pair, including
the first partial ket range. Only differentiated centers need an extra
angular row. Translation invariance supplies the fourth derivative.
Primitive batches accumulate into
the canonical Cartesian tile with FP64 atomics. For pair sizes pᵢ,
the packed buffer takes ((Σpᵢ)² + Σpᵢ²)/2 doubles and shares storage
with the derivative slots. When a differentiated center coincides with
the fourth, its contribution and the translation correction cancel.

The ragged Fock kernel partitions the density into two-column tiles.
Each tile accumulates Pₖₗ [(ij|kl) − (ik|jl)/2] with compensation.
A parallel TwoSum reduction carries the low part through core addition
and the orthogonal basis change. The O(n⁴) contraction uses O(n³)
partial storage shared with the basis transform.

Each canonical quartet transforms one shell index at a time before
scattering distinct shell permutations. Gradients use C P Cᵀ and C W Cᵀ
once per solve. The exchange weight averages both ket orders. The first
three center derivatives use the original primitive coefficients, and
translation invariance supplies the fourth. A common-center quartet
contributes zero. The moving nuclear operator similarly cancels the sum
of its two basis derivatives. Fixed slots per atom and axis allow
segmented reduction before adding nuclear repulsion and converting the
negative gradient to eV/Å. This path evaluates derivatives without
screening or storing a molecular derivative tensor.

For ragged bases, the Fock kernel carries a compensation term across
the density contraction to retain small contributions from diffuse AOs.
When adding the core Hamiltonian, TwoSum retains the low part of the
sum. Both products in F′ = Xᵀ F X carry forward the multiplication and
addition errors, since the two factors of X can amplify a small AO error.
With Xᵀ S X = I and P = X P′ Xᵀ, the orthonormal commutator
F′ P′ − P′ F′ equals Xᵀ(F P S − S P F)X. Mixing F′ directly leaves
the physical AO F(P) intact for Tr[P(h + F(P))]/2 before the density
update. One Newton polar step U ← U(3I − UᵀU)/2 on the eigensolver
output reduces first-order loss of orthogonality to second order before
forming P′ = 2 Uocc Uoccᵀ. This avoids multiplying norm errors by deep
core energies. These matrix operations cost O(n³) for n AOs and reuse
O(n²) setup buffers alongside the O(n⁴) dense J/K contraction.

Before the bordered CDIIS solve, a nonzero Gram matrix B is divided by
its trace. This scales the objective cᵀBc by a positive constant and
leaves the constraint Σcᵢ = 1 unchanged. It prevents uniformly small
residuals from triggering the absolute singular-pivot guard. Forming
the scale and applying it cost O(m²) for m history vectors.

## Real RHF stability from PySCF 2.15.1 operators

Run from the repository root with the oracle and public Python environments
respectively. The pin script contains all hydrogen coordinates in Å. The
JSON Lines file records the raw Davidson roots, normalized spectra, residuals,
lowest eigenspaces, overlap, canonical orbitals and PySCF alpha seeds.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B tools/pyscf_oracle/pin_rhf_stability.py --output regressions/scf/rhf/rhf_stability_pyscf.jsonl
python -B regressions/scf/rhf/check_stability.py
```

PySCF 2.15.1, Cartesian basis, symmetry disabled, core guess, RHF energy
tolerance 1e-12 Ha, gradient tolerance 1e-8, one Davidson root at 1e-12.

| System | Basis | Singlet (Ha) | Triplet (Ha) |
| --- | --- | ---: | ---: |
| H₂ 0.735 Å | STO-3G | 1.13517704074235 | 0.41145224160543 |
| H₂ 1.5 Å | STO-3G | 0.70889658137357 | −0.20924716286524 |
| H₂ 1.5 Å | 6-31G | 0.46850356815582 | −0.11593538857710 |
| H₄ asymmetric | STO-3G | 0.47644925818662 | −0.24026085332236 |
| H₄ rectangle | STO-3G | 0.21184086859728 | −0.29907870835569 |

The pin observes the three calls to `lib.davidson` in
`scf/stability.py:rhf_stability`. Each minimum is certified by diagonalizing
columns of that native operator. The real-to-complex check is recorded
separately. `soscf/newton_ah.py:gen_g_hop_rhf` and `rhf_internal` each
multiply by two. Dividing the singlet by four recovers the $A+B$ convention,
checked against `tdscf/rhf.py:get_ab`. The RHF-to-UHF triplet requires no
rescaling. Require absolute errors at most 1e-6 Ha and exact flags outside
both zero guards. PySCF uses −1e-5 on raw roots and Atomiverse uses −1e-8 Ha
on normalized roots.

The replay checks $C'^T S C'=I$ and the stable occupied space within 1e-7.
For an unstable seed, form $Y=C^T S C'_{occ}$ and take the SVD of
$Y_v Y_o^{-1}$. Replacing the singular values by their arctangents recovers
the rotation tangent independently of the occupied gauge. Its normalized
component outside the lowest PySCF triplet eigenspace must have norm at most
1e-5. Orthogonal directions must fail wherever the complement is nonempty.

### Large rotation spaces

Above 512 rotations the analysis uses the AO response of PySCF
`scf/_response_functions.py:_gen_rhf_response` and
`scf/stability.py:_gen_hop_rhf_external`. For trial $X_{ai}$ set
$D=C_v X C_o^T$ and $P=D+D^T$. The product is
$\Delta_{ai}X_{ai}+[C_v^T(2J(P)-K(P))C_o]_{ai}$ for a singlet.
Omit $J$ for the triplet. The two density terms yield the two exchange
permutations and four times the Coulomb integral in the singlet.
Each product costs at most $O(N^4)$ for exact J/K and $O(N^3)$ for
projections. The solver reuses the RHF integral cache when available and
keeps an 80-vector Davidson space with cached products. It retains the
lowest quarter of the Ritz space on restart to separate clustered roots.
A deterministic inverse-gap seed breaks ties across symmetry sectors.

The `rhf_stability` benchmark measures fresh RHF and both real channels.
The component calls in `benchmarks/scf/bench_rhf_stability.py` isolate the
analysis on the converged reference. The 16-water chain has 112 AOs and
2,560 rotations. The performance tier extends it to 32 waters, 224 AOs and
10,240 rotations at the same 4 Å spacing. The PySCF participant uses the native one-root Davidson
solver with an expanded subspace and checks normalized residuals at 1e-7 Ha.

## RHF history size and activation cycle

Use the neutral singlet `water` geometry in `benchmarks/systems/hf.json`
(O at 0, 0, 0.1173 Å and H at 0, ±0.7572, −0.4692 Å), spherical def2-SVP,
exact J/K, core guess, zero damping and level shift. Run from the repository
root with PySCF 2.15.1 and one thread.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/pyscf_oracle/pin_rhf_diis.py --system water --basis def2-SVP \
  --guess hcore --spaces 2 8 --starts 1 4 --conv-tol 1e-12 \
  --conv-tol-grad 1e-8 --max-cycle 200 --trajectory
```

The complete printed records are in `rhf_diis_pyscf.jsonl`. PySCF
`scf/hf.py:get_fock` activates `scf/diis.py:CDIIS.update` at the selected
cycle. `lib/diis.py:DIIS.extrapolate` solves the constrained residual
minimization. The callback in `scf/hf.py:kernel` observes the updated
density. The final energy includes PySCF's extra check (`conv_check=True`).

| Space | Start | PySCF cycles | PySCF energy (Ha) | RHF energy (Ha) | Largest principal-angle sine |
|---|---|---|---|---|---|
| 2 | 1 | 21 | -75.96098398708 | -75.96098398708010 | 0 |
| 2 | 4 | 22 | -75.96098398708003 | -75.96098398708007 | 1.49e-8 |
| 8 | 1 | 13 | -75.96098398708003 | -75.96098398708007 | 2.11e-8 |
| 8 | 4 | 15 | -75.96098398708003 | -75.96098398708010 | 0 |

Compile `rhf_diis.cpp` as a C++20 client linked to the HF-enabled
`atomiverse` target. With the matching Python extension installed, run
`./rhf_diis | python regressions/scf/rhf/check_diis.py`. Each grid point starts
from a fresh RHF method. The checker requires the same occupations
(five doubly occupied orbitals) and convergence within 200 cycles. Both
use normalized spherical AOs in the printed label order, with p functions
x, y, z and d functions xy, yz, z², xz, x²−y² (see
`src/cpu/scf/internal/cart2sph.cpp`). Check orthonormality in the pinned
overlap S to 1e-10. The smallest singular value of C_ATV,occᵀ S C_PySCF,occ
is the cosine of the largest principal angle. Require its sine ≤ 1e-6
independently of orbital signs and occupied rotations.

Every total must agree within 1e-8 Ha. The energy at budget 1 is the
initial density energy (−68.93305086811662 Ha). At budget k the method
evaluates the input density, corresponding to PySCF callback k−2.
Require exactly k iterations and no convergence at k = 1, 4, 5 and 8.
At k = 4 the starts separate by 2.417 Ha. Depth 2 first evicts a pair
at k = 5 for start 1 (0.001915 Ha separation) and k = 8 for start 4
(0.00002834 Ha separation). Each exceeds ten times the energy bound.
Restoring the stale stage reset makes both changed-control cases in
`test_rhf_run_refreshes_diis_controls` fail.

### Direct RHF with CDIIS

For a larger replay, use `water_chain16` from `benchmarks/systems/hf.json`
with the same spherical def2-SVP settings, depth 8, start 1 and 4000 MB
per solver. The 48 atoms give 384 spherical AOs and 400 Cartesian AOs.
Compare converged totals within 1e-8 Ha. PySCF uses
`scf/hf.py:get_veff` and the direct contraction in `lib/vhf/nr_direct.c`.
The public adapters in `benchmarks/scf/hf.py` use fresh methods per call.

When the full eightfold tensor exceeds the budget, ExactJK still contracts
density differences. It retains Cartesian integrals for the largest prefix
of Schwarz-ranked shell pairs that fits the remaining allowance. For pair
widths $w_i$ (products of Cartesian shell sizes), the triangle holds
$\sum_i w_i \sum_{j\le i}w_j$ doubles and one ready byte per quartet.
Grouping the prefix by tile preserves this size. Each quartet has a single
task and orientation for the lifetime of the geometry. Every step screens
the current density before consulting the stored value. A miss evaluates
the same integral, including range separation when requested. Preparing
a new geometry or operator releases all rows. A zero budget streams all
integrals.

With $C$ the Cartesian-to-spherical transform, the input is $C P C^T$
and each output is $C^T M C$ for $M$ equal to Cartesian J or K. Two
column-major products skip exact zeros in the shell-local map, taking
$O((n_{cart}+n_{sph})\,\mathrm{nnz}(C))$ work and quadratic scratch. Reusing integrals saves their evaluation cost on subsequent
steps without changing the contraction or its worst-case quartic work.

## RHF virtual level shift

Reproduce the external records with PySCF 2.15.1 from the repository root.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B tools/pyscf_oracle/pin_rhf_level_shift.py > regressions/scf/rhf/rhf_level_shift_pyscf.jsonl
python -m pytest python/tests/test_hf_bindings.py -k level_shift
```

Each JSON line gives source hashes, geometry in Å, charge, spin, Cartesian
basis, controls, AO matrices, energy in Ha and cycle count. Lines 1–3 are
HeH⁺/STO-3G, 4–6 water/STO-3G and 7–9 water/6-31G, each in order of
0, 0.5 and 2 Ha shift. All start with a fresh one-electron density, zero
damping, CDIIS space 8 starting at cycle 1, no SOSCF, 200 cycles maximum,
energy threshold 1e-12 Ha and gradient setting 1e-8.

PySCF `scf/hf.py` (`get_fock`, `level_shift`, `kernel`) supplies both the
physical $F=H+J[P]-K[P]/2$ and the shifted operator. After mixing, RHF
adds $\lambda(S-(S(P/2))S)$ for $|\lambda|>10^{-4}$ Ha. Two dense
products cost $O(n^3)$ with $O(n^2)$ reusable storage. For an occupied
projector the correction annihilates occupied vectors. Exact displacement
of virtual eigenvalues requires an invariant occupied space. The HeH⁺
core guess is nonstationary. `MixStage.LaunchMatchesRestrictedPyScfCoreGuessUpdate`
checks every entry of both Fock channels and the physical AO error from
`scf.diis.get_err_vec` to 1e-10 Ha. The independent spectral and threshold
checks live in `tests/cpu/scf/internal/test_level_shift.cpp`.

The PySCF cycle-zero callback records the updated density and its physical
energy. Atomiverse evaluates the input density first, so the corresponding
public result uses two iterations. On water/6-31G the printed first energies
are −70.82779716915411, −73.53958112325125 and −74.98557329804144 Ha.
All three converge to −75.983974472722 Ha. The Python checks require
absolute agreement within 1e-8 Ha for both water bases at both stages,
converged energy spread below 1e-9 Ha, and rejection of the zero-shift
update against the 2 Ha pin. The live `rhf_level_shift` benchmark uses
the same energy tolerance and includes chains of 16 and 32 waters.

## Eight-slot CDIIS on displaced water chains

Run the energy benchmark from the repository root with the dependencies in
[the SCF benchmark guide](../../../benchmarks/scf/README.md).

```sh
python -m benchmarks.scf.bench_rhf_cdiis_chain --tier acceptance --threads 8 \
  --no-snapshot --out build/rhf-chain
```

To reproduce just the original failure, add `--system water_chain8_11_plus`.
This moves atom 3 along z by +0.0001 Bohr (zero-based indices). The
`benchmarks.scf.hf.atv_adapter` call constructs a fresh `scf.RHF`, calls
`run(frame)` and reads the total in Ha. The acceptance set moves each of
the 72 Cartesian coordinates of eight waters by ±0.0001 Bohr separately.
The intact eight- and twelve-water chains use the first 24 and 36 atoms
of `water_chain16` in `benchmarks/systems/hf.json`, with parallel monomers
4 Å apart as in `benchmarks/perf/scf/water_chain.h`. The sixteen-water
chain is also available under `--tier performance`.

Each neutral singlet uses Cartesian STO-3G, MINAO, eight history slots,
start cycle 1, zero damping and level shift, at most 200 cycles and an
energy threshold of 1e-12 Ha. The gradient threshold is 1e-10, with a
second twelve-water run at 1e-12. Atomiverse checks the Frobenius norm of
the CDIIS error and PySCF checks the orbital gradient norm. Neither adds a
density threshold. Require convergence, finite totals and absolute errors
at most 1e-8 Ha. The largest difference across 147 comparisons was
2.28e-12 Ha or less. The six-slot MP2 Hessian deck is unchanged.

### Reference and numerical recovery

Regenerate `rhf_cdiis_chain_pyscf.jsonl` with PySCF 2.15.1. The archived
runs used separate processes and OpenBLAS Haswell dispatch on x86-64.
SciPy 1.18.1 can itself raise an internal LAPACK error in PySCF's
`lib/diis.py:DIIS.extrapolate` on these histories.
The live benchmark and the pin command without options use SciPy's
`eigh(driver="evd")` for that module's symmetric DIIS solve only.
PySCF still constructs the matrix, selects the modes and mixes the
Fock matrices. To reproduce the archived driver selection, pass
`--driver default` to both pin commands below. This leaves PySCF's solver
unchanged. Each new record includes `pyscf_diis_driver` (`default` or
`evd`). The original records omit this field and used the default driver.
A failed or incomplete run supplies no reference for its row. Check for
146 records and one strict record before combining them.

```sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export OPENBLAS_CORETYPE=Haswell
python -B -m tools.pyscf_oracle.pin_rhf_cdiis_chain --row rhf.sto3g.cdiis.chain > normal.jsonl
python -B -m tools.pyscf_oracle.pin_rhf_cdiis_chain --row rhf.sto3g.cdiis.chain.strict > strict.jsonl
wc -l normal.jsonl strict.jsonl
cat normal.jsonl strict.jsonl > rhf_cdiis_chain_pyscf.jsonl
```

PySCF's `scf/hf.py:get_fock` uses `scf/diis.py:CDIIS.update` to minimize
the squared norm of the mixed residual. For the residual Gram matrix B,
solve H x = e₀ with H = [[0, 1ᵀ], [1, B]]. On the displaced geometry,
OpenBLAS 0.3.26 DSYEVR reported INFO=1 with nine finite eigenpairs.
The unit test in `tests/cpu/linalg/internal/test_diis_mixer.cpp` preserves
that matrix and checks the spectrum against SciPy `eigh(driver="evd")`.

On numerical failure, missing modes or nonfinite eigenpairs, repeat the
symmetric eigensolve on the original H using DSYEVD. This costs O(m³)
for history depth m only on recovery. If any |λ| < 1e-14, use
x = Σ q (qᵀ e₀) / λ over eigenpairs with |λ| > 1e-14, retaining each sign.
Otherwise solve the original system directly. Drop the multiplier x₀ and
mix the stored Fock matrices in physical slot order without rescaling.
