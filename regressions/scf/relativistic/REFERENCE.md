# scf/relativistic

The C++ cases are archived. The Python replay below uses the public RHF binding.

## Contracted spin-free X2C-1e through Python

PySCF 2.15.1, one thread for OpenMP and BLAS. Run from the repository root.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B tools/pyscf_oracle/pin_scf.py rhf --geom h2 --basis sto-3g --grad --x2c --conv-tol 1e-12
python -B tools/pyscf_oracle/pin_scf.py rhf --geom water --basis 6-31g --grad --x2c --conv-tol 1e-12
python -B tools/pyscf_oracle/pin_scf.py rhf --geom hcl --basis 6-31g --grad --x2c --conv-tol 1e-12
python -B tools/pyscf_oracle/pin_scf.py rhf --geom ar --basis def2-tzvp --x2c --conv-tol 1e-12
python -B tools/pyscf_oracle/pin_scf.py rhf --geom ar --basis def2-tzvp --conv-tol 1e-12
```

The output records below preserve the printed numbers. The reference uses
`pyscf.x2c.sfx2c1e.SpinFreeX2CHelper.get_hcore` with `xuncontract=False`
and `pyscf.x2c.sfx2c1e_grad.hcore_grad_generator` for molecular gradients.

```jsonl
{"basis": "sto-3g", "cart": true, "charge": 0, "conv_tol": 1e-12, "converged": true, "e_tot_ha": -1.1167713747002184, "geom": "h2", "grad_ha_bohr": [[0.0, 0.0, -0.02767894667735915], [0.0, 0.0, 0.027678946677359373]], "method": "rhf", "nao": 2, "natm": 2, "ok": true, "pyscf": "2.15.1", "spin": 0, "x2c": "sfx2c1e", "xuncontract": false}
{"basis": "6-31g", "cart": true, "charge": 0, "conv_tol": 1e-12, "converged": true, "e_tot_ha": -76.03879282912834, "geom": "water", "grad_ha_bohr": [[3.701257371348941e-11, 4.68743533571514e-13, 0.023721215116473182], [-1.473487162735232e-11, -0.0042798850267580235, -0.011860607558573433], [-2.227770208613821e-11, 0.00427988502629173, -0.011860607557894642]], "method": "rhf", "nao": 13, "natm": 3, "ok": true, "pyscf": "2.15.1", "spin": 0, "x2c": "sfx2c1e", "xuncontract": false}
{"basis": "def2-tzvp", "cart": false, "charge": 0, "conv_tol": 1e-12, "converged": true, "e_tot_ha": -528.6442231685222, "geom": "ar", "method": "rhf", "nao": 37, "natm": 1, "ok": true, "pyscf": "2.15.1", "spin": 0, "x2c": "sfx2c1e", "xuncontract": false}
{"basis": "def2-tzvp", "cart": false, "charge": 0, "conv_tol": 1e-12, "converged": true, "e_tot_ha": -526.8027603325268, "geom": "ar", "method": "rhf", "nao": 37, "natm": 1, "ok": true, "pyscf": "2.15.1", "spin": 0}
{"basis": "6-31g", "cart": true, "charge": 0, "conv_tol": 1e-12, "converged": true, "e_tot_ha": -461.4926543849191, "geom": "hcl", "grad_ha_bohr": [[1.4870062101246228e-12, 7.255047067199854e-13, -0.02849891558793427], [-1.4870062101246648e-12, -7.255047067200613e-13, 0.028498915587933382]], "method": "rhf", "nao": 15, "natm": 2, "ok": true, "pyscf": "2.15.1", "spin": 0, "x2c": "sfx2c1e", "xuncontract": false}
```

Run this block from the repository root with the HF extension, benchmark
dependencies and PySCF installed. The adapters check Frame energy and
force writeback. They convert eV/Å to Ha/Bohr by multiplying by
`BOHR_IN_ANGSTROM / HARTREE_IN_EV`. Negate forces to compare gradients.
The energy tolerance is 1e-8 Ha for both calls. Each gradient component
must agree within 1e-6 Ha/Bohr and each net component must be below
1e-8 Ha/Bohr. Turning X2C off must fail both HCl tolerances.

```python
import json
from pathlib import Path

import numpy as np
import pyscf

from benchmarks.scf import hf
from benchmarks.scf.bench_x2c import SPEC

archive = Path("regressions/scf/relativistic/REFERENCE.md").read_text()
records = archive.split("```jsonl", 1)[1].split("```", 1)[0]
pins = {(p["geom"], "x2c" in p): p for p in map(json.loads, records.strip().splitlines())}
for row in SPEC.rows:
    for system in row.systems:
        if system.id == "water_chain16":
            continue  # Timed separately against the live reference.
        pin = pins[system.id, True]
        outputs = []
        for adapter, participant in zip((hf.atv_adapter, hf.pyscf_adapter), row.participants):
            result = adapter(row, system, participant, threads=1)()
            settings = result["metadata"]["resolved_settings"]
            assert settings["converged"] and settings["x2c"] and not settings["xuncontract"]
            obs = result["observables"]
            outputs.append(obs)
            print(pyscf.__version__, participant.id, system.id, row.task, obs)
            assert abs(obs["energy_hartree"] - pin["e_tot_ha"]) <= 1e-8
            if row.task == "forces":
                grad = -np.asarray(obs["forces_hartree_per_bohr"])
                assert abs(grad).max() > 1e-3 and abs(grad.sum(axis=0)).max() < 1e-8
                np.testing.assert_allclose(grad, pin["grad_ha_bohr"], atol=1e-6, rtol=0)
        for check in row.checks:
            np.testing.assert_allclose(outputs[0][check.observable], outputs[1][check.observable],
                                       atol=check.atol, rtol=0)
        if system.id == "ar" or (system.id == "hcl" and row.task == "forces"):
            nr = row.model_copy(update={"model": {**row.model, "x2c": False}})
            control = hf.atv_adapter(nr, system, row.participants[0], threads=1)()["observables"]
            print("Nonrelativistic control", system.id, control)
            if system.id == "ar":
                e_nr = pins["ar", False]["e_tot_ha"]
                assert abs(control["energy_hartree"] - e_nr) <= 1e-8
                shift = outputs[0]["energy_hartree"] - control["energy_hartree"]
                assert shift < 0 and abs(shift / (pin["e_tot_ha"] - e_nr) - 1) < 0.05
            else:
                assert abs(control["energy_hartree"] - pin["e_tot_ha"]) > 1e-8
                assert abs(np.asarray(control["forces_hartree_per_bohr"]) + pin["grad_ha_bohr"]).max() > 1e-6
```


### Contracted response

In PySCF's `sfx2c1e_grad._gen_first_order_quantities`, the electronic
eigenvectors respond to both branches of the modified Dirac spectrum.
For $X C_L^+ = C_S^+$, any within-branch response $C^+ A$ cancels
from $dC_S-X dC_L$, even at electronic degeneracies. We therefore solve

$$
dX C_L^+ = (C_S^- - X C_L^-) B,\qquad
B_{pi}=\frac{(C_p^-)^T(dH-\epsilon_i^+ dM) C_i^+}
{\epsilon_i^+-\epsilon_p^-}.
$$

The same $10^{-7}$ Ha gap cutoff applies. The coupling and gaps are
shared across independent Cartesian derivatives. Each derivative costs
$O(n^3)$ for $n$ orbitals and uses $O(n^2)$ scratch per worker.
The energy calculation also uses cubic matrix products for both
overlap projections, retaining the $10^{-14}$ eigenvalue cutoff.

### Nuclear integrals for the contracted gradient

The CPU implementation uses the Rys recurrence from libcint v6.2.0
`src/g1e.c` (`CINTg1e_nuc`, `CINTnabla1i_1e`, `CINTnabla1j_1e`).
For a primitive pair and nucleus, let $g_t$ be the one-dimensional
moment on axis $t$ at a quadrature root, including the root weight and
prefactor on the z axis only. With spatial derivatives $D_i,D_j$ on
the two Gaussians, that root contributes

$$
V = \prod_t g_t,\qquad
W = \sum_t (D_i D_j g_t) \prod_{s\ne t} g_s .
$$

A displacement of centre A applies $-D_i$ on the displaced axis.
On a matching term in $W$ this gives $-D_i^2 D_j g_t$, and on each
transverse term it differentiates the plain moment. Centre B uses
$-D_j$. Translation invariance gives $d_C=-(d_A+d_B)$ before contraction.
This evaluates the same shifted Gaussians as the derivative expansion
with one table per root for all directions. For total polynomial degree
$L$ (the sum of shell momenta plus 1 for $dV$, 2 for $W$, or 3 for $dW$),
$\lfloor L/2\rfloor+1$ roots integrate every required moment. Table
construction costs $O(L^2)$ per root with $O(L^2)$ scratch.

## Ar / def2-TZVP RHF x2c-1e

### System

- Atom: Ar (Z = 18) at the origin
- Basis: def2-TZVP (spherical, all-electron; Z ≤ 18 covered)
- Method: RHF, closed shell (18 electrons)

### Oracle

PySCF 2.14.0, contracted AO basis (`xuncontract=False` — **required**;
PySCF's default `xuncontract=True` path is out of scope):

```python
from pyscf import gto, scf
mol = gto.M(atom='Ar 0 0 0', basis='def2-TZVP', verbose=0)
e_nr = scf.RHF(mol).run(conv_tol=1e-12).e_tot
mf = scf.RHF(mol).x2c1e()
mf.with_x2c.xuncontract = False
e_x2c = mf.run(conv_tol=1e-12).e_tot
```

| Quantity | Value [Ha] |
|---|---|
| E_nonrel | −526.8027603325265 |
| E_x2c    | −528.6442231685685 |
| Δ = E_x2c − E_nonrel | −1.8414628360419556 |

### Acceptance

- `|E_x2c − pin| ≤ 1e-5 Ha`
- `E_x2c − E_nonrel < 0` and `|Δ|` within 5% of the pinned PySCF difference

### Literature

- Kutzelnigg, Liu, *J. Chem. Phys.* **123**, 241102 (2005), DOI 10.1063/1.2137315
- Peng, Reiher, *Theor. Chem. Acc.* **131**, 1081 (2012), DOI 10.1007/s00214-011-1081-y


## HCl / 6-31G RHF x2c-1e analytic gradient

Geometry (Å): Cl at the origin, H at (0, 0, 1.35) — stretched past the
equilibrium bond so the force is nonzero.

Oracle (PySCF 2.14.0), from the offline tool:

```
python tools/pyscf_oracle/pin_scf.py rhf --geom hcl --basis 6-31g --grad --x2c --conv-tol 1e-12
```

That is `scf.RHF(mol).x2c1e()` with `with_x2c.xuncontract = False` and
`nuc_grad_method().kernel()` (`pyscf.x2c.sfx2c1e_grad.hcore_grad_generator`).
Cartesian 6-31G (`cart=True`).

| Quantity | Pin |
| --- | --- |
| E_x2c | −461.49265438490323 Ha |
| g(Cl)_z | −0.028498915583206497 Ha/Bohr |
| g(H)_z | +0.028498915583214046 Ha/Bohr |

Transverse components are numerical noise (~1e-12) because the molecule
lies on z. The x2c shift of g_z relative to the non-relativistic gradient
is about 3.5e-4 Ha/Bohr, so a non-relativistic force fails the gate.

Acceptance: |E − pin| ≤ 1e-6 Ha; element-wise |g − pin| ≤ 1e-6 Ha/Bohr;
|Σ_A g_A| ≤ 1e-8 Ha/Bohr.


## H2 / STO-3G and H2O / 6-31G RHF x2c-1e analytic gradient

Classic molecular systems with a nonzero nuclear force. An isolated atom
(Ar / def2-TZVP) is an energy pin only: symmetry makes the force zero.

Oracle (PySCF 2.14.0), from the offline tool:

```
python tools/pyscf_oracle/pin_scf.py rhf --geom h2 --basis sto-3g --grad --x2c --conv-tol 1e-12
python tools/pyscf_oracle/pin_scf.py rhf --geom water --basis 6-31g --grad --x2c --conv-tol 1e-12
```

That is `scf.RHF(mol).x2c1e()` with `with_x2c.xuncontract = False` and
`nuc_grad_method().kernel()` (`pyscf.x2c.sfx2c1e_grad.hcore_grad_generator`,
`gen_sf_hfw`). Cartesian bases (`cart=True`). Geometries are the oracle
presets (Å):

- H2: H(0, 0, 0), H(0, 0, 0.74)
- H2O: O(0, 0, 0.1173), H(0, ±0.7572, −0.4692)

| System | Quantity | Pin |
| --- | --- | --- |
| H2 STO-3G | E_x2c | −1.1167713747002186 Ha |
| H2 STO-3G | g(H1)_z | −0.02767894667735915 Ha/Bohr |
| H2 STO-3G | g(H2)_z | +0.027678946677359373 Ha/Bohr |
| H2O 6-31G | E_x2c | −76.03879282908161 Ha |
| H2O 6-31G | g(O)_z | +0.02372121511333436 Ha/Bohr |
| H2O 6-31G | g(H+y)_y, g(H+y)_z | −0.004279885030643804, −0.011860607556359426 Ha/Bohr |
| H2O 6-31G | g(H−y)_y, g(H−y)_z | +0.004279885031505337, −0.011860607556974934 Ha/Bohr |

Transverse components are numerical noise (≤ 1e-12) and are pinned as 0.
Both molecules have |g| ≈ 0.02 Ha/Bohr, so a vanished force fails the gate.

The H2 x2c−nonrelativistic force shift is ~6.5e-7 Ha/Bohr, below the force
tolerance; the energy shift is −1.206e-5 Ha, so a non-relativistic
Hamiltonian fails the H2 energy gate. On H2O the g(O)_z shift is ~9.7e-5
Ha/Bohr, so a non-relativistic gradient fails the force gate.

Acceptance, same gates as the HCl x2c gradient: |E − pin| ≤ 1e-6 Ha;
element-wise |g − pin| ≤ 1e-6 Ha/Bohr; |Σ_A g_A| ≤ 1e-8 Ha/Bohr.


## Reference — 半定域有效核势(def2-ECP):I₂ 与 AuH 的 RHF 总能量

Oracle protocol: docs/tutorial/appendix-pyscf-oracle.md(外部运行、钉定;
PySCF 绝不进 CMake/ctest)。

### 物理背景与文献

- 半定域 ECP 形式与高斯展开 U(r) = U_L + Σ_{l<L} Σ_m |lm⟩(U_l − U_L)⟨lm|,
  U_l = Σ_k d_k r^{n_k−2} e^{−ζ_k r²}:Kahn, Baybutt, Truhlar,
  *J. Chem. Phys.* **65**, 3826 (1976), DOI 10.1063/1.432900。
- type-1/type-2 积分的径向/角向分解(修正球贝塞尔 i_l(kr),实现用带尺度
  形式 M_l(x)=e^{−x}i_l(x)):McMurchie, Davidson, *J. Comput. Phys.* **44**,
  289 (1981), DOI 10.1016/0021-9991(81)90053-X。
- def2-ECP 参数谱系:Weigend, Ahlrichs, *PCCP* **7**, 3297 (2005),
  DOI 10.1039/B508541A。I ECP28MWB:Bergner 等, *Mol. Phys.* **80**, 1431
  (1993), DOI 10.1080/00268979300103121;Au ECP60MWB:Andrae 等,
  *Theor. Chim. Acta* **77**, 123 (1990), DOI 10.1007/BF01114537。
- 物理意义:重元素芯电子化学惰性,替换为 ECP 后价电子数 I₂ 为
  2×(53−28)=50、AuH 为 (79−60)+1=20;标量相对论效应已烘入 MWB
  参数化(因此引擎的 x2c 与 ECP 元素互斥,双重计数门)。

### 钉定值(全部 PySCF 2.14.0,`conv_tol = 1e-12`,球谐 def2 约定)

| 体系 | R [Å] | 基组 / ECP | E_RHF [Ha] | mol.energy_nuc() [Ha] | 回归容差 |
|---|---|---|---|---|---|
| I₂ | 2.666 | def2-SVP / def2-ECP | −593.3161818794323 | 124.05692304013505 | ≤1e-6 |
| AuH | 1.524 | def2-SVP / def2-ECP | −135.34256700791678 | 6.597353679448819 | ≤1e-6 |

核排斥用 Z_val(I:25,Au:79−60=19):I₂ 的 V_nuc = 25²/R = 124.0569…,
与引擎逐位一致(两侧 Bohr 常数同为 0.52917721092 Å)。

### 几何(Å;C++ 回归与 PySCF 钉定逐字相同)

- I₂:I(0, 0, 0); I(0, 0, 2.666);charge = 0(50 价电子,闭壳层)。
- AuH:Au(0, 0, 0); H(0, 0, 1.524);charge = 0(20 价电子,闭壳层)。

### 钉定命令(逐字;venv `~/work/.x86_64/bin/python`,pyscf 2.14.0)

```python
from pyscf import gto, scf

mol = gto.M(atom="I 0 0 0; I 0 0 2.666", basis="def2-svp", ecp="def2-svp")
mf = scf.RHF(mol); mf.conv_tol = 1e-12
mf.kernel()          # E = -593.3161818794323, converged True

mol = gto.M(atom="Au 0 0 0; H 0 0 1.524", basis="def2-svp", ecp="def2-svp")
mf = scf.RHF(mol); mf.conv_tol = 1e-12
mf.kernel()          # E = -135.34256700791678, converged True
```

(PySCF 的 `ecp="def2-svp"` 即 def2-ECP 家族;H 无 ECP 条目,全电子 —
与引擎的逐元素表命中语义一致。)

### Python RHF 能量与价电子数（PySCF 2.15.1）

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B tools/pyscf_oracle/pin_hf_ecp.py`

```json
{"version": "2.15.1", "case": "I2", "atom": "I 0 0 0; I 0 0 2.666", "basis": "def2-svp", "ecp": "def2-svp", "core": [28, 28], "electrons": 50, "nuclear_Ha": 124.05692304013505, "total_Ha": -593.3161818794337, "cycles": 11, "converged": true}
{"version": "2.15.1", "case": "AuH", "atom": "Au 0 0 0; H 0 0 1.524", "basis": "def2-svp", "ecp": "def2-svp", "core": [60, 0], "electrons": 20, "nuclear_Ha": 6.597353679448819, "total_Ha": -135.34256700791678, "cycles": 13, "converged": true}
```

`python -m pytest python/tests/test_scf.py::TestEcp` 用相同几何和球谐基组，
在 `RHF.run(frame)` 前显式设置 `ecp = "def2-ECP"`。要求两例均收敛，
电子数完全一致，总能量绝对误差 ≤ 1e-8 Ha。PySCF 的
`gto/mole.py:make_ecp_env` 扣除芯电子，`scf/hf.py:get_hcore` 加入
`ECPscalar`。能量对照不覆盖梯度。

## Reference — I₂ RHF/def2-SVP+def2-ECP nuclear gradient

Oracle protocol: docs/tutorial/appendix-pyscf-oracle.md (external run, pinned).
Energy sibling: regressions/scf/relativistic (same I₂ geometry/basis/ECP).

| 字段 | 值 |
|---|---|
| 几何 (Å) | I(0, 0, 0); I(0, 0, 2.666) |
| 基组 / ECP | def2-SVP (spherical, 5d/7f) / def2-ECP (I ECP28MWB, 50 价电子) |
| 收敛 | `conv_tol = 1e-12`, RHF |
| PySCF 版本 | 2.14.0 |
| 命令 | `gto.M(atom="I 0 0 0; I 0 0 2.666", basis="def2-svp", ecp="def2-svp", cart=False)`; `mf=scf.RHF(mol); mf.conv_tol=1e-12; mf.kernel()`; `g=mf.nuc_grad_method().kernel()` |
| **E_RHF** | **−593.3161818794325 Ha** (matches the energy sibling) |
| 对照容差 | 元素级 1e-5 Ha/Bohr;平移不变性 1e-8 Ha/Bohr |

### Pinned analytic gradient dE/dR [Ha/Bohr]

`mf.nuc_grad_method().kernel()` (PySCF has **no** `kick_start`; the entry point
is `.kernel()`). Homonuclear diatomic along z → equal-and-opposite, x/y ~1e-16.

| 原子 | ∂E/∂x | ∂E/∂y | ∂E/∂z |
|---|---|---|---|
| I (0) | 0 | 0 | +5.752712116941e-03 |
| I (1) | 0 | 0 | −5.752712116951e-03 |

Σ over atoms ≈ 1.1e-14 Ha/Bohr(平移不变)。`max|∂E/∂R| = 5.752712e-03`。

### 梯度实现

早期实现用中心差分计算 dU/dR。当前 `ScfGradient::compute` 通过
`EcpIntegrals::nuclear_derivative` 解析计算该项，保留上表的梯度验收阈值。

文献:Kahn, Baybutt, Truhlar, *J. Chem. Phys.* **65**, 3826 (1976),
DOI 10.1063/1.432900(半定域 ECP 形式);McMurchie, Davidson,
*J. Comput. Phys.* **44**, 289 (1981), DOI 10.1016/0021-9991(81)90053-X
(type-1/2 积分);Weigend & Ahlrichs, *PCCP* **7**, 3297 (2005)
(def2-ECP 谱系);PySCF `pyscf/grad/rhf.py`(数值 oracle)。
