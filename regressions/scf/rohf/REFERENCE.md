# scf/rohf

Archived comparisons for restricted open-shell Hartree–Fock. The live benchmark below checks both energy and forces.


## O2 triplet ROHF/STO-3G — reference values

### Literature

- C. C. J. Roothaan, *Self-Consistent Field Theory for Open Shells of
  Electronic Systems*, Rev. Mod. Phys. **32**, 179 (1960),
  DOI [10.1103/RevModPhys.32.179](https://doi.org/10.1103/RevModPhys.32.179) —
  the single-effective-Fock open-shell SCF and the single-MO-set spin-purity
  identity ⟨S²⟩ = S(S+1) this case asserts.
- M. F. Guest & V. R. Saunders, Mol. Phys. **28**, 819 (1974) — the coupling
  coefficient family used by PySCF's canonical ROHF (`get_roothaan_fock`),
  the convention this engine binds to.
- T. Tsuchimochi & G. E. Scuseria, *Communication: ROHF theory made simple*,
  J. Chem. Phys. **133**, 141102 (2010),
  DOI [10.1063/1.3503173](https://doi.org/10.1063/1.3503173) — the modern
  constrained-UHF reading of ROHF, and the origin of the UHF-vs-ROHF
  contamination/energy trade this case contrasts.

**Convention pitfall (why only PySCF numbers are pinned):** Roothaan /
Guest–Saunders / McWeeny–Diercksen coupling coefficients all give the SAME
total energy but DIFFERENT orbital energies. Total energy is the portable
observable; orbital energies are convention-bound and are only compared under
the PySCF canonical convention (in the unit tests, not here).

### Pinned oracle (PySCF 2.14.0, run offline 2026-07-21)

The spec named PySCF 2.13.1; the pinned oracle venv (`~/work/.x86_64`) ships
2.14.0 — recorded as-is.

```python
import pyscf
from pyscf import gto, scf
mol = gto.M(atom="O 0 0 0; O 0 0 1.2075", basis="sto-3g",
            spin=2, cart=True, unit="Angstrom")
mf = scf.ROHF(mol); mf.conv_tol = 1e-12
mf.kernel()          # -147.632166990682 Ha
mf.spin_square()     # (2.0, 3.0)

mfu = scf.UHF(mol); mfu.conv_tol = 1e-12
mfu.kernel()         # -147.633946785450 Ha
mfu.spin_square()    # (2.003410857681, ...)  -> contamination 3.410858e-3
```

| Quantity | Pin | Tolerance |
|---|---|---|
| E(ROHF, O2, (9,7), STO-3G cart) | −147.632166990682 Ha | 1e-8 Ha |
| ROHF ⟨S²⟩ − S(S+1) | 0 (analytic identity) | 1e-10 |
| UHF ⟨S²⟩ − 2 | 3.410858e-3 | asserted > 1e-3 |
| E(UHF) < E(ROHF) | variational ordering | strict |


## Reference — O₂ triplet ROHF/STO-3G nuclear gradient

Oracle protocol: docs/tutorial/appendix-pyscf-oracle.md (external run, pinned).
Energy sibling: regressions/scf/rohf (same O₂ geometry/basis).

| 字段 | 值 |
|---|---|
| 几何 (Å) | O(0, 0, 0); O(0, 0, 1.2075) |
| 基组 | STO-3G (Cartesian) |
| 自旋 | triplet, ROHF(9,7) — ⟨S²⟩ = 2 exactly |
| 收敛 | `conv_tol = 1e-12`, ROHF |
| PySCF 版本 | 2.14.0 |
| 命令 | `gto.M(atom="O 0 0 0; O 0 0 1.2075", basis="sto-3g", spin=2, cart=True)`; `mf=scf.ROHF(mol); mf.conv_tol=1e-12; mf.kernel()`; `g=mf.nuc_grad_method().kernel()` |
| **E_ROHF** | **−147.6321669906824 Ha** (matches the energy sibling) |
| 对照容差 | 元素级 1e-5 Ha/Bohr;平移不变性 1e-8 Ha/Bohr |

### Pinned analytic gradient dE/dR [Ha/Bohr]

`mf.nuc_grad_method().kernel()`. Homonuclear diatomic along z → equal-and-opposite.

| 原子 | ∂E/∂z |
|---|---|
| O (0) | +2.607023240746e-02 |
| O (1) | −2.607023240746e-02 |

x/y components ~1e-16. Engine reproduces this to **5.8e-11 Ha/Bohr**.

### 为什么这是真正的 ROHF 判别测试

ROHF 梯度复用 unrestricted 的 J−K 导数收缩(共享空间轨道的 α/β 密度),唯一
ROHF 特有项是能量加权密度 W。**朴素的 W = Σ εᵢ CᵢCᵢᵀ 对 ROHF 错 ~7×**
(本几何:0.188 vs 0.0261 Ha/Bohr)——因为 effective-Fock 本征值是约定相关的,
不是物理 Lagrangian。正确构造(PySCF `grad/rohf.py` `make_rdm1e`):

    W = O_a·F_a·O_a + O_b·F_b·O_b

F_a/F_b 为收敛密度下的**自旋 Fock 矩阵**(非 effective Fock),O_a/O_b 为
occupied-α / doubly-occupied MO 投影算符。本测试对 W 的错误约定极度敏感
(错则 ≥ 1e-1),1e-5 阈值干净判别。

文献:PySCF `pyscf/grad/rohf.py`(`make_rdm1e`,`grad_elec = uhf_grad.grad_elec`);
Roothaan, *Rev. Mod. Phys.* **32**, 179 (1960)(ROHF effective Fock);
Helgaker, Jørgensen, Olsen, *Molecular Electronic-Structure Theory* §10.


## Reference — O₂ ROHF/STO-3G nuclear Hessian

### Method

Nuclear Hessian of the ROHF energy via central finite difference of the
**analytic** ROHF nuclear forces (`ROHF::forces` / ROHF Lagrangian),
HF/STO-3G on triplet O₂ (charge 0, \(2S=2\)). Public API:
`cpu::scf::ROHF{BasisSet::STO3G, 9, 7}.hessian(frame)`. Observable is the dense Cartesian
Hessian in eV/Å² (Frame/vib contract). Full three-space ROHF CPHF is a
follow-up; PySCF 2.14.0 also has no `hessian.ROHF`.

### Geometry

| Atom | x [Å] | y [Å] | z [Å] |
|---|---|---|---|
| O | 0.0 | 0.0 | 0.0 |
| O | 0.0 | 0.0 | 1.2075 |

20 Å cubic box (gas phase; the box does not enter the molecular SCF).
Same geometry as `o2_rohf_sto3g`, `o2_rohf_grad`, `uhf-hessian-o2`.

### Pinned oracle (offline)

PySCF **2.14.0** (`~/work/.x86_64/bin/python`) does **not** implement
`hessian.ROHF` / `mf.Hessian()` for ROHF (`NotImplementedError`). The pin is
the central finite-difference of the **analytic** ROHF nuclear gradient
(`mf.nuc_grad_method().kernel()`), step \(h = 10^{-4}\) Bohr, symmetrized,
converted to eV/Å² with Atomiverse CODATA factors
(`kHartreeInEv = 27.211386245988`, `kAngstromInBohr = 1.8897261245650618`).
Run 2026-07-23:

```python
import numpy as np
from pyscf import gto, scf

HA_TO_EV = 27.211386245988
ANG_IN_BOHR = 1.8897261245650618
BOHR_IN_A = 1.0 / ANG_IN_BOHR
to_ev_a2 = HA_TO_EV / (BOHR_IN_A**2)

mol0 = gto.M(atom="O 0 0 0; O 0 0 1.2075", basis="sto-3g", spin=2,
             cart=True, unit="Angstrom", verbose=0)
mf0 = scf.ROHF(mol0)
mf0.conv_tol = 1e-12
e0 = mf0.kernel()                       # -147.632166990682 Ha
coords = mol0.atom_coords().copy()      # Bohr
h = 1e-4
H = np.zeros((2, 2, 3, 3))
for A in range(2):
    for i in range(3):
        def grad_at(delta):
            c = coords.copy(); c[A, i] += delta
            mol = mol0.copy(); mol.set_geom_(c, unit="Bohr"); mol.build(0, 0)
            mf = scf.ROHF(mol); mf.conv_tol = 1e-12; mf.kernel()
            return mf.nuc_grad_method().kernel()
        gp, gm = grad_at(+h), grad_at(-h)
        H[A, :, i, :] = (gp - gm) / (2 * h)
flat = np.zeros((6, 6))
for A in range(2):
    for i in range(3):
        for B in range(2):
            for j in range(3):
                flat[3*A+i, 3*B+j] = H[A, B, i, j]
flat = 0.5 * (flat + flat.T)
H_ev = flat * to_ev_a2
```

Offline helper:

```bash
bash tools/setup_pyscf_env.sh   # once
~/work/.x86_64/bin/python - <<'PY'
## (script above)
PY
```

Pinned values at this geometry (eV/Å²). Off-axis elements are numerically
zero; only the Cartesian-diagonal / stretch blocks are product-gated.

| Element (row, col) | atoms/axes | Value [eV/Å²] |
|---|---|---|
| \(H_{xx}(0,0)\) | O1-x / O1-x | −1.1102153966 |
| \(H_{yy}(1,1)\) | O1-y / O1-y | −1.1102153968 |
| \(H_{zz}(2,2)\) | O1-z / O1-z | +135.5737365643 |
| \(H_{xx}(0,3)\) | O1-x / O2-x | +1.1102153967 |
| \(H_{yy}(1,4)\) | O1-y / O2-y | +1.1102153968 |
| \(H_{zz}(2,5)\) | O1-z / O2-z | −135.5737365648 |
| \(H_{xx}(3,3)\) | O2-x / O2-x | −1.1102153969 |
| \(H_{yy}(4,4)\) | O2-y / O2-y | −1.1102153968 |
| \(H_{zz}(5,5)\) | O2-z / O2-z | +135.5737365643 |

Reference energy (not the product gate): \(E_{\mathrm{ROHF}} = -147.632166990682\) Ha.

### Tolerance and its rationale

**1e-5 eV/Å² per gated element.** Atomiverse uses the same algorithm class as
the oracle (FD of analytic ROHF gradients/forces, \(h = 10^{-4}\) Bohr).
Stretch blocks are \(\sim 10^2\) eV/Å²; soft transverse blocks \(\sim 1\) eV/Å².
1e-5 catches step/sign/unit errors. Off-axis elements asserted
\(\lvert H_{ij}\rvert < 10^{-3}\).

### Performance

**`perf_exempt=true`.** PySCF 2.14.0 has no fair analytic ROHF Hessian twin
(`mf.Hessian()` raises `NotImplementedError`; no `hessian.ROHF`). The offline
oracle is FD of analytic gradients (many ROHF SCFs), which is the same work
class as Atomiverse `ROHF::hessian` and is not a one-shot analytic CPHF twin
for a fair wall-time ratio.

```bash
## Confirm no PySCF analytic ROHF Hessian:
~/work/.x86_64/bin/python -c "
from pyscf import gto, scf
m=gto.M(atom='O 0 0 0; O 0 0 1.2075',basis='sto-3g',spin=2,cart=True)
mf=scf.ROHF(m); mf.kernel(); mf.Hessian()
"
## → NotImplementedError: Method Hessian invalid or not implemented
```

`ratio_atv_over_pyscf`: n/a (perf_exempt). `within_10x`: n/a (exempt).

### References

- C. C. J. Roothaan, *Rev. Mod. Phys.* **32**, 179 (1960) — ROHF.
- Guest & Saunders, *Mol. Phys.* **28**, 819 (1974) — coupling convention.
- J. A. Pople et al., *Int. J. Quantum Chem. Symp.* **13**, 225 (1979) —
  analytic HF second derivatives.
- Y. Yamaguchi et al., *A New Dimension to Quantum Chemistry* (Oxford, 1994).

### What is checked

`cpu::scf::ROHF{BasisSet::STO3G, 9, 7}` → `rohf.hessian(frame)` returns a 6×6 Hessian in eV/Å².
Product gate: the nine Cartesian-diagonal / stretch elements above within
**1e-5 eV/Å²** of the offline pins; failure prints got / want / tol and exits
non-zero. ≤ 60 s, single node.

## Public ROHF energy and analytic forces

The four rows in `benchmarks/scf/bench_rohf.py` use the following inputs
from `benchmarks/systems/hf.json`. Place atom 1 at the origin and atom 2
on the positive z axis.

| System | Separation (Å) | Charge (e) | Nα | Nβ | Basis |
| --- | ---: | ---: | ---: | ---: | --- |
| H₂⁺ | 0.90 | +1 | 1 | 0 | Cartesian STO-3G |
| O₂ triplet | 1.2075 | 0 | 9 | 7 | Cartesian STO-3G and spherical def2-SVP |

Use MINAO, energy tolerance 1e-12 Ha, orbital gradient setting 1e-8,
200 cycles, zero damping and DIIS space 8 starting at cycle 1.
PySCF solves H₂⁺ directly with `scf.hf._hf1e_scf`. For O₂,
`scf.rohf.get_roothaan_fock` couples the two spin Focks in a shared
orbital basis. For the overlap derivative, `grad.rohf.make_rdm1e` sums
the projected spin Focks Dσ Fσ Dσ. Forces are negative nuclear gradients.

Run from the repository root with PySCF 2.15.1 and the benchmark dependencies
to reproduce the live reference independently of Atomiverse.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python - <<'PY'
import json
import pyscf
from benchmarks.scf.bench_rohf import SPEC
from benchmarks.scf.hf import pyscf_adapter

for row in SPEC.rows:
    oracle = next(p for p in row.participants if p.id == row.reference)
    for system in row.systems:
        result = pyscf_adapter(row, system, oracle, 1)()
        print(json.dumps(dict(program="PySCF", version=pyscf.__version__,
                              row=row.id, system=system.id,
                              observables=result["observables"]), allow_nan=False))
PY
```

```jsonl
{"program": "PySCF", "version": "2.15.1", "row": "rohf.sto3g.energy", "system": "h2_plus", "observables": {"energy_hartree": -0.5742460086733259}}
{"program": "PySCF", "version": "2.15.1", "row": "rohf.sto3g.energy", "system": "o2_triplet", "observables": {"energy_hartree": -147.6321669906824}}
{"program": "PySCF", "version": "2.15.1", "row": "rohf.sto3g.forces", "system": "h2_plus", "observables": {"energy_hartree": -0.5742460086733259, "forces_hartree_per_bohr": [[-0.0, -0.0, -0.06290669023138573], [-0.0, -0.0, 0.06290669023138573]]}}
{"program": "PySCF", "version": "2.15.1", "row": "rohf.sto3g.forces", "system": "o2_triplet", "observables": {"energy_hartree": -147.6321669906824, "forces_hartree_per_bohr": [[-5.836537110190947e-16, 5.642545827708239e-16, -0.026070232407455762], [5.836537110191515e-16, -5.642545827703322e-16, 0.026070232407464644]]}}
{"program": "PySCF", "version": "2.15.1", "row": "rohf.def2svp.energy", "system": "o2_triplet", "observables": {"energy_hartree": -149.47044122458985}}
{"program": "PySCF", "version": "2.15.1", "row": "rohf.def2svp.forces", "system": "o2_triplet", "observables": {"energy_hartree": -149.47044122458985, "forces_hartree_per_bohr": [[-2.4772733750366295e-16, -1.55082914917554e-16, 0.1173379582638816], [2.477273375036588e-16, 1.5508291491756228e-16, -0.1173379582638816]]}}
```

Set `B` to the configured HF Python build directory and `D` to a fresh
output directory outside the repository. Use a clean checkout with the
matching extension and molpy on the Python path. Run the complete method
directly to keep qualification independent of unrelated catalogue rows.
The CPU tests the energy change and the DIIS error norm. PySCF tests the
energy change and orbital gradient. Neither adapter sets a separate density
threshold. Each `ROHF.run(frame)` and `ROHF.forces(frame)` energy must agree
with live PySCF within 1e-8 Ha. Check every force component in atom order
(x, y, z) within 1e-6 Ha/Bohr. Both relative tolerances are zero.

```bash
python -m benchmarks attest-build --build-dir "$B" --out "$D/rohf-receipt.json"
python - "$D" <<'PY'
from pathlib import Path
import sys
from benchmarks.__main__ import catalog_check, methods
from benchmarks.framework.execution import run_campaign
from benchmarks.framework.reporting import roadmap_status
from benchmarks.scf.bench_rohf import SPEC

d = Path(sys.argv[1])
bundle = run_campaign(
    [SPEC], tier="acceptance", threads=1, repeats=5, warmup=1, timeout=300,
    root=Path.cwd(), out=d / "rohf-acceptance",
    catalog=catalog_check(methods()),
    build_receipt=d / "rohf-receipt.json",
)
for capability in ("hf.rohf.energy", "hf.rohf.gradient"):
    status = next(s for s in roadmap_status(bundle)
                  if s["backend"] == "cpu" and s["capability_id"] == capability)
    print(status)
    assert status["mark"] == "✓"
PY
python -m benchmarks validate --input "$D/rohf-acceptance/results.json"
```

### Larger open-shell check

For an independent 84-orbital case, use three parallel O₂ molecules in
the maximum-spin state (27 α, 21 β). Use both spherical def2-SVP rows
with the same settings. This additional input leaves the catalogue unchanged.
In the pin script above, replace the loop over systems with
`for system in [trimer]:` and select `SPEC.rows[2:]` after defining

```python
from benchmarks.framework.specification import System

trimer = System(
    id="o2_trimer", label="High-spin oxygen trimer", atomic_numbers=[8] * 6,
    positions_angstrom=[[x, y, z]
                        for x, y in [(0, 0), (3.6, 0), (1.8, 3.11769145)]
                        for z in [0, 1.2075]],
    charge=0, spin=6,
)
```

PySCF 2.15.1 gave −448.411364514503 Ha on both calls and the following
forces in Ha/Bohr, in the order above.

```json
[[0.0000032643781033847574,0.0000018846890079693424,0.11708971274958024],[0.0000032643780971675085,0.000001884689000863915,-0.11708971274953939],[-0.0000032643780931707056,0.00000188468900930161,0.1170897127496282],[-0.000003264378092282527,0.0000018846890013080042,-0.11708971274964419],[4.764058333617313e-16,-0.0000037693780559067136,0.11708971274909707],[-1.8785658753356556e-15,-0.000003769378056794892,-0.11708971274908286]]
```

## Solvated triplet oxygen, spherical def2-SVP

Use the neutral `o2_water4` entry of `benchmarks/systems/hf.json` in
the two def2-SVP rows. O₂ is at x = −4 Å beside the first four waters
of water_chain16. The 56 electrons occupy 27 closed and two open orbitals.
Run `python tools/pyscf_oracle/pin_rohf_solvated.py` with PySCF 2.15.1.
Both methods use MINAO, zero damping and shift, CDIIS from cycle 1,
200 cycles, 1e-12 Ha energy change and 1e-8 residual. Use **12** vectors
for these rows. With eight both programs exhausted 200 iterations and
PySCF retained open indices 27 and 28 throughout (zero based).

PySCF measures the Euclidean orbital gradient and reports the Frobenius
norm of successive spin density differences. Cycle 24 gave 6.02175e-9
and 2.03531e-8 respectively before the extra unshifted diagonalization.
Atomiverse measures the Frobenius norm of the orthogonalized effective
Fock commutator with total density. Compare both public Frame energies
within 1e-8 Ha and every negative force within 1e-6 Ha/Bohr of this
final PySCF nuclear gradient in deck order.

```text
E (Ha) = -453.30894886409817
-0.00024966910681523125 2.33033051002543e-16 -0.11754790647202107
2.8354106479833163e-05 -2.675711800341499e-16 0.11753284707222988
0.0011715690582032035 -2.1552521483254637e-15 0.018846022388565142
-0.00019112810237494407 0.01118391829117682 -0.009418720198786756
-0.00019112810237516958 -0.011183918291169714 -0.009418720198781427
7.914128433228473e-05 -3.3796748937538394e-15 0.019629560476138064
-2.053767595777342e-05 0.011281408863175635 -0.009811779293963596
-2.0537675957756074e-05 -0.011281408863169418 -0.009811779293948275
-6.133463763591251e-05 2.951857747073389e-15 0.01963262386425857
1.3117467193624055e-05 0.011281793186923128 -0.009814328761553748
1.31174671935963e-05 -0.011281793186918687 -0.009814328761557745
-0.0009443810679177211 2.96191511662927e-15 0.018920810120641285
0.00018670849280666424 0.011178287886382421 -0.009462150470503694
0.00018670849280666424 -0.011178287886371319 -0.009462150470503916
```

Compile `solvated.cpp` against Atomiverse with HF enabled. Pass an output
filename and feed its standard input one row of Z x y z per atom in Å.
Pass that file to the pin script as its sole argument. Both programs use
the same normalized spherical AO order. Each singular value of Crefᵀ S C
must equal one within 1e-8 separately for closed and open spaces, allowing
sign changes and rotations within each space.

After diagonalization the first 27 effective eigenvectors are closed.
Following PySCF scf/rohf.py get_occ and _fill_rohf_occ, select the two
lowest physical alpha expectations among the remaining columns. A single
Fα C panel product and column dot products cost O(n² (r − nβ)) at AO size
n and retained rank r. The crossing unit isolates this rule since this
deck alone cannot distinguish the orderings.

For the common Fock, write Δ = (Fα − Fβ)/2 and Fc = (Fα + Fβ)/2.
In PySCF's six projector terms and their transposes, replacing both spin
Focks by Fc gives (Pc + Po + Pv)ᵀ Fc (Pc + Po + Pv) = Fc. The two
corrections combine into A = Poᵀ Δ (Pv − Pc), so the effective Fock is
Fc + A + Aᵀ. Form Po = (Dα − Dβ) S and Pv − Pc = I − (Dα + Dβ) S
directly. This takes four dense matrix products per cycle instead of
fifteen, with O(n³) work and two O(n²) scratch matrices. The sum identity
also holds for fractional initial densities because it requires no
idempotency.
