# scf/uks

One case; every section below is run by `atv_regressions --case scf/uks` and keeps its own oracle record.


## Reference — O₂ UKS-LSDA/STO-3G nuclear Hessian

### Method

Nuclear Hessian of the unrestricted Kohn–Sham energy via central finite
difference of the **analytic** UKS nuclear forces (`UKS::forces` / KS
gradient with grid-response XC), LSDA (Slater–VWN5) / STO-3G on triplet O₂
(\(2S=2\), \(n_\alpha=9\), \(n_\beta=7\)). Public API:
`cpu::scf::Hessian<cpu::scf::UKS>{uks}.run(frame, &guess)` with ROKS density
warm-start (same multi-minima path as `uks-tda-o2-lsda`). Observable is the
dense Cartesian Hessian in eV/Å² (Frame/vib contract).

Full analytic UCPKS (PySCF `hessian.UKS` closed form with nuclear XC second
derivatives) is a follow-up; the offline product pin uses the **same
algorithm class** as Atomiverse (FD of analytic UKS gradients), matching
the RKS / ROHF Hessian product path. PySCF's analytic
`hessian.uks.Hessian(mf).kernel()` differs from this FD twin by
\(\lesssim 3.5\cdot 10^{-2}\) eV/Å² at \(h=10^{-4}\) Bohr (recorded below
for cross-check only).

### Geometry

| Atom | x [Å] | y [Å] | z [Å] |
|---|---|---|---|
| O | 0.0 | 0.0 | 0.0 |
| O | 0.0 | 0.0 | 1.2075 |

20 Å cubic box (gas phase; the box does not enter the molecular SCF).
Same geometry as `uks-tda-o2-lsda`, `uhf-hessian-o2`, `ump2-o2-sto3g`.

### Pinned PySCF oracle (FD of analytic UKS gradients)

PySCF **2.14.0** (`~/work/.x86_64/bin/python` →
`/nobackup/proj/disk/teoroo/personal/jicli594/work/.x86_64/bin/python`),
run 2026-07-24. Central FD of `mf.nuc_grad_method().kernel()`, step
\(h = 10^{-4}\) Bohr, symmetrized, converted to eV/Å² with Atomiverse
CODATA factors (`kHartreeInEv = 27.211386245988`,
`kBohrInAngstrom = 0.529177210903`):

```python
import numpy as np
from pyscf import gto, dft

HA_TO_EV = 27.211386245988
BOHR_IN_A = 0.529177210903
to_ev_a2 = HA_TO_EV / (BOHR_IN_A**2)

mol0 = gto.M(atom="O 0 0 0; O 0 0 1.2075", basis="sto-3g", spin=2,
             cart=True, unit="Angstrom", verbose=0)
mf0 = dft.UKS(mol0); mf0.xc = "LDA,VWN"; mf0.conv_tol = 1e-12
e0 = mf0.kernel()                       # -147.193805922283 Ha
coords = mol0.atom_coords().copy()
h = 1e-4
H = np.zeros((2, 2, 3, 3))
for A in range(2):
    for i in range(3):
        def g_at(delta, A=A, i=i):
            c = coords.copy(); c[A, i] += delta
            mol = mol0.copy(); mol.set_geom_(c, unit="Bohr"); mol.build(0, 0)
            mf = dft.UKS(mol); mf.xc = "LDA,VWN"; mf.conv_tol = 1e-12
            mf.kernel()
            return mf.nuc_grad_method().kernel()
        gp, gm = g_at(+h), g_at(-h)
        H[A, :, i, :] = (gp - gm) / (2 * h)
flat = np.zeros((6, 6))
for A in range(2):
    for i in range(3):
        for B in range(2):
            for j in range(3):
                flat[3 * A + i, 3 * B + j] = H[A, B, i, j]
flat = 0.5 * (flat + flat.T)
H_ev = flat * to_ev_a2
```

Cross-check (not the product gate): PySCF analytic
`from pyscf.hessian import uks as hess_uks; hess_uks.Hessian(mf0).kernel()`
at the same geometry differs from this FD twin by at most
\(3.44\cdot 10^{-2}\) eV/Å² (max element abs). Analytic stretch
\(H_{zz}(0,0) \approx 128.490\) eV/Å² vs FD \(128.456\) eV/Å².

Reference energy (not the product gate): \(E_{\mathrm{UKS}} = -147.193805922283\) Ha.

Gated Cartesian elements (eV/Å²) — FD twin pin:

| (row, col) | atoms/axes | Value [eV/Å²] |
|---|---|---|
| \(H_{xx}(0,0)\) | O1-x / O1-x | −6.951874310841 |
| \(H_{yy}(1,1)\) | O1-y / O1-y | −6.951874310747 |
| \(H_{zz}(2,2)\) | O1-z / O1-z | +128.455930123774 |
| \(H_{xx}(0,3)\) | O1-x / O2-x | +6.951874311534 |
| \(H_{yy}(1,4)\) | O1-y / O2-y | +6.951874311029 |
| \(H_{zz}(2,5)\) | O1-z / O2-z | −128.455930112985 |
| \(H_{xx}(3,3)\) | O2-x / O2-x | −6.951874311765 |
| \(H_{yy}(4,4)\) | O2-y / O2-y | −6.951874311352 |
| \(H_{zz}(5,5)\) | O2-z / O2-z | +128.455930103923 |

Off-axis elements are numerically zero on this collinear geometry
(\(\lesssim 10^{-8}\) eV/Å² in the PySCF FD twin).

### Python replay and moving-grid comparison

From the repository root, run the independent pin and the public comparison
with PySCF 2.15.1 and an HF-enabled Python installation.

```bash
python tools/pyscf_oracle/pin_ks_hessian.py --cases o2 --mode both
python -m benchmarks.compare.ks_hessian --system o2_triplet --threads 4
```

`hessian_2.14.0.json` transcribes the 9 archived (row, column, eV/Å²)
triples and reference energy above. The energy must agree within
1e-6 Ha. `hessian_2.15.1.jsonl` records two independent PySCF runs.
Both replay modes use `pyscf.tools.finite_diff.kernel` for displacements,
differencing and symmetrization. The archived mode supplies a gradient
scanner that starts each SCF afresh with the default gradient. The matched
calculation uses `mf.nuc_grad_method()` with grid response enabled, level 3 and no density
pruning. Its scanner reuses the preceding solution. The Python call
`scf.Hessian(uks).run(frame)` uses MINAO for the reference and
the reference spin densities at each displacement.

Compare every entry of the 6 × 6 matrix to the live moving-grid result
within 0.02 eV/Å². Require a maximum antisymmetric residual of 1e-8 eV/Å²
and reject a sign-reversed matrix. The benchmark row
`uks.lsda.sto3g.hessian` also exercises the ethyl radical.

### Tolerance and its rationale

**2e-2 eV/Å² per gated element.** Atomiverse and the oracle share the same
algorithm class (FD of analytic UKS gradients/forces, \(h = 10^{-4}\) Bohr),
but the KS integration grids are not bit-identical (Atomiverse
`MatchPySCF` vs PySCF `level=3`). That residual is visible on the analytic
forces and propagates through the FD step into \(\sim 10^{-2}\) eV/Å² on
Hessian elements — the same floor as `rks-hessian-h2o-sto3g`. The product
gate is set at \(2\cdot 10^{-2}\) (2× that floor) so it still catches
sign/factor errors on stiff stretch blocks (\(\sim 10^2\) eV/Å²) without
demanding bit-identical grids. A full UCPKS twin of PySCF `hessian.UKS` at
1e-5 eV/Å² is a follow-up.

Off-axis elements are asserted only to be \(\lvert H_{ij}\rvert < 10^{-2}\)
(near zero by symmetry).

### Fair wall-time (offline; not ctest)

Fair twin: Atomiverse `UKS::hessian` (12 force evaluations after ROKS
warm-start + reference) vs PySCF loop of 12 UKS analytic gradients (same FD
skeleton, \(h=10^{-4}\) Bohr). Analytic `hessian.UKS` is a different
algorithm (closed form) and is **not** the fair wall twin for this product
path.

Recorded 2026-07-24 (`OMP_NUM_THREADS=8`, `OMP_PROC_BIND=close`,
Release build; median of 3 runs):

| Side | Median wall [s] |
|---|---|
| Atomiverse `reg_uks-hessian-o2-sto3g` | 1.904 |
| PySCF FD twin (ref + 12× UKS + `nuc_grad` + restore) | 0.894 |
| ratio \(T_{\mathrm{atv}}/T_{\mathrm{pyscf,FD}}\) | **2.13** |
| within_10x | **true** |
| PySCF analytic `hessian.UKS` (cross-check only) | 0.177 |
| ratio vs analytic kernel (unfair) | 10.8 |

### References

- B. G. Johnson, J. A. Pople, P. M. W. Gill, M. J. Frisch,
  *Chem. Phys. Lett.* **220**, 377 (1994) — analytic DFT second derivatives
  (target closed form; this product ships FD of analytic forces).
- Y. Yamaguchi et al., *A New Dimension to Quantum Chemistry* (Oxford, 1994)
  — unrestricted Hessian framework.
- PySCF `hessian.uks` / `grad.uks` — external oracle engines.

### What is checked

`cpu::scf::UKS{9,7,XCType::LSDA}` with ROKS warm-start, `basis = STO3G`,
`tol = 1e-12`, `grid_level = MatchPySCF` → `uks.hessian(frame, &guess)`
returns a 6×6 Hessian in eV/Å². Product gate: the nine Cartesian-diagonal /
stretch elements above within **2e-2 eV/Å²** of the pinned PySCF FD twin;
failure prints got / want / tol and exits non-zero. ≤ 60 s, single node.

## `custom-xc-h2plus` — external XC energy and all force components

- **oracle:** external — PySCF 2.14.0, actual output in
  `tools/pyscf_oracle/inputs/xc-extension/h2plus.json`.
- **input / reproduction:** [external XC example](../../../examples/extensions/xc/README.md),
  `0.8*LDA_X,`, STO-3G Cartesian, grid level 3, SCF tolerance 1e-12 Ha.
- **quantity:** total energy and complete nuclear gradient, pins copied verbatim
  into `examples/extensions/xc/pins.h`, F = −gradient converted to eV/Å.
- **tolerances (declared before ATV run):** 1e-6 Ha energy; 2e-5 Ha/Bohr per
  force component for the independently known grid pruning/response difference.
- **consumer:** external `ScaledSlater` subclass; public headers only, same
  molecular grid/Fock/analytic-force implementation as built-in XC. One CPU thread.

The custom-XC H₂⁺ section performs energy requests at 1.00 → 1.01 → 1.00 Å
before requesting the pinned forces. This checks that DIIS work eigenvalues
do not become Pulay multipliers after a geometry refresh. DIIS remains enabled;
the final values are checked against the same independent PySCF vector.

## Molecular KS acceptance matrix

Use the [shared RKS and UKS replay](../rks/REFERENCE.md#molecular-ks-acceptance-matrix)
for the PySCF command, grid and SCF settings, units, tolerances and build check.
The UKS declarations in `benchmarks/scf/bench_uks.py` include fully polarized
H₂⁺, triplet O₂ and the WB97M water cation.

PySCF 2.15.1 output, restricted to the identifiers and observables for this method

```jsonl
{"row": "uks.lsda.sto3g.energy", "system": "h2_plus", "energy_hartree": -0.5560357534057532}
{"row": "uks.lsda.sto3g.energy", "system": "o2_triplet", "energy_hartree": -147.19380592228305}
{"row": "uks.lsda.sto3g.forces", "system": "h2_plus", "energy_hartree": -0.5560357534057532, "forces_hartree_per_bohr": [[-8.502020886933904e-20, 3.4080293993322154e-19, -0.07918173869579254], [8.502020886933914e-20, -3.408029399332216e-19, 0.07918173869579254]]}
{"row": "uks.lsda.sto3g.forces", "system": "o2_triplet", "energy_hartree": -147.193805922283, "forces_hartree_per_bohr": [[-1.382292235085367e-16, -4.756759054176038e-16, -0.16285748589071503], [1.3822922350853847e-16, 4.756759054176103e-16, 0.16285748589071503]]}
{"row": "uks.pbe.sto3g.energy", "system": "h2_plus", "energy_hartree": -0.5809094453381742}
{"row": "uks.pbe.sto3g.energy", "system": "o2_triplet", "energy_hartree": -148.13754550956165}
{"row": "uks.pbe.sto3g.forces", "system": "h2_plus", "energy_hartree": -0.5809094453381742, "forces_hartree_per_bohr": [[-6.361115604136249e-19, 2.888110531361952e-19, -0.07906860548731737], [6.3611156041362475e-19, -2.888110531361952e-19, 0.07906860548731737]]}
{"row": "uks.pbe.sto3g.forces", "system": "o2_triplet", "energy_hartree": -148.13754550956165, "forces_hartree_per_bohr": [[2.420814705315627e-16, -4.0316163941340084e-16, -0.1819841363170429], [-2.4208147053155983e-16, 4.0316163941340577e-16, 0.18198413631704646]]}
{"row": "uks.pbesol.sto3g.energy", "system": "h2_plus", "energy_hartree": -0.5687919835202859}
{"row": "uks.pbesol.sto3g.energy", "system": "o2_triplet", "energy_hartree": -147.65131850378518}
{"row": "uks.pbesol.sto3g.forces", "system": "h2_plus", "energy_hartree": -0.5687919835202859, "forces_hartree_per_bohr": [[-3.63923448057595e-19, 1.9165597289344152e-20, -0.07919937858090897], [3.639234480575946e-19, -1.9165597289344056e-20, 0.07919937858090897]]}
{"row": "uks.pbesol.sto3g.forces", "system": "o2_triplet", "energy_hartree": -147.65131850378506, "forces_hartree_per_bohr": [[1.0429977103848564e-15, -3.478034407183107e-16, -0.17157096559639484], [-1.042997710384864e-15, 3.4780344071830274e-16, 0.17157096559638774]]}
{"row": "uks.revpbe.sto3g.energy", "system": "h2_plus", "energy_hartree": -0.5863766146297622}
{"row": "uks.revpbe.sto3g.energy", "system": "o2_triplet", "energy_hartree": -148.26049639550794}
{"row": "uks.revpbe.sto3g.forces", "system": "h2_plus", "energy_hartree": -0.5863766146297622, "forces_hartree_per_bohr": [[-7.412895223040127e-19, -3.0312135545802576e-19, -0.0792107011612474], [7.4128952230401305e-19, 3.0312135545802586e-19, 0.07921070116124729]]}
{"row": "uks.revpbe.sto3g.forces", "system": "o2_triplet", "energy_hartree": -148.260496395508, "forces_hartree_per_bohr": [[-7.624393028875943e-16, 7.980072491876486e-16, -0.18724266495017794], [7.62439302887601e-16, -7.980072491876587e-16, 0.1872426649501886]]}
{"row": "uks.rpbe.sto3g.energy", "system": "h2_plus", "energy_hartree": -0.587076716438977}
{"row": "uks.rpbe.sto3g.energy", "system": "o2_triplet", "energy_hartree": -148.29878603224893}
{"row": "uks.pw86pbe.sto3g.energy", "system": "o2_triplet", "energy_hartree": -148.35032185067078}
{"row": "uks.pw86pbe.sto3g.energy", "system": "h2_plus", "energy_hartree": -0.586473227115863}
{"row": "uks.rpbe.sto3g.forces", "system": "h2_plus", "energy_hartree": -0.587076716438977, "forces_hartree_per_bohr": [[3.005579299284722e-19, 6.740864381771699e-19, -0.0791724894452897], [-3.00557929928472e-19, -6.740864381771698e-19, 0.07917248944528965]]}
{"row": "uks.rpbe.sto3g.forces", "system": "o2_triplet", "energy_hartree": -148.29878603224893, "forces_hartree_per_bohr": [[1.4761686921697878e-16, 8.659741963165649e-17, -0.18837363287016728], [-1.476168692169812e-16, -8.659741963166324e-17, 0.1883736328701655]]}
{"row": "uks.pw86pbe.sto3g.forces", "system": "o2_triplet", "energy_hartree": -148.3503218506707, "forces_hartree_per_bohr": [[3.3293080370695617e-16, -1.349263786003939e-15, -0.18812579351006065], [-3.329308037069632e-16, 1.3492637860039297e-15, 0.18812579351006598]]}
{"row": "uks.pw86pbe.sto3g.forces", "system": "h2_plus", "energy_hartree": -0.586473227115863, "forces_hartree_per_bohr": [[3.238315388244764e-19, -1.8888550181830394e-19, -0.07926025303334816], [-3.238315388244764e-19, 1.8888550181830384e-19, 0.0792602530333481]]}
{"row": "uks.pbe0.sto3g.energy", "system": "h2_plus", "energy_hartree": -0.5808966546511358}
{"row": "uks.pbe0.sto3g.energy", "system": "o2_triplet", "energy_hartree": -148.15250376379575}
{"row": "uks.pbe0.sto3g.forces", "system": "h2_plus", "energy_hartree": -0.5808966546511358, "forces_hartree_per_bohr": [[-3.2088493385395606e-19, 8.90926271101582e-19, -0.07478754005711008], [3.208849338539558e-19, -8.90926271101582e-19, 0.07478754005711008]]}
{"row": "uks.pbe0.sto3g.forces", "system": "o2_triplet", "energy_hartree": -148.15250376379566, "forces_hartree_per_bohr": [[2.619366401916433e-16, -1.562023857867802e-16, -0.13352876190429974], [-2.6193664019164004e-16, 1.5620238578678176e-16, 0.1335287619043033]]}
{"row": "uks.camb3lyp.sto3g.energy", "system": "h2_plus", "energy_hartree": -0.5770014799798098}
{"row": "uks.camb3lyp.sto3g.energy", "system": "o2_triplet", "energy_hartree": -148.21581380117996}
{"row": "uks.camb3lyp.sto3g.forces", "system": "h2_plus", "energy_hartree": -0.5770014799798098, "forces_hartree_per_bohr": [[-7.402354856760148e-19, -1.4201269486104423e-20, -0.07508709740721842], [7.402354856760149e-19, 1.4201269486104423e-20, 0.07508709740721842]]}
{"row": "uks.camb3lyp.sto3g.forces", "system": "o2_triplet", "energy_hartree": -148.2158138011799, "forces_hartree_per_bohr": [[-1.7081968256507224e-16, 2.2602837414135724e-16, -0.14052204333943763], [1.7081968256507786e-16, -2.260283741413668e-16, 0.14052204333944118]]}
{"row": "uks.pbe.def2svp.energy", "system": "h2_plus", "energy_hartree": -0.5969851737988474}
{"row": "uks.pbe.def2svp.energy", "system": "o2_triplet", "energy_hartree": -150.06572511983165}
{"row": "uks.pbe.def2svp.forces", "system": "h2_plus", "energy_hartree": -0.596985173798847, "forces_hartree_per_bohr": [[1.217548540129545e-17, -3.24840442322773e-17, -0.06182123859826494], [-1.2175485401295355e-17, 3.2484044232277176e-17, 0.06182123859826505]]}
{"row": "uks.pbe.def2svp.forces", "system": "o2_triplet", "energy_hartree": -150.06572511983168, "forces_hartree_per_bohr": [[1.3478869274384845e-16, -1.3773982072406602e-16, -0.009308777430483417], [-1.3478869274384697e-16, 1.3773982072407539e-16, 0.009308777430478088]]}
{"row": "uks.pbe0.def2svp.energy", "system": "h2_plus", "energy_hartree": -0.5981682924248235}
{"row": "uks.pbe0.def2svp.energy", "system": "o2_triplet", "energy_hartree": -150.05172825077864}
{"row": "uks.pbe0.def2svp.forces", "system": "h2_plus", "energy_hartree": -0.5981682924248226, "forces_hartree_per_bohr": [[3.983725549822999e-17, -5.240732824283685e-17, -0.05766223349569921], [-3.9837255498230014e-17, 5.240732824283676e-17, 0.05766223349569921]]}
{"row": "uks.pbe0.def2svp.forces", "system": "o2_triplet", "energy_hartree": -150.0517282507788, "forces_hartree_per_bohr": [[2.5010790917912723e-16, 5.135356616877872e-17, 0.03227176766514006], [-2.5010790917913424e-16, -5.135356616877667e-17, -0.03227176766514894]]}
{"row": "uks.camb3lyp.def2svp.energy", "system": "h2_plus", "energy_hartree": -0.593249796417328}
{"row": "uks.camb3lyp.def2svp.energy", "system": "o2_triplet", "energy_hartree": -150.15895498583737}
{"row": "uks.camb3lyp.def2svp.forces", "system": "h2_plus", "energy_hartree": -0.5932497964173273, "forces_hartree_per_bohr": [[3.146074396017564e-17, -2.2233268845646703e-17, -0.05918928426997078], [-3.146074396017554e-17, 2.2233268845646614e-17, 0.05918928426997061]]}
{"row": "uks.camb3lyp.def2svp.forces", "system": "o2_triplet", "energy_hartree": -150.1589549858374, "forces_hartree_per_bohr": [[-6.883182155366427e-17, -2.359848294415272e-16, 0.027711960481726194], [6.883182155367491e-17, 2.3598482944152633e-16, -0.02771196048172797]]}
{"row": "uks.wb97m.def2tzvppd.energy", "system": "wb97m_water_cation", "energy_hartree": -76.00808455990844}
{"row": "uks.wb97m.def2tzvppd.forces", "system": "wb97m_water_cation", "energy_hartree": -76.00808455990853, "forces_hartree_per_bohr": [[-0.011186533639716695, -0.03674205028447819, -0.003825912920509378], [0.047027757574202855, 0.021481943176389295, -0.010286471064988978], [-0.03584122393447653, 0.015260107108076904, 0.014112383985504406]]}
```
