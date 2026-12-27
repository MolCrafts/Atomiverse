# scf/roks

The archived C++ cases are `roks-o2-sto3g.cpp` and `roks-grad-o2-sto3g.cpp`.
The live Python comparison is `benchmarks/scf/bench_roks.py`.

## Python verification against PySCF 2.15.1

```bash
python tools/pyscf_oracle/pin_scf.py roks --geom o2 --basis sto-3g --cart --charge 0 --spin 2 --xc LDA,VWN --conv-tol 1e-12 --grad
```

```json
{"pyscf":"2.15.1","converged":true,"nao":10,"e_tot_ha":-147.19371544851825,"multiplicity":3.0,"s2":2.0,"grad_ha_bohr":[[3.5366301935779944e-16,2.8056098007701273e-16,0.16292653404646806],[-2.691128363853568e-16,-4.175056078368739e-16,-0.16292653404647517]]}
```

For both `run(frame)` and `forces(frame)`, compare `energy()` within 1e-6 Ha.
Multiply electronic forces by Bohr in Å divided by Hartree in eV and compare
with the **negative** default-response gradient within 2e-5 Ha/Bohr per
component. Require each net force component below 1e-8 Ha/Bohr and absolute
determinant spin contamination at most 1e-10. The live rows use full grid
response with tighter 1e-8 Ha and 1e-6 Ha/Bohr bounds.

PySCF couples the spin potentials from `dft/roks.py:get_veff` through
`scf/rohf.py:get_roothaan_fock`. Its gradient uses the physical spin Focks
in `grad/rohf.py:make_rdm1e`. Atomiverse checks the actual occupied orbital
overlap through `spin_contamination()`, Nβ − ‖Cα,occᵀ S Cβ,occ‖².

## O2 triplet ROKS/LSDA/STO-3G — reference values

### Literature

- C. C. J. Roothaan, *Self-Consistent Field Theory for Open Shells of
  Electronic Systems*, Rev. Mod. Phys. **32**, 179 (1960),
  DOI [10.1103/RevModPhys.32.179](https://doi.org/10.1103/RevModPhys.32.179) —
  single effective Fock for open shells; the spin-purity identity
  ⟨S²⟩ = S(S+1) this case asserts.
- M. F. Guest & V. R. Saunders, Mol. Phys. **28**, 819 (1974) — coupling
  coefficients used by PySCF's canonical Roothaan Fock
  (`get_roothaan_fock`), shared by this engine's `RohfCoupleStage`.
- T. Tsuchimochi & G. E. Scuseria, *Communication: ROHF theory made simple*,
  J. Chem. Phys. **133**, 141102 (2010),
  DOI [10.1063/1.3503173](https://doi.org/10.1063/1.3503173) — constrained-UHF
  reading of restricted open-shell (ROKS is the KS analogue).
- Slater exchange + VWN5 correlation (Atomiverse `XCType::LSDA`); matches
  PySCF `xc="LDA,VWN"` / `lda_x,lda_c_vwn` for this system.

### Pinned oracle (PySCF 2.14.0, run offline 2026-07-23)

```bash
## tools/setup_pyscf_env.sh  # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py roks \
    --geom o2 --basis sto-3g --spin 2 --xc LDA,VWN --conv-tol 1e-12
```

```python
import pyscf
from pyscf import gto, dft
mol = gto.M(atom="O 0 0 0; O 0 0 1.2075", basis="sto-3g",
            spin=2, cart=True, unit="Angstrom")
mf = dft.ROKS(mol); mf.xc = "LDA,VWN"; mf.conv_tol = 1e-12
mf.kernel()          # -147.193715448518 Ha
mf.spin_square()     # (2.0, 3.0)
```

| Quantity | Pin | Tolerance |
|---|---|---|
| E(ROKS-LSDA, O2, (9,7), STO-3G cart) | −147.193715448518 Ha | 1e-6 Ha |
| ROKS ⟨S²⟩ − S(S+1) | 0 (analytic identity) | 1e-10 |


## Reference — O₂ triplet ROKS/LSDA/STO-3G nuclear gradient

Oracle protocol: `docs/tutorial/appendix-pyscf-oracle.md` (external run, pinned).
Energy sibling: `regressions/scf/roks` (same O₂ geometry/basis/functional).
ROHF gradient sibling: `regressions/scf/rohf` (same geometry; HF W path).

| Field | Value |
|---|---|
| Geometry (Å) | O(0, 0, 0); O(0, 0, 1.2075) |
| Basis | STO-3G (Cartesian) |
| Method | ROKS(9,7) / LSDA (`XCType::LSDA` ≡ PySCF `LDA,VWN`) |
| Spin | triplet, ⟨S²⟩ = 2 exactly |
| Convergence | `conv_tol = 1e-12` |
| PySCF version | 2.14.0 |
| Observable | analytic nuclear forces [Ha/Bohr] |
| Tolerance | element-wise **2e-5** Ha/Bohr (nominal 1e-5; see residual note); translational invariance 1e-8 Ha/Bohr |

### Pinned oracle (offline, 2026-07-23)

```bash
## tools/setup_pyscf_env.sh  # once
~/work/.x86_64/bin/python tools/pyscf_oracle/pin_scf.py roks \
    --geom o2 --basis sto-3g --spin 2 --xc LDA,VWN --conv-tol 1e-12 --grad
```

```python
import pyscf
from pyscf import gto, dft
mol = gto.M(atom="O 0 0 0; O 0 0 1.2075", basis="sto-3g",
            spin=2, cart=True, unit="Angstrom")
mf = dft.ROKS(mol); mf.xc = "LDA,VWN"; mf.conv_tol = 1e-12
mf.kernel()                          # -147.193715448518 Ha
g = mf.nuc_grad_method().kernel()    # pin below
```

| Quantity | Pin | Tolerance |
|---|---|---|
| E(ROKS-LSDA, O2, (9,7), STO-3G cart) | −147.193715448518 Ha | 1e-6 Ha (energy sibling) |
| ∂E/∂z [atom 0] | **+0.16292653404646806** Ha/Bohr | 1e-5 Ha/Bohr |
| ∂E/∂z [atom 1] | **−0.16292653404646806** Ha/Bohr | 1e-5 Ha/Bohr |
| ∂E/∂x, ∂E/∂y | ~0 (homonuclear diatomic on z) | 1e-5 Ha/Bohr |

Homonuclear diatomic along z → equal-and-opposite z-forces; x/y ~ machine zero.

### Residual vs PySCF analytic

PySCF 2.14.0 `nuc_grad_method` analytic and central FD of the same PySCF
energy (h = 1e-4 Bohr, atom 0 z) differ by **1.004e-5 Ha/Bohr** on this
system (LDA grid-response). Atomiverse analytic matches the **FD** value to
~7e-9 Ha/Bohr and sits 1.005e-5 from the PySCF analytic pin. Gate is therefore
2e-5 (still fails a wrong W by ≥1e-1 as on the ROHF sibling).

### Why this is a true ROKS gradient test

ROKS reuses the unrestricted KS electronic gradient (J + hybrid K + XC grid)
on the split-occupation α/β densities from one spatial MO set. The
ROKS-specific piece is the energy-weighted density (same as ROHF):

    W = O_a · F_a · O_a + O_b · F_b · O_b

with **KS spin Focks** F_σ (not the Roothaan effective Fock, not Σ ε_i C Cᵀ).
A naive W from effective-Fock eigenvalues is wrong by a large factor on this
geometry (same pathology as ROHF). The pin discriminates the Lagrangian.

Literature: PySCF `pyscf/grad/rohf.py` (`make_rdm1e`) + `pyscf/grad/uks.py`
(`grad_elec`); Roothaan, *Rev. Mod. Phys.* **32**, 179 (1960); Johnson,
Gill, Pople, *J. Chem. Phys.* **98**, 5612 (1993) (KS XC grid gradient).

### Performance (fair wall vs PySCF)

Gate: `T_atv_median / T_pyscf_median ≤ 10` (median of ≥3 runs).

```bash
## after build
export PATH="$HOME/work/.x86_64/bin:$PATH"
export LD_LIBRARY_PATH="$LIBRARY_PATH:${LD_LIBRARY_PATH:-}"
python tools/pyscf_oracle/fair_bench.py --method roks_grad --geom o2 \
    --basis sto-3g --spin 2 --xc LDA,VWN --repeat 3 -- \
    ./build/regressions/reg_roks-grad-o2-sto3g
```

| Side | Median wall (s) | Notes |
|---|---|---|
| PySCF `dft.ROKS` + `nuc_grad_method` | **0.1767** | SCF + analytic grad; n=3 |
| Atomiverse `reg_roks-grad-o2-sto3g` | **0.1974** | SCF + analytic grad; n=3 |
| ratio `T_atv / T_pyscf` | **1.117** | within_10x=true (max 10) |

Measured 2026-07-23 on login node (OMP_NUM_THREADS=4, OMP_PROC_BIND=close):

```json
{"atv_median_s": 0.1974, "pyscf_median_s": 0.1767, "ratio_atv_over_pyscf": 1.117, "within_10x": true}
```
