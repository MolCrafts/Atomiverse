# Positional UPF v1: a non-diagonal Si₂ operator

`qe.json` contains eight independent Quantum ESPRESSO 7.6 `pw.x`
(`/usr/local/bin/pw.x`, QEF/q-e `qe-7.6`, `9f93dde`) pins, keyed
`<mesh>-<encoding>-<variant>`: mesh `gamma` (`gamma.in`) or `k222`
(`k222.in`), encoding `v1` (positional) or `xml`, variant `coupled` or
`diagonal`. The producing Tack job was `c-b5fab0b6-935`
(`pw-nc-upf-v1-cuda-implement1`). Each entry records SHA-256 for the input,
UPF and output and one-based output line numbers (the stress line is the
heading before its three rows). `tools/qe_oracle/pin_nc_upf_v1.py capture`
also checks the UPF against the MD5 printed by QE. The XML pins equal the v1
pins at QE print precision; they document that the two encodings define the
same operator.

## Operator and provenance

The parent `tests/data/pw/Si_lda_nc.upf` is D. R. Hamann's ONCVPSP 3.3.0
scalar Si PZ potential, not a PBE-generated potential. The original XML
information block contains its generation input. Both engines explicitly
use PBE for the calculation. `tools/qe_oracle/nc_upf_v1_fixtures.py [dir]` reads only the parent
and regenerates all four UPFs (the generated files still name it
`fixtures.py`). Only the two v1 files are archived here; the XML files are
identified by their sha256 in `qe.json`.

The six projectors are three same-angular-momentum pairs with 196 samples
each, and the parent D is diagonal. For the s pair only, write

```
R = [ 3 -4 ] / 5       B' = B R       D' = Rᵀ D R
    [ 4  3 ]
D'12 = D'21 = 12 (D22 - D11) / 25
```

This takes linear work in the two radial columns and constant work for the
2 × 2 block. Since R is orthogonal, B′D′B′† = BDB†. XML stores the full
matrix and zero tails; v1 stores only nonzero upper-triangle entries and
the exact prefixes. The diagonal control deletes *only* D′12 and D′21.
For C = B′†Ψ the deleted term is 2 D′12 Re(C₁* C₂) per band before
k-point and occupation weighting. It contributes to both derivatives;
the control is a separate self-consistent calculation, not a subtraction
from a frozen band energy.

The record layout follows QEF/q-e `qe-7.6` (`9f93dde`),
`upflib/read_upf_v1.f90`: `read_pseudo_header`, `read_pseudo_mesh`,
`read_pseudo_local`, `read_pseudo_nl`, `read_pseudo_pswfc`, and
`read_pseudo_rhoatom`. See also `upflib/init_us_1.f90:init_us_1` and
`PW/src/{add_vuspsi,force_us,stres_us}.f90` (Γ and general-k applications,
forces and stress). The reader streams radial records in file order and
expands sparse D symmetrically once. For M mesh samples, W orbitals, P
projectors with supports Kᵢ, this takes O((4+W)M + ΣKᵢ + P²) work and
storage. Only Vlocal and D are halved from Ry to Ha. The shared NC owner
retains Bohr r and rab, r p, r R, and 4πr²ρ unchanged.

## Inputs and run

`gamma.in` and `k222.in` differ only in the k mesh (Γ or all eight unshifted
points), without symmetry or inversion reduction. Skew cell and displaced
positions in Å; six bands, 48/192 Ry cutoffs, 42³ FFT grids, Fermi–Dirac
width 0.02 Ry, mixing 0.2, at most 200 steps, both thresholds 1e-11. QE
reads the deck's UPF as `Si.upf`.

`case.h` holds the same problem for both backends (`cpu.cpp`, `cuda.cu`):
`<exe> <coupled|diagonal> <1|2>`, run from the repository root, prints one
JSON record with `case`, `energy` [Ha, including −TS], six atom-major
`forces` [Ha/Bohr] and six `stress` [eV/Å³, xx yy zz xy xz yz]. Gate:

```sh
python3 tools/qe_oracle/pin_nc_upf_v1.py check native.json regressions/pw/nc-upf-v1/qe.json
```

Every component within 1e-5 Ha, 1e-4 Ha/Bohr and 2e-3 eV/Å³
(`pin_nc_upf_kb_force.LIMITS`). To repin one entry, run `pw.x -in gamma.in`
(or `k222.in`) with a fresh `scratch/` and the UPF as `Si.upf`, then
`pin_nc_upf_v1.py capture --case <key> --input … --upf Si.upf --output pw.out
--json qe.json`.

## Oracle sensitivity

Coupled minus diagonal (QE), larger than every gate, so the off-diagonal D
term is resolved in each observable family:

| Mesh | ΔF_total (Ha) | Δforce on atom 1 (Ha/Bohr; atom 2 opposite) | Δstress (eV/Å³) |
| --- | ---: | --- | --- |
| Γ | −0.53735843 | +0.002837615, −0.025582060, −0.018987755 | +0.07618689, +0.00259839, −0.00585601, −0.00233212, −0.00058303, +0.01774615 |
| 2³ | −0.53390313 | −0.000585085, −0.016800690, −0.020683580 | +0.04763127, +0.01384765, +0.00643169, −0.00586244, +0.00155628, +0.00741963 |
