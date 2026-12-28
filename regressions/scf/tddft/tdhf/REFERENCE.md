# Closed-shell RHF linear response

## External reference

PySCF 2.15.1, neutral closed shells, Cartesian basis functions, coordinates in
angstrom. The named inputs in `tools/pyscf_oracle/pin_scf.py` match the public
Frame replay in `tdhf.cpp`. The JSON files are the program output. From the
repository root, regenerate them with

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
pin_tdhf() {
    python tools/pyscf_oracle/pin_scf.py tdhf --geom "$1" --basis "$2" \
        --cart --spin 0 --conv-tol 1e-12 --nstates "$3" --td-conv-tol 1e-10 \
        --td-max-cycle 200 --channel "$4" \
        > "regressions/scf/tddft/tdhf/$1-$4-$3.json"
}
for channel in singlet triplet; do
    pin_tdhf ch2o-tda '6-31g*' 208 "$channel"
    pin_tdhf ch4 sto-3g 20 "$channel"
    pin_tdhf water3 '6-31g*' 630 "$channel"
done
pin_tdhf znh2 def2-tzvppd 3 singlet
```

For the first three molecules both channels return the full occupied–virtual dimension in positive,
metric-normalized roots. This checks for missing modes and lets the replay
verify that the eight-root formaldehyde prefix ends between multiplets.
Compare all 20 methane roots. The [older pins](../REFERENCE.md) independently
fix the first three formaldehyde singlets and the TDA first root.

PySCF's `tdscf/rhf.py` supplies `TDHF.kernel`, `transition_dipole`,
`oscillator_strength` and the spin-specific `gen_tdhf_operation`.
Multiply PySCF amplitudes by √2 for the unit metric. For
P = X + Y and Q = X − Y, the upper minus lower block of the residual of
the PySCF operation gives r+ = (A + B)P − ωQ. Their sum gives
r− = (A − B)Q − ωP. The full norm is √((‖r+‖² + ‖r−‖²)/2).
Divide by ‖(X,Y)‖ for the scale-independent residual. At debug level,
Atomiverse reapplies the two orbital Hessian products to each solved pair
independently of the eigensolver, costing O(k m²) for k roots and m pairs.

## Public replay

Configure an HF build with
`-DATV_BUILD_HF=ON -DCMAKE_PROJECT_Atomiverse_INCLUDE="$PWD/regressions/scf/tddft/tdhf/tdhf.cmake"`.
The client is separate from CTest. It uses a 1e-13 RHF gradient tolerance
to resolve virtual orbital gaps.

```bash
cmake --build "$build" --target verify_tdhf
ATV_LOG_LEVEL=debug "$build/verify_tdhf" > cpu.log
python regressions/scf/tddft/tdhf/check.py < cpu.log
```

- RHF total energy within 1e-6 Ha, excitation energies within 1e-4 eV.
  The first formaldehyde singlet falls from 0.171581500059 Ha in TDA to
  0.165369739863 Ha in TDHF. It stays dark (f < 1e-3). The third is bright
  and z-polarized.
- Length-gauge moments within 1e-5 a.u. per component after sign or orthogonal
  alignment. Group adjacent roots within 1e-6 eV, compare their moment Gram
  matrices within 1e-5 a.u.² and summed strengths within 1e-3. Check each
  f = (2/3)ω|μ|² with ω in Ha. Triplet moments and strengths vanish exactly.
- Every metric differs from one by at most 1e-10. Each coupled, full and scaled
  residual must be below 1e-9 Ha, including the complete-root requests.
- For a second FP64 replay, pass `--cpu cpu.log` and supply its log on stdin.
  Relative tolerance is 1e-9 for energies and bright group properties.
  Groups with oracle moment norm below 1e-10 a.u. use the absolute gates.
- Negative controls replace both dense blocks by their average (B = 0),
  or multiply reconstructed Y by 1.1. The first breaks the spectrum and
  coupled equations. The second breaks the metric.

## Unstable triplet

For stretched H₂ the response space has one pair. Applying PySCF's
triplet operator to (1,1) directly gives the curvature in its upper block.
The replay requires an instability error before any roots are returned.

```python
import pyscf
from pyscf import gto, scf, tdscf
mol = gto.M(atom="H 0 0 0; H 0 0 1.5", unit="Angstrom", basis="sto-3g", cart=True, verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
assert mf.converged
vind, _ = tdscf.rhf.gen_tdhf_operation(mf, singlet=False)
print("PySCF", pyscf.__version__, "triplet A+B (Ha)", vind([[1., 1.]])[0, 0])
```

```text
PySCF 2.15.1 triplet A+B (Ha) -0.20924716286523803
```

## Cartesian GPU reduction

The PySCF reference uses `tdscf/rhf.py::_gen_tdhf_operation` and
`scf/_response_functions.py::_gen_rhf_response`. Its real eigensolver
is `tdscf/_lr_eig.py::real_eig`. The equivalent symmetric reduction here
uses the retained RHF coefficients, eigenvalues and AO integrals. With
p = a·o + i and q = b·o + j, transform OVOV and OOVV in batches over
occupied indices. Read J = (ia|jb) and L = (ib|ja) from OVOV and
K = (ij|ab) from OOVV. Add the orbital gaps on the diagonal of both
M+ = Δ + cJ − K − L and M− = Δ − K + L, with c = 4 for singlets and
zero for triplets.

Diagonalize M− once as UΛUᵀ and scale columns to obtain S = U√Λ and
S⁻ᵀ = U/√Λ. Since SSᵀ = M−, an orthonormal eigenvector z of
SᵀM+S with eigenvalue ω² gives P = Sz/√ω and Q = √ω S⁻ᵀz.
Substitution gives M+P = ωQ, M−Q = ωP and PᵀQ = 1.
The singlet dipole is √2 RᵀP for occupied–virtual position integrals R.
Triplets are dark. Reapply the original blocks before publishing any
roots. Reject λ_min ≤ 1e-10 Ha, ω² ≤ 1e-10 Ha², failed solves and
violations of the metric or residual bounds above.

Both spectra use cuSOLVER divide and conquer with the same dense
workspace. This avoids polling a convergence scalar after each Jacobi
sweep. It trades the smaller projected Davidson problem for full spectral
checks and matrix products across the entire response space.
For n basis functions and m pairs, transformation costs O(n⁵),
the eigensystems O(m³), and storage O(n⁴ + m²). The CPU uses the same
dense reduction for complete spectra, since a Davidson basis seeded with
every root already spans the full space. For partial spectra it uses Davidson
above 512 pairs. The asymmetric water trimer (57 Cartesian functions,
15 occupied, 42 virtual) checks its isolated first root in both channels.
The full PySCF pin records the next gap as well.

Configure the replay with CUDA and HF enabled using the same project
include as the CPU commands above. Run both executables from that build
so their stored geometries match.

```bash
cmake --build "$build" --target verify_tdhf verify_tdhf_cuda
ATV_LOG_LEVEL=debug "$build/verify_tdhf" > cpu.log
ATV_LOG_LEVEL=debug "$build/verify_tdhf_cuda" > cuda.log
python regressions/scf/tddft/tdhf/check.py --cpu cpu.log < cuda.log
```

### Cartesian g-shell probe

The CUDA replay additionally requires the first three singlets of bent
ZnH₂ (119 Cartesian AOs, 16 occupied). PySCF starts from all 1,648 pair
directions. The checker compares each dipole up to an overall sign and
each oscillator strength with the PySCF pin at the bounds above. The
primitive check uses the sixth Gaussian moment for ⟨xxxx|x|x⟩ and the
eighth moment for ⟨zzzz|z|zzzz⟩ centered at z = 1. Raising the left
power through five against a right power of four needs 6 × 5 entries.

The shared CPU comparison covers formaldehyde, methane and the water
trimer. To reproduce the separate CPU ZnH₂ convergence check, run
`verify_tdhf --znh2` and pass `--znh2` to the checker as well. The CPU
RHF gradient failed to reach 1e-13 for this basis even after 1,200
iterations. The ZnH₂ evidence here is against PySCF only.

## Python replay

With an HF-enabled Python installation, run from the repository root in Bash.

```bash
set -o pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
d=regressions/scf/tddft/tdhf
python "$d/tdhf.py" --prefix
ATV_LOG_LEVEL=debug python -u "$d/tdhf.py" 2>&1 | python "$d/check.py"
```

The replay uses Cartesian RHF with energy tolerance 1e-12 Ha, gradient
tolerance 1e-13 and at most 200 iterations. The separate three-root
formaldehyde run compares both channels against the complete PySCF pins
(1e-4 eV) and the eight-root request (1e-9 eV). Keeping it separate preserves
the diagnostic order of the C++ replay. The second command checks the same
spectra, moments, strengths, metrics and residuals as the native replay.
It also checks the CIS energy ordering and rejects the stretched H₂ triplet.

## Restarted water chains

The archived `chains.jsonl` records one positive singlet per neutral chain
from PySCF 2.15.1. Repeat the water at (0, 0, 0.1173) and
(0, ±0.7572, −0.4692) Å at 4 Å intervals along x. The chains of 20, 24 and 26 waters
give 4,000, 5,760 and 6,760 occupied–virtual pairs in Cartesian STO-3G.
All RHF solves start from MINAO with energy and gradient tolerances of
1e-12 and at most 200 cycles. Regenerate from the root with PySCF on PATH.

```bash
set -eo pipefail
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
for n in 20 24 26; do
    python tools/pyscf_oracle/pin_scf.py tdhf --geom water-chain$n \
        --basis sto-3g --cart --spin 0 --conv-tol 1e-12 --nstates 1 \
        --td-conv-tol 1e-10 --td-max-cycle 300 --channel singlet |
        python -c 'import json,sys; print(json.dumps(json.load(sys.stdin), allow_nan=False))'
done > regressions/scf/tddft/tdhf/chains.jsonl
```

PySCF's `tdscf/rhf.py` supplies the response and initial guesses.
Its `tdscf/_lr_eig.py:real_eig` drops dependent corrections. The pin sets
the squared dependence cutoff to 1e-26 because the default stopped with
an unconverged root. The pin requires PySCF convergence and scales both
amplitudes by √2 for a unit metric. With Atomiverse installed, run

```bash
ATV_LOG_LEVEL=debug python regressions/scf/tddft/tdhf/chains.py
```

Compare the first singlet within 1e-6 Ha after dividing the eV result by
27.211386245988. Look for `RPA restart=` and the final independent metric
and residual checks. The response tolerance is 1e-9 Ha on each equation.

For a trial panel V, cache both products W± = (A±B)V. Write P and Q for
their symmetric projections. If Q½ P Q½ z = ω² z, the coordinates of X+Y
and X−Y are c = Q½ z / √ω and d = Q⁻½ z √ω. Expand several low modes
together because a converged neighbour can hide a lower state. For a
single root, expand up to four modes while retaining up to 16 at restart.
With 32 retained vectors this allows 12 full blocks of eight corrections
before restart. Expanding eight modes allowed only six blocks and the
26-water chain exhausted 300 iterations. Before a
correction block would overflow, orthogonalize the low c and d columns,
then nearby modes, to form S. The new panels VS and W±S preserve both
actions by linearity and preserve cᵀd because the retained span contains
both coordinates. Rebuild both projections. For n pairs, m trial vectors
and r retained columns this rotation costs O(nmr) and the panels use
O(nm) storage. A block of b fresh products costs O(n²b), with integral
loads shared between both signs and the b columns.
