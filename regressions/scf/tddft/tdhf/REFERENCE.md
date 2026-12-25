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
done
```

Both channels return the full occupied–virtual dimension in positive,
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
