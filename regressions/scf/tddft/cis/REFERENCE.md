# Closed-shell CIS on formaldehyde, methane and water chains

## External oracle

The four JSON files here record PySCF 2.15.1 stdout. From the repository root,
run each channel (`singlet`, `triplet`) with each input below. Coordinates in
`tools/pyscf_oracle/pin_scf.py` are in Å. Both molecules are neutral with
spin zero, Cartesian basis functions and no level shift.

```sh
python tools/pyscf_oracle/pin_scf.py tda --geom "$geom" --basis "$basis" --cart --spin 0 --conv-tol 1e-12 --nstates "$n" --td-conv-tol 1e-9 --td-max-cycle 200 --channel "$channel"
```

| geom | basis | n | roots checked per channel | RHF energy (Ha) |
| --- | --- | ---: | ---: | ---: |
| ch2o-tda | 6-31g* | 208 | 5 | −113.865575118441 |
| ch4 | sto-3g | 20 | 20 | −39.726715311543 |

Five guesses for CH₂O and ten for CH₄ left unconverged roots. Requesting the
full occupied–virtual space gave all positive roots with every convergence
flag true at the same residual tolerance. Ten methane roots would split
singlet roots 9–11 and triplet roots 10–12. The first five formaldehyde roots
end before a resolved gap in each channel. The separate [PySCF 2.14.0
record](../REFERENCE.md) retains its original convergence flags.

## Eight low roots on water chains

[chains.jsonl](chains.jsonl) records the geometry in Å, model and observables
from PySCF 2.15.1 for each neutral, closed-shell chain. Water number w starts
at zero, with O at (4w, 0, 0.1173) and H at (4w, ±0.7572, −0.4692).
Use Cartesian STO-3G and MINAO, at most 200 RHF cycles, energy change
1e-12 Ha, orbital gradient 1e-8 and no additional density test. Each channel
requires all eight PySCF convergence flags within 300 cycles at 1e-9 Ha.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tools.pyscf_oracle.pin_rhf_cis_chains > regressions/scf/tddft/cis/chains.jsonl
python -m benchmarks run --method rhf-cis --tier acceptance --threads 1 --repeats 1 --warmup 0 --timeout 1200 --out build/cis
```

The benchmark compares fresh RHF and both TDA channels against live PySCF.
Absolute limits are 1e-6 Ha for RHF, 1e-4 eV per excitation, 1e-3 for summed
strengths and 1e-5 au² per entry of MᵀM. Rows of M are transition moments
grouped by adjacent gaps up to 1e-6 eV. Triplets must be exactly dark.

PySCF uses `tdscf/_lr_eig.py:eigh`. Atomiverse keeps the lowest gap seeds
within 1e-3 Ha of the kth gap and the k lowest preconditioner entries.
For N pairs, b new directions and m basis vectors, contracting strips of
A with the new columns costs O(N²b) work. Updating VᵀW for W = AV costs
O(Nmb). The basis cap is M = min(N, max(60, seed count + 11k)).
When M < N and the next block could overflow, retain the lowest
min(M−k, max(2k, ⌊M/4⌋)) Ritz vectors. For their orthonormal coefficient
matrix S, A(VS) = WS and Sᵀ(VᵀW)S is diagonal. Rotating both panels costs
O(Nm) per retained root and needs no new integrals. Subspace storage
is O(NM + M²) beyond the transformed tensors. The solve accepts only
when every requested ‖Ax−ωx‖₂ is below 1e-9 Ha.

## Observable and algorithm

PySCF's `tdscf/rhf.py` (`gen_tda_operation`, `TDA.kernel`) applies the
response to the nonsymmetric density D = 2 Cᵥ Zᵀ Cₒᵀ. In
`scf/_response_functions.py`, `_gen_rhf_response` uses J[D] − K[D]/2
for singlets and −K[D]/2 for triplets. Projecting onto occupied–virtual
products gives the real symmetric matrix

    A(ia,jb) = δij δab (εa − εi) + c (ai|bj) − (ij|ab)

with c = 2 or 0 respectively. For methane and formaldehyde the CPU solver builds
A directly from transformed integrals in O(N²) time and storage for N
orbital pairs. It avoids forming A+B and A−B. Dense diagonalization costs
O(N³) and provides complete eigenspaces. Larger spaces retain Davidson.

For unit eigenvector U, PySCF stores X = U/√2, Y = 0. Its
`transition_dipole` and `oscillator_strength` give μ = √2 Σ Uia ⟨i|r|a⟩
in atomic units and f = 2ω|μ|²/3 with ω in Ha. Both vanish for triplets.

## Replay and absolute limits

Configure a CPU HF build with
`-DCMAKE_PROJECT_Atomiverse_INCLUDE="$PWD/regressions/scf/tddft/cis/cis.cmake"`
and build target `verify_cis`. Run from the repository root with NumPy available.

```sh
set -o pipefail
"$build/verify_cis" | python regressions/scf/tddft/cis/check.py
```

With the HF Python extension, molpy and NumPy installed, replay the same
inputs from the repository root. The Python client checks the invalid root
counts, one root, the entire space and the comparison prefix in both channels.

```sh
set -o pipefail
python regressions/scf/tddft/cis/cis.py | python regressions/scf/tddft/cis/check.py
python regressions/scf/tddft/cis/controls.py
```

The client uses Frame, RHF and TDA. Each output row gives the CIS marker,
geometry, channel, RHF energy (Ha), excitation (eV), f and three dipole
components. The comparator checks RHF within 1e-6 Ha, sorted energies within
1e-4 eV and strengths within 1e-3. Reference adjacent gaps ≤ 1e-6 eV define
groups. Align the whole moment matrix by orthogonal Procrustes (one sign
for a singleton) within 1e-5 a.u. per component. For a multiplet also compare
MᵀM within 1e-5 a.u.² per component and summed f within 1e-3. These are
invariant under orthogonal rotations of the states. Triplets must be exactly
dark. For CH₂O also check the three historical singlet pins, f₁ < 1e-3 and
μ₃z² ≥ 0.99 |μ₃|².

As a negative control change the triplet coefficient in
`OrbitalHessian::dense_A` to 2 in an isolated build. Both singlet cases
must still pass and both triplet spectra must fail despite zero moments.

## Dense CUDA replay

Enable CUDA and HF with the same CMake include above. Build both
`verify_cis` and `verify_cis_cuda`. The CPU client tightens the RHF orbital
residual to 1e-13. At 1e-11 the DIIS orbital gaps still affect the weak
methane transitions. The CPU energy threshold and CUDA density residual
threshold are both 1e-12. The CUDA client disables nuclear gradients. In the
single precision build both clients round the input coordinates to the
device Frame's FP32 storage before RHF. Electronic arithmetic remains FP64
and the comparisons use the original PySCF pins and limits.

```sh
"$build/verify_cis" > cpu.out
"$build/verify_cis_cuda" | python regressions/scf/tddft/cis/check.py --cpu cpu.out
```

This checks each client against PySCF and compares the two at 1e-9 relative
for RHF and excitation energies. For groups with PySCF dipole matrix
Frobenius norm ≥ 1e-10 a.u., the same relative limit applies to the
Frobenius errors of aligned moments and MᵀM (each divided by the CPU
matrix norm) and the summed strength. Below that floor only the absolute
limits apply to singlet properties. Triplets remain exactly dark.
Run `python regressions/scf/tddft/cis/controls.py` to check rotation
invariance and rejection of a weak strength perturbation.

Both clients reject −1, 0 and m+1 roots with `std::invalid_argument`, then
reuse the same solver for one root, all m roots and the comparison prefix.

For a negative control, include the direct slab for triplets
in both the transform and scatter. Only the triplet spectra should fail.

The CUDA method retains the converged device C, orbital energies, AO ERIs
and shell data when standalone RHF releases its stream. A subsequent TDA
call owns one stream for all contractions, diagonalization and projection.
For each occupied i a GEMV contracts the first AO index. The remaining
three contractions use GEMM, batching the middle contraction over the last
AO index. The same first contraction feeds the direct (a,j,b) and exchange
(j,a,b) slabs. Each thread writes one lower triangle element with row
a·o+i and column b·o+j. Triplets omit the direct transform. This costs
O(n⁵) work for n AOs and O(n³ + m²) extra space for m orbital pairs,
in addition to the resident AO ERIs and the dense eigensolver workspace.
The symmetric eigenproblem costs O(m³). The limit is m ≤ 512.

For singlets each Cartesian AO pair uses the raised overlap
S(a+e_d,b) + A_d S(a,b) with the original contraction normalization.
The three occupied–virtual projections use the same row ordering as A,
so one multiplication by √2 Uᵀ yields all requested moments. Only the
requested roots, their properties and solver status return to the host.
Spherical transforms and larger iterative solves are outside this replay.
