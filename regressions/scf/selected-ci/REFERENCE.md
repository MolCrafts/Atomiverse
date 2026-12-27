# Variational selected CI on hydrogen clusters

The external reference is PySCF 2.15.1 in double precision. The input
[deck](../../../tools/pyscf_oracle/inputs/selected_ci.json) gives Cartesian
coordinates in Å, the STO-3G basis, neutral singlet sector and pairs of
selection and pruning cutoffs in replay order. H₂ uses the 0.74 Å
[multireference geometry](../multireference/REFERENCE.md).

## Pin

Run from the repository root with PySCF installed.

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python tools/pyscf_oracle/pin_selected_ci.py tools/pyscf_oracle/inputs/selected_ci.json
```

The archived [stdout](pyscf.jsonl) has seven lines per molecule. The first
contains the canonical RHF coefficients in AO-by-MO order, orbital energies,
the transformed core Hamiltonian and chemist ERIs, nuclear energy, electron
counts and two independent full-space controls. PySCF's direct_spin1.FCI
and selected_ci.kernel_fixed_space with all strings must agree within
1e-10 Ha. The following six lines give the adaptive solver's settings,
total energy, residual, sorted strings, normalized coefficients and shapes
returned by the original enlarge_space. Bit zero denotes the lowest MO.
The exhaustive flag compares both string lists to complete enumerations.

| PySCF 2.15.1 output line | System | Selection | Pruning | Final dimensions | Total (Ha) |
| --- | --- | --- | --- | --- | --- |
| 2 | H2 | 0.1 | 0.01 | 1 × 1 | -1.1167593073964255 |
| 3 | H2 | 0.008 | 0.0001 | 2 × 2 | -1.137283834488502 |
| 4 | H2 | 0.002 | 0.0001 | 2 × 2 | -1.137283834488502 |
| 5 | H2 | 0.001 | 0.0001 | 2 × 2 | -1.137283834488502 |
| 6 | H2 | 0.0001 | 1e-05 | 2 × 2 | -1.137283834488502 |
| 7 | H2 | 0 | 0 | 2 × 2 | -1.137283834488502 |
| 9 | H6 | 0.1 | 0.01 | 1 × 1 | -3.306001832504867 |
| 10 | H6 | 0.008 | 0.0001 | 15 × 15 | -3.3715051942346737 |
| 11 | H6 | 0.002 | 0.0001 | 20 × 20 | -3.37220348487131 |
| 12 | H6 | 0.001 | 0.0001 | 20 × 20 | -3.37220348487131 |
| 13 | H6 | 0.0001 | 1e-05 | 20 × 20 | -3.37220348487131 |
| 14 | H6 | 0 | 0 | 20 × 20 | -3.37220348487131 |
| 16 | H8 | 0.1 | 0.01 | 1 × 1 | -4.380990039389951 |
| 17 | H8 | 0.008 | 0.0001 | 31 × 31 | -4.469299583509893 |
| 18 | H8 | 0.002 | 0.0001 | 48 × 48 | -4.471258484809058 |
| 19 | H8 | 0.001 | 0.0001 | 67 × 67 | -4.471907995362623 |
| 20 | H8 | 0.0001 | 1e-05 | 70 × 70 | -4.471920191984144 |
| 21 | H8 | 0 | 0 | 70 × 70 | -4.471920191984144 |

At selection 0.001 Ha and pruning 0.0001 the H₈ trace grows from 51 to
67 strings per spin and stabilizes below the exhaustive 70. Zero cutoffs
reach complete spaces for all three inputs. Pruning can raise the energy
between macrocycles.

## Method

PySCF's `fci/selected_ci.py` functions `kernel_float_space` and
`enlarge_space`, `fci/direct_spin1.py` function `absorb_h1e` and
`lib/mcscf/select_ci.c` function `SCIselect_strs` define the selection.
For electron count N use

\[
 f_{pq}=(h_{pq}-\tfrac12\sum_i g_{piiq})/N,\qquad
 G_{pqrs}=\tfrac12(g_{pqrs}+\delta_{pq}f_{rs}+\delta_{rs}f_{pq}).
\]

Keep rows and columns whose Euclidean norm w exceeds the pruning cutoff.
For each retained string admit a single when
\(w\max_{rs}|G_{airs}|\) exceeds the selection cutoff. For
\(i<N_\sigma\le a\), admit the ordered double with occupied
\(j<i\) and virtual \(b>a\) when \(w|G_{aibj}|\) exceeds that cutoff.
Sort and deduplicate each spin separately. Only retained intersections
carry old amplitudes into the new product.

The native matrix-free action uses physical h and g. A one- or two-body
operator changes at most two spin orbitals. Within each spin, store signed
single and double links and its diagonal. Add opposite-spin Coulomb terms
for spectators and contract pairs of signed single links for simultaneous
alpha and beta substitutions. These cases exhaust the projected operator
\(P H P\). Nuclear repulsion is added once after diagonalization.
For A and B selected strings, link construction scans
\(O(A^2+B^2)\) string pairs. For at most L singles and D doubles per
string and k occupied orbitals per spin, each action costs
\(O(AB(D+kL+L^2+1))\). Davidson stores two arrays of at most m vectors
at the configured product capacity, plus a projected matrix of order m.
The 56-orbital limit keeps intermediate binomial products within signed
64-bit arithmetic. Exceeding the configured string capacity throws.

## Public replay

Build [check.cpp](check.cpp) as a C++20 client linked to the HF-enabled
`atomiverse` target. It calls `SelectedCI{rhf}.run(frame)` and separately
reconstructs diagnostic integrals from the returned orbitals. Run the
following from the repository root with the client on PATH.

```sh
python - <<'PY' > selected-ci.in
import json
deck = json.load(open("tools/pyscf_oracle/inputs/selected_ci.json"))
for xyz in deck["hydrogen"].values():
    for select, prune in deck["cutoffs"]:
        print(len(xyz), select, prune, *sum(xyz, []))
PY
check_selected < selected-ci.in > selected-ci.out
python regressions/scf/selected-ci/compare.py < selected-ci.out
```

Both RHF and the final Davidson solve use 1e-12 Ha energy tolerance.
Require absolute total energy error at most 1e-8 Ha, residual norm at
most 1e-6 Ha, variational ordering within the energy tolerance and exact
ordered spin masks. The zero-cutoff H₂ total must match native dense FCI
within 1e-12 Ha. Resolve MO signs from the cross overlap, apply each
occupied phase to the corresponding determinant and align the isolated
ground state's global sign. Cross overlap, transformed integrals and
amplitudes use 1e-6 absolute tolerance and vector normalization uses
1e-12. The comparison prints system, selection threshold, dimensions,
macrocycles, Hamiltonian applications, energy error, residual norm and
maximum coefficient error.

## Device replay

Compile the same client as CUDA C++20 and link it to the HF-enabled
`atomiverse` target. For example, set the source's CMake `LANGUAGE` property
to `CUDA`. Use the input and comparator above. In this mode the client runs
the CPU and CUDA public methods on each geometry, checks the sorted spin
masks and requires relative energy agreement within 1e-9. The comparator
uses the CUDA orbitals for the phase alignment. The client prints elapsed
seconds for each pair of calls to standard error, including setup and retrieval.

The device method reads the converged RHF coefficients directly. Regard the
fastest remaining AO index of the tensor as a matrix row. Each GEMM
\(B=A^T C\) contracts that index and places the transformed index last.
Two rotations of the core and four of the ERIs restore chemist ordering,
using \(O(n^5)\) work and \(O(n^4)\) storage for n spatial orbitals.
Only the selection bounds absorb the one-body term.

For spin capacity S and \(L=k(n-k)\), each retained string emits at most
\(1+L+\binom{k}{2}\binom{n-k}{2}\) keys. An exclusive scan assigns disjoint
segments. Sorting and selecting unique 64-bit masks takes linear work in
the reserved key count for fixed key width. The all-ones sentinel lies
above every physical mask. Remapping uses binary search and copies only
retained intersections. A warp compacts each signed link row by excitation
rank, then a warp per determinant gathers the same four Slater–Condon
contributions as the CPU method. The projected operator is never stored
as a determinant-by-determinant matrix.

Two nested conditional graph loops control the adaptive space and Davidson
iterations. For a projection of order m, pad the unused diagonal above
the maximum absolute row sum of the active block, an upper bound on every
active eigenvalue. The lowest eigenpair therefore belongs to the active
block. Two passes of block Gram–Schmidt use zero inactive basis columns.
The projection costs \(O(S^2 m + m^3)\) per iteration including the Jacobi
solve, with \(O(S^2 m)\) vector storage. At restart the normalized Ritz
state seeds the next subspace. Only the final retrieval adds nuclear energy.

## Python replay

With the HF extension and molpy installed, use the same native output as above.

```sh
python regressions/scf/selected-ci/replay.py < selected-ci.out
```

For CUDA 12.4 or later, use the output from the CUDA build of the client
so that orbital diagnostics and Python results come from the same backend.

```sh
check_selected < selected-ci.in > selected-ci-cuda.out
python regressions/scf/selected-ci/replay.py --backend cuda < selected-ci-cuda.out
```

The CUDA replay passes a fresh `CudaRHF` to `SelectedCI` and compares each
total to the public CPU result at 1e-9 relative tolerance. Both replays
require rejection of a corrupted alpha mask and a zeroed amplitude on H₂.
They also swap the H₈ selection and pruning thresholds (0.008, 0.0001)
and require the resulting state to fail comparison.

By default the replay runs a fresh public `SelectedCI(RHF(...)).run(frame)` for each
deck entry. It checks the correlation identity and the Frame energy in eV.
Before using the native orbital and integral diagnostics it requires identical
ordered masks, the same total within 1e-12 Ha and amplitudes within 1e-6
after aligning the global sign. The coefficient overlap must be finite and
nonzero.
The archived comparison then uses the Python
energies, residuals, masks and coefficients with the bounds above. Changing
either the first mask or one amplitude in the native output must fail this
cross-check. The live benchmark omits the independent FCI solves and residual
reconstruction. PySCF's `lib.linalg_helper.davidson1` checks the residual
against the square root of the energy tolerance during the final solve.
