# pw/pbe-family

Archived oracle record: periodic plane-wave PBEsol / revPBE / RPBE / PW86PBE /
PBE compared with the actual output of an independent Quantum ESPRESSO run. The pins in
`qe_pins.h` were parsed from QE's own stdout, never generated from Atomiverse.

## pbe-family-qe — Si₂ RKS and H₃ UKS against QE 7.6

### Method

Public `cpu::pw::PW` (and `cuda::pw::PW` when built with CUDA) with
`XCType::PBEsol`, `RevPBE` or `RPBE`, analytic GTH pseudopotentials,
Fermi–Dirac smearing of width 0.02 Ry, Γ only. Each case runs `forces()` and
then `stress()` at the same geometry.

| Case | System | Cell | Cutoff (Ry) | Spin |
| ---- | ------ | ---- | ----------- | ---- |
| `si2-rks-{pbesol,revpbe,rpbe}` | Si₂, GTH-PBE-q4 | cubic 6 Å | 12 / 48 | restricted, 6 bands |
| `h3-uks-{pbesol,revpbe,rpbe}` | H₃, GTH-PBE-q1 | skew cell (4.2, .3, .2 / 4, .1 / 3.8 Å) | 6 / 24 | collinear doublet, initial magnetization 1/3, 5 bands |

The same GTH-PBE pseudopotentials are used unchanged across the three XC
variants; this compares one Hamiltonian across programs and makes no claim of
pseudopotential transferability. QE's `input_dft` overrides the XC stated in the
pseudopotential, and the printed XC label of every run matched the requested
variant.

### Oracle

| Item | Value |
| ---- | ----- |
| Engine | Quantum ESPRESSO 7.6 (`pw.x`, EasyBuild `QuantumESPRESSO/7.6-gmpflf-2026.03`) |
| Binary SHA256 | `5e03776776ed71bf3f6e1cc01f46a8216a680a0179eaf41fdb3a8e99d6f89f5b` |
| Captured | 2026-10-27, one `srun` step per run, 4 OpenMP threads, single-threaded BLAS |
| Inputs | `qe-inputs/<case>/input.in` and the `.gth` file beside it, exactly as run |

Compared quantities and conversions:

- **Energy:** the finite-temperature Mermin free energy including QE's printed
  entropy term, in Ha (QE Ry / 2).
- **Forces:** every Cartesian ionic-force component, Ha/Bohr.
- **Stress:** all six physical components, compression-positive
  σ = −∂E/∂ε / Ω; QE prints Ry/Bohr³, divided by 2. Public `kStress` is the
  extensive virial σΩ in eV; `stress()` returns eV/Å³.

### Gates

| Quantity | Tolerance |
| -------- | --------- |
| Energy | 1e−5 Ha |
| Force, per component | 1e−4 Ha/Bohr (the force pin must exceed 1e−3 Ha/Bohr) |
| Stress, per component | 2e−3 eV/Å³ |
| Public energy publication | `kEnergy` = energy (Ry) × QE's Rydberg-to-eV constant, 1e−9 |
| Occupied electrons | 8 (Si₂) / 3 (H₃), 1e−8; Mermin entropy term < −1e−5 |
| Spin | \|magnetization\| > 0.1 for H₃ |

The energy publication uses QE's documented Rydberg-to-eV conversion while
forces and stress use the core unit conversion; mixing the two constants
produces a false sub-micro-eV publication failure.

### PBEsol Γ Davidson reference

Run `pw.x -in input.in > pw.out` in a fresh directory containing the
archived `input.in`, `.gth` file and an empty `scratch/`. From the repository
root, `python3 -m tools.pw_oracle.pbesol CASE /path/to/pw.out` emits one
JSON pin for `si2-rks-pbesol` or `h3-uks-pbesol`. Stress in this JSON uses
eV/Å³, unlike the atomic-unit array in `qe_pins.h`. The parsed total already
includes −TS. Compare with the corresponding `pw.si2-rks.pbesol` and
`pw.h3-uks.pbesol` periodic rows, without refitting the tolerances.

QE 7.6 (`9f93ddec427d2b9a45bb72d828c6d324f62fcabd`) dispatches these
Γ decks through `PW/src/c_bands.f90:diag_bands_gamma` and
`KS_Solvers/Davidson/regterg.f90:regterg`. The full-complex implementation
follows `KS_Solvers/Davidson/cegterg.f90:cegterg` for incremental projected
columns, stable selection of unconverged roots and restart with both Ritz
vectors and their rotated Hamiltonian images. It retains the orthonormal
CPU basis rather than QE's generalized overlap and Γ half-space.

Atomic seeds (or the lowest kinetic plane waves when too few atomic states
exist) precede warm coefficients. Two projection passes drop squared norms
below 1e−12; kinetic top-up fills missing bands. Capacity is eight times the
band count or the larger seed count, capped by the G sphere. The CPU solve
uses 40 sweeps and a residual tolerance of 0.1 times the SCF tolerance.

The CPU correction uses the smooth denominator from QE 7.6
`PW/src/g_psi.f90:g_psi` with the kinetic diagonal. In Hartree, set
`x = T(G+k) − ε` and `a = 0.5` Ha (one Ry). Divide the negative residual
by `D = (a + x + √(a² + (x−a)²))/2`. This costs one pass over
the plane waves per unconverged band. The denominator stays positive
through a kinetic crossing and approaches the kinetic gap at high energy.
Only the search directions change. The solver still checks the residual
of the original Hamiltonian and normalizes corrections before two
orthogonalization passes with a squared-norm floor of 1e−24.

At accepted density, `extract_final_bands` independently reapplies H for
each spin/k block, checks finite residuals against the same tolerance and
requires squared orbital norms within 1e−8 of one. FD filling uses one
chemical potential over the entire k-weighted spectrum, with degeneracy
two for restricted states and one per spin for UKS.

The two records in `pbesol-qe.jsonl` come from `/usr/local/bin/pw.x`
(SHA256 `0f25b85ed09c697d7e7379a1b4a23fabdf3d8b63ccb5be731631739dfa617b21`),
Tack job `c-632fbad2-79f` on 2026-12-13 UTC, four OpenMP threads and one
BLAS thread. Each `qe-CASE/` job directory contains `pw.out` and
`provenance.sha256` for the binary, deck and pseudopotential. Both the
`a01e7dd98` baseline and updated CPU solver passed the live gates. Maximum
absolute errors for the updated solver were:

| Deck | Energy (Ha) | Force (Ha/Bohr) | Stress (eV/Å³) |
| ---- | ----------- | --------------- | -------------- |
| Si₂ RKS | 1.079e−6 | 4.246e−6 | 4.647e−7 |
| H₃ UKS | 1.766e−7 | 8.345e−7 | 1.180e−5 |

### CPU single-state derivatives, 2026-12-13

Tack job `c-4b28e387-808` (run `b55fe98e923149a3816f90c8afecc33f`,
`pw-device-synchronization-cpu-xc76`) rebuilt `63aa0509b` as a control
after testing the patch. `results.json` begins with both live pins from
`tools.pw_oracle.pbesol`, unchanged from `pbesol-qe.jsonl`. The job retains
`qe-CASE/pw.out`, `qe-CASE/provenance.sha256`, the native logs and each
fresh `control-CASE-REP-GRID/pw.out`. Input and GTH SHA-256 respectively:

- Si₂: `5e5d327864c51af9983f0a4a83ad96f87a91a9ae39826f1714355882c4214c2a`,
  `222587513bae95c817cba4b9120d634876ce868ee08e019a284c04f109e297c8`.
- H₃: `e036078023a85a209a3b8f688b46a686f7c209039877227d30c0778790c7cf7d`,
  `a08012117c66d3f725ac5e672e1a061a22c41c4d16aa4d41b6863e1c9e634916`.

QE `PW/src/electrons.f90:electrons_scf`, `forces.f90:forces` and
`stress.f90:stress` use one converged state. The CPU participant requests
both derivatives from one `evaluate_` call, sharing final band extraction
and the ionic sum without retaining a state across runs. At fixed electron
count, the FD occupation contribution to the differential of free energy
is μ dN = 0. Thus the common occupations weight both −∂A/∂R and
−(1/Ω)∂A/∂η; the Frame holds forces and the extensive virial Ωσ.

As in `KS_Solvers/Davidson/cegterg.f90:cegterg`, new projected columns
are V†(HΔV), using full complex vectors rather than `regterg`'s half
sphere. For G modes, D basis columns and A additions this costs O(GDA).
Two passes of δ ← δ − V(V†δ) remove the retained subspace. Independent
orbital FFTs share plans but not scratch; only the matching spin/k trial
panel survives between iterations. Equal consecutive |G| values share
radial quadrature, never phases or tensor factors: O(SR + G) for S runs
of equal radii and R radial samples. Fixed contiguous XC blocks sum
energy with compensation and all six virials in grid order, then merge
in block order, independent of worker count. This leaves the O(N) point
functional and its spectral gradients unchanged.

One MPI rank, four OpenMP threads, one BLAS thread, no affinity settings.
Whole-process seconds include initialization and both derivatives. Each
entry lists the first fresh process then two fresh repeats, without saved
electronic states. The baseline column is a separate single run.

| Case | Baseline | CPU | QE archived deck | QE base-grid control |
| --- | ---: | --- | --- | --- |
| Si₂ | 12.698 | 3.142, 3.154, 3.133 | 3.830, 3.807, 3.806 | 3.352, 3.338, 3.433 |
| H₃ | 1.903 | 0.577, 0.584, 0.583 | 6.072, 6.094, 6.106 | 2.933, 2.929, 3.078 |

Native base grids are 28³ and 16×14×14, with separate PBEsol quadrature
84³ and 48×42×42. Archived QE grids are 40³ and 72³; the supplementary
controls change only QE `nr1..3` and `nr1s..3s` to the native base grid,
not the XC quadrature. Neither comparison implies identical FFT work.
Both series passed all component checks. On the archived decks the maximum
errors round to the table above. Si₂ converged in 25 iterations (six bands,
eight electrons); H₃ in 21 (five bands per spin, three electrons, moment
0.9775 from the 2:1 seed). Median CPU time was 1.21x faster than QE for
Si₂ and 10.45x faster than QE for H₃; with base-grid controls, 1.07x
faster than QE and 5.03x faster than QE respectively. Si₂ misses the
1.50x speed gate. No CUDA timing or synchronization claim follows.

### CPU spectral XC projection, 2026-12-13

For the potential update in QE `PW/src/electrons.f90:electrons_scf`
(`v_of_rho`, `set_vrs`), let F be the forward FFT divided by the number
of fine-grid samples N, P the restriction to represented density modes and
Pᵀ zero extension. For each spin, u is the clipped point density derivative
and J is the gradient derivative, including the opposite-spin term. With
d(G) = Σⱼ iGⱼ PF[Jⱼ](G), the original potential is
PF[u − F⁻¹Pᵀd] = PF[u] − d, since PFF⁻¹Pᵀ is the identity on the sphere.
The CPU evaluates the right side directly, conjugating folded coefficients
before applying the signed Cartesian G. The origin contributes no divergence.
The same projection applies to the finite-difference response. Point energy,
clipping, gradient metric and six virial contractions remain unchanged.

Per GGA spin this takes four inverse and four forward transforms rather
than nine transforms in total, saving one O(N log N) inverse, a grid
subtraction and the real divergence array. Four aligned half grids serve
both directions and are reused across spins. Independent transforms can
execute concurrently on the same plan without touching its copy buffers.
Projection visits each mode once, O(number of modes), with no cached
assumption about mode order or cell metric. The base sphere excludes all
Nyquist planes, so restriction never merges two independent edge modes.

Tack `c-4b01a52a-303` (Lavas, one MPI rank, four OpenMP threads, one
BLAS thread, no affinity) ran the unmodified `qe-inputs/si2-rks-pbesol`
and `qe-inputs/h3-uks-pbesol` decks. Both live `pw.x` 7.6 pins matched
`pbesol-qe.jsonl` byte for byte, including −TS (−0.06904068 and
−0.00472728 Ry). The CPU converged in 25 and 21 steps, with 8 and 3
electrons respectively and H₃ moment 0.9775. The shared derivative
sweep retained the independent final orbital checks. Times in seconds
include startup, SCF, forces and stress, first process then two fresh
repeats. Speed compares medians with the 1.20x faster than QE target.

| Case | Kept `d815b7c3c` | Spectral CPU | QE 7.6 | CPU speed |
| --- | --- | --- | --- | --- |
| Si₂ | 3.1304, 3.1302, 3.1442 | 2.4308, 2.4269, 2.6094 | 3.8400, 3.8619, 3.7735 | 1.58x faster than QE |
| H₃ | 0.5764, 0.5764, 0.5750 | 0.4248, 0.4272, 0.4225 | 6.0548, 6.1962, 6.0827 | 14.32x faster than QE |

Absolute errors were identical across repeats. Entries below are in
10⁻⁶ Ha, 10⁻⁶ Ha/Bohr (xyz per atom) and 10⁻⁶ eV/Å³ (xx, yy, zz, xy,
xz, yz), respectively. Each component was checked before rounding.

| Case | Free energy | Forces | Stress |
| --- | ---: | --- | --- |
| Si₂ | 1.07870 | (3.68921, 2.14617, 1.04009); (4.24537, 1.89902, 0.85883) | 0.02371, 0.28000, 0.46462, 0.34869, 0.02351, 0.01360 |
| H₃ | 0.17654 | (0.51927, 0.36725, 0.17891); (0.20524, 0.83444, 0.59736); (0.31942, 0.75080, 0.64393) | 0.36406, 0.64019, 0.16913, 6.27935, 7.29914, 11.79191 |

SHA-256 from `baseline.sha256` and `candidate-*/provenance.sha256`:

- Kept CPU: `0e449afc42e2befcc1cf325d647b66ffc1de0421c56b0bd7a4390592d8a00af5`
- Spectral CPU: `cfa93d4ef4327556bf150da69aea1bafc2dd6efa31bf510a998c33dedb53537a`
- QE: `0f25b85ed09c697d7e7379a1b4a23fabdf3d8b63ccb5be731631739dfa617b21`

This is CPU evidence only. It does not establish CUDA residency or timing.

### A100 Davidson and Pulay, 2026-12-13

Tack `c-f2af27c6-b70` (`e1198ff5ba69442a988fe8fe88b1bf90`) ran the two
Γ decks above against live QE 7.6, with one rank, four OpenMP threads and
one BLAS thread. `tools.pw_oracle.pbesol` parsed the free energies including
−TS. The table gives maximum absolute CUDA errors over each observable;
the checks covered every Cartesian force and all six stress components.

| Deck | Reference | Energy (Ha) | Force (Ha/Bohr) | Stress (eV/Å³) |
| --- | --- | ---: | ---: | ---: |
| Si₂ RKS | QE | 1.061e−6 | 4.275e−6 | 4.742e−7 |
| Si₂ RKS | CPU | 1.816e−8 | 2.904e−8 | 9.501e−9 |
| H₃ UKS | QE | 1.785e−7 | 8.342e−7 | 1.139e−5 |
| H₃ UKS | CPU | 1.868e−9 | 5.320e−9 | 1.189e−6 |

Single fresh-process wall times include startup. The CPU benchmark shares
one derivative sweep; the CUDA benchmark invokes forces and stress separately.

| Deck | QE (s) | CPU (s) | CUDA (s) | CPU vs QE | CUDA vs CPU |
| --- | ---: | ---: | ---: | --- | --- |
| Si₂ | 4.4210 | 2.5851 | 10.0080 | 1.71x faster than QE | 3.87x slower than CPU |
| H₃ | 6.2731 | 0.5227 | 7.2499 | 12.00x faster than QE | 13.87x slower than CPU |

The CUDA variant of the `cegterg` restart above uses a fixed leading
dimension D = min(G, max(seed count, 8B)) for B bands and G plane waves.
Only the active principal block of V†HV enters Jacobi. With fewer than B
slots left and D < G, restart with (VX, HVX) and zero the unused columns.
Linearity preserves H(VX) without another FFT. The projected product costs
O(GD²) per sweep, and rotating both panels costs O(GDB). A conditional
graph repeats the sweep until no correction survives, failure, or the
40-sweep limit. The restarted Fourier unit compares with the CPU and
independently reapplies H. UKS stores both spin panels for the joint fill.

For history length m and density length N, form the real symmetric Gram
matrix B from the upper triangle of F†F in chronological order, O(Nm²).
Divide by its largest diagonal, which rescales only the multiplier in
B c = λ 1, 1ᵀc = 1. A device partial-pivot solve costs O(m³) per attempt.
Discard the oldest entry on singularity or failed normalization, down to
one linear step. The density update is Σ cᵢ(ρᵢ + β Fᵢ), as on CPU.

This does not establish an asynchronous end-to-end run. Spectrum retrieval,
Fermi filling, outer convergence decisions and derivative certification still
involve the host. The GPU speed gate remains open.

### CPU Davidson FFT indexing

For the new columns in the `regterg`/`cegterg` expansion, let P scatter a
plane-wave column to the complex FFT grid. The local contribution is
P† FFT(Veff · IFFT(Pψ)) / N for unnormalized FFTW transforms on N points.
For each signed Miller triple, store the index
`(h mod nx) + nx ((k mod ny) + ny (l mod nz))` with nonnegative remainders.
Scatter and gather use the same index, so gathering can include the 1/N
factor and kinetic term without a second pass. For G modes and C applied
columns this needs G integers and O(G) modular arithmetic per solve instead
of O(CG); transform cost remains O(C N log N). Recompute the map on each
bound sphere, even for equal-sized k points. The accepted-state check
still reapplies H with directly computed indices, not cached Ritz images.

Tack `c-db9accad-b59` (2026-12-13, Lavas, GCC 13.3.0 Release, CPU only)
reproduced both `pbesol-qe.jsonl` records exactly with the archived inputs
and `tools.pw_oracle.pbesol`. All 27 selected Davidson and frozen-state
units passed. Each participant used one rank, four OpenMP threads and one
BLAS thread, with affinity unset. Times are whole-process medians of three
fresh runs per participant, excluding the separate oracle pin run. Errors
are absolute, with maxima over Cartesian force and six stress components.

| Deck | ΔA (Ha) | max ΔF (Ha/Bohr) | max Δσ (eV/Å³) | QE (s) | CPU (s) | CPU vs QE |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Si₂ | 1.079e−6 | 4.246e−6 | 4.647e−7 | 3.8754 | 2.4195 | 1.60x faster than QE |
| H₃ | 1.766e−7 | 8.345e−7 | 1.180e−5 | 6.1558 | 0.4213 | 14.61x faster than QE |

SHA-256 identities for this run:

```text
8f69dbc0b7375136b0c5988dd2d7fcc0ea837751abdcd6caaae63193a5859632  atv_periodic_dft
0f25b85ed09c697d7e7379a1b4a23fabdf3d8b63ccb5be731631739dfa617b21  pw.x
5e5d327864c51af9983f0a4a83ad96f87a91a9ae39826f1714355882c4214c2a  si2-rks-pbesol/input.in
222587513bae95c817cba4b9120d634876ce868ee08e019a284c04f109e297c8  Si_GTH_PBE_q4.gth
e036078023a85a209a3b8f688b46a686f7c209039877227d30c0778790c7cf7d  h3-uks-pbesol/input.in
a08012117c66d3f725ac5e672e1a061a22c41c4d16aa4d41b6863e1c9e634916  H_GTH_PBE_q1.gth
```

### CUDA combined derivative retrieval

Tack `c-d14f30fe-bfe` (2026-12-13, A100 SM80, Release) ran the two
archived Γ FD decks with live QE 7.6 and reproduced `pbesol-qe.jsonl`
using `tools.pw_oracle.pbesol`. One rank, four OpenMP threads, one BLAS
thread, affinity unset. All 23 selected CUDA units passed. The paired
benchmark used `atv_periodic_dft` SHA-256
`b402174cd101220dcf4d96b8d7924a14aad5b54201a7f95ffbbfb5011e5aceab`.
Each repeat compared the free energy including −TS, every Cartesian force
and all six stress lanes to both same-job references. Absolute errors
(max over components, rounded up):

| Deck | CUDA reference | ΔA (Ha) | max ΔF (Ha/Bohr) | max Δσ (eV/Å³) |
| --- | --- | ---: | ---: | ---: |
| Si₂ | QE | 1.061e−6 | 4.275e−6 | 4.742e−7 |
| Si₂ | CPU | 1.816e−8 | 2.904e−8 | 9.501e−9 |
| H₃ | QE | 1.785e−7 | 8.342e−7 | 1.139e−5 |
| H₃ | CPU | 1.868e−9 | 5.320e−9 | 1.189e−6 |

Whole-process medians of three fresh runs, without instrumentation:

| Deck | QE (s) | CPU (s) | CUDA (s) | CPU vs QE | CUDA vs QE | CUDA vs CPU |
| --- | ---: | ---: | ---: | --- | --- | --- |
| Si₂ | 3.8360 | 2.5197 | 5.1601 | 1.52x faster than QE | 1.35x slower than QE | 2.05x slower than CPU |
| H₃ | 6.1805 | 0.5245 | 4.4731 | 11.78x faster than QE | 1.38x faster than QE | 8.53x slower than CPU |

Both native methods consume one accepted SCF state for the joint request.
For Si₂ the frozen-functional epilogue checks the nine entries of W before
projecting σᵢⱼ = (Wᵢⱼ + Wⱼᵢ) / (2Ω) in consistent units. A device flag gates
parent publication. Standalone retrieval copies the certificate, six stress
lanes and 3N force entries to one pinned buffer, O(N) space and transfer,
without a certificate round trip before publication. H₃ still uses strained
NSCF stress, not this analytic epilogue. Neither result establishes full
device residency: Davidson spectrum and final norm retrieval, FD filling
and outer convergence still involve the host. No CUPTI or invariant graph
topology claim is made.

### Γ FD device synchronization — continuation of dbafc9073

The two unchanged QE 7.6 inputs above define this check. The reference
sequence is `PW/src/electrons.f90:electrons_scf`, `PW/src/c_bands.f90:c_bands`
and `KS_Solvers/Davidson/regterg.f90:regterg` (Γ). Compare `forces` in
`PW/src/forces.f90` and `stress` in `PW/src/stress.f90`, including shear.
The energy is the Mermin free energy: QE's `demet` already includes −TS.

For the default Γ FD plan, the outer CUDA WHILE contains one Davidson
WHILE per channel. A gate resets each inner handle on every outer pass.
The orthonormal full-complex basis uses the ordinary Hermitian projection
V†HV, retaining HV across Ritz rotations and restarting at capacity. Both
spin spectra and Ritz panels survive until filling. For B bands and C = 1
or 2 channels, bisect one μ over all CB levels, with g = 2/C,
x = (ε−μ)/T and f = g/(1+exp(x)). The bracket extends 64T beyond both
ends. The scalar work is O(CB) per bisection (at most 80), with O(CB)
additional storage. For u = |x|, the contribution to −TS is
−Tg[log1p(exp(−u)) + u exp(−u)/(1+exp(−u))]. This avoids log(0) and
does not fix the final spin moment. The graph forms Σfε − 2E_H − ∫ρv_xc
+ E_H + E_xc + E_ion − TS and tests the same residual after two warmup
steps. The device counter selects ring slot t mod d and the oldest of
min(t+1,d) entries; the existing Gram solve costs O(N_G d² + d³).

At the accepted density, reapply H to each newly solved orbital and check
the norm and residual independently. Refill the complete spectrum, then
use these same f for the force and all nine virial entries: the occupation
variation is μΣdf = μdN = 0. The extra Hamiltonian applications cost
O(CB[N_r log N_r + N_G N_projector]); no strained SCFs are needed for an
interior spin density. Check each spin's integrated density against its
fractional sum, not its initial integer count. The device checks finite
values, charge, unchanged reference density and antisymmetry before
publishing. The final pinned packet carries the SCF result, certificates,
six intensive stresses and requested host forces, not orbital panels.
Custom stage bindings and additional criteria retain the staged driver;
this measurement does not cover multi-k, MP or Gaussian filling.

Tack `c-1231a4c7-475`, run `cab52d76043d4dcaaed5b65fd5a8b817`, directory
`/mdata/lijichen/molcrafts/.tack-autodev-runs/pw-device-synchronization-both-impl-a14b`.
Release, GCC 13.3.0, CUDA 13.0.88, SM80, A100, one rank, four OpenMP
threads, one BLAS thread, no affinity settings. `tools.pw_oracle.pbesol`
reproduced both records in `pbesol-qe.jsonl` from fresh `pw.x` output.
All 51 scoped CUDA units passed. Maximum absolute errors over three
unprofiled fresh processes (bounds rounded up):

| Case | Comparison | A (Ha) | Force (Ha/Bohr) | Six stresses (eV/Å³) |
| --- | --- | ---: | ---: | ---: |
| Si₂ | CPU vs QE | 1.079e−6 | 4.246e−6 | 4.647e−7 |
| Si₂ | CUDA vs QE | 1.061e−6 | 4.275e−6 | 4.742e−7 |
| Si₂ | CUDA vs CPU | 1.819e−8 | 2.903e−8 | 9.498e−9 |
| H₃ | CPU vs QE | 1.766e−7 | 8.345e−7 | 1.180e−5 |
| H₃ | CUDA vs QE | 1.785e−7 | 8.345e−7 | 1.180e−5 |
| H₃ | CUDA vs CPU | 1.860e−9 | 5.728e−12 | 3.344e−12 |

| Case | QE median (s) | CPU median (s) | CUDA median (s) | CPU vs QE | CUDA vs QE | CUDA vs CPU |
| --- | ---: | ---: | ---: | --- | --- | --- |
| Si₂ | 3.8809 | 2.5231 | 5.2404 | 1.54x faster than QE | 1.35x slower than QE | 2.08x slower than CPU |
| H₃ | 6.2260 | 0.5240 | 3.3743 | 11.88x faster than QE | 1.85x faster than QE | 6.44x slower than CPU |

The GPU speed target remains open. CUPTI runtime callbacks showed the
outer graph followed by one final Davidson graph per channel, then one
pinned D2H (424 bytes Si₂, 448 bytes H₃) and the retrieval wait. Between
the first launch and that retrieval there were no D2H copies, synchronous
copies or clears, allocations, frees or synchronizations. The Pulay
cuBLAS workspace must be bound before capture: default workspace allocation
caused graph instantiation to fail. Setup and teardown are outside this window.

The table uses the first complete standalone series, before a parent-only
publication fix. The `cuda::Evaluate` diagnostic (`metal` units) caught a
conversion mismatch: parent energy must use the same QE Ry-to-eV constant
as standalone PW, not the virial's Hartree conversion. After that fix both
nested decks passed the same numerical gates. The staged trace had the same
launch sequence and no intervening transfers or waits, with one 376-byte
packet for either deck because forces were published directly to the parent.
The later timed series reused the staged participant object (376-byte
packets despite the script's standalone label); it is not included in the
standalone medians. The explicit staged trace used a rebuilt participant.

```text
SHA-256
0f25b85ed09c697d7e7379a1b4a23fabdf3d8b63ccb5be731631739dfa617b21  pw.x
c035927bfebdd6005d5c17ae8f37ec28b673ae2137bb646d2e8426ada7a085f2  atv_periodic_dft
c3f1b746d3af14d54a4bccf5cbbdff08ac7dfa169ae6a28998727f19934a2872  staged diagnostic
5e5d327864c51af9983f0a4a83ad96f87a91a9ae39826f1714355882c4214c2a  si2-rks-pbesol/input.in
e036078023a85a209a3b8f688b46a686f7c209039877227d30c0778790c7cf7d  h3-uks-pbesol/input.in
```

### Γ FD CUDA band panels

The Davidson expansion above keeps the order of the two projection passes
and the drop test. Each accepted direction enters V immediately, so the next
direction sees it. Only the image calculation moves: no expansion reads HV
until the next Ritz projection. Store the accepted destination or −1 per
band, zero rejected columns of the trial panel X and scatter the corresponding
columns of HX to HV only for nonnegative destinations. For fixed potential,
with S the plane-wave scatter and F the unnormalized forward transform,

`HX = TX + S† F[V_eff (F† SX)] / N_r + β D (β† X)`.

This is the same columnwise action as QE 7.6 `PW/src/h_psi.f90:h_psi`
and `PW/src/add_vuspsi.f90:add_vuspsi` for the norm-conserving projectors
here. Two batched complex FFTs and two complex matrix products cost
O(B N_r log N_r + B N_G N_projector) per expansion. The single-column
and full-panel plans share one work area on the solver stream. Extra grid
storage is O(B N_r); retained Ritz vectors are not overwritten. Certification
applies H again to the retained vectors. For each spin a single inverse
batch gives `ρ(r) = Σ_b f_b |(F† SX)_rb|² / Ω`, accumulated in band order
without a host read of the occupations.

Tack `c-0f675e90-723` succeeded, run `1ad5d287615848c3a1afa8c3b917c63e`
in `/mdata/lijichen/molcrafts/.tack-autodev-runs/pw-device-synchronization-cuda-port-a14c`.
All 52 scoped CUDA units passed. Substituting the first image for every
column broke the three-band CPU comparison; restoring the implementation
passed it again. The uninstrumented participant SHA-256 was
`380c1948144f9b26e5567828c6c8564c927125c70f65b002362a1e49d10534e0`.
Three fresh-process medians on A100 SM80, one rank, four OpenMP threads,
one BLAS thread, no affinity settings, unchanged decks and live QE 7.6:

| Case | QE (s) | CPU (s) | CUDA (s) | CPU vs QE | CUDA vs QE | CUDA vs CPU |
| --- | ---: | ---: | ---: | --- | --- | --- |
| Si₂ | 4.0156 | 2.5386 | 5.1716 | 1.58x faster than QE | 1.29x slower than QE | 2.04x slower than CPU |
| H₃ | 6.2641 | 0.5066 | 3.2238 | 12.36x faster than QE | 1.94x faster than QE | 6.36x slower than CPU |

Across both cases the maximum CUDA errors versus live `pw.x` were below
1.061e−6 Ha in free energy, 4.275e−6 Ha/Bohr over all force components
and 1.180e−5 eV/Å³ over all six stresses. Against CPU the respective bounds
were 1.819e−8, 2.903e−8 and 9.498e−9. The GPU speed gate remains open.

Separate CUPTI runs recorded zero dropped records. From the SCF launch to
the final packet, no host transfers, waits, synchronous copies or clears,
or device allocations/frees were observed. The Si₂ synchronization activity
with correlation ID 4479 mapped to `cudaEventQuery` / `cuEventQuery`, a
nonblocking query, not an event wait. Each trace executed one final
`qualify_candidate` and retrieved one packet (424 bytes Si₂, 448 bytes H₃).
The SCF WHILE uses `finish_iteration` to set the continuation on device;
host code enqueues one final Davidson graph per spin, not per iteration.
Si₂ ran 23 iterations. An untimed H₃ mixing change from 0.35 to 0.25
changed 21 iterations to 25 with an identical sequence of 171 runtime
launch calls and unchanged accuracy gates.

### Parallel projected Jacobi on CUDA

QE 7.6 `KS_Solvers/Davidson/regterg.f90:regterg` and
`KS_Solvers/Davidson/cegterg.f90:cegterg` solve the reduced problem with
`diaghg`. Here V is orthonormal, so the metric is I. For capacity ≤48,
keep A = V†HV in shared memory. Pad the active order to even n with an
idle index if necessary. In round r pair r with n−1 and pair r+j with
r−j modulo n−1 for 1 ≤ j < n/2. Every unordered pair occurs once in
n−1 rounds. Disjoint rotations commute; one warp per pair updates the
columns of A and the Ritz coefficients, then the rows of A after a barrier.

For pivot z = Aₚq, g = (Aqq−Aₚₚ)/2, take
`t = |z| / (g + copysign(hypot(g, |z|), g))`, `c = 1/√(1+t²)`, `s = tc`.
The unitary `U = diag(1, conj(z)/|z|) [[c,s],[-s,c]]` zeros the pivot in
U†AU and changes the diagonal by ∓t|z|. Accumulating X ← XU preserves
the projected eigenproblem and hence the Ritz states VX, up to phase
and degenerate-space freedom. Work per sweep remains O(n³) with O(n²)
storage and O(n) barrier rounds. The 1e−14 cutoff, 48-sweep failure gate,
lowest-band selection and independent residual check remain in force.
Larger capacities retain the serial pivot order.

Tack `c-aaf86d41-a2c` succeeded in
`/mdata/lijichen/molcrafts/.tack-autodev-runs/pw-device-synchronization-both-opt1-a14`.
Best of three after warm-up, A100 SM80, one rank, four OpenMP threads,
one BLAS thread, affinity unset. CPU and QE columns are from the after run.

| Deck | CUDA before (s) | CUDA after (s) | CPU (s) | QE (s) | CUDA vs QE | CUDA vs CPU |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Si₂ | 4.9969 | 2.6009 | 2.5283 | 3.9284 | 1.51x faster than QE | 1.03x slower than CPU |
| H₃ | 3.1671 | 1.2296 | 0.5122 | 6.3584 | 5.17x faster than QE | 2.40x slower than CPU |

All 18 selected tests passed before and after. Maximum CUDA errors against
live QE were below 1.061e−6 Ha (free energy), 4.275e−6 Ha/Bohr (all forces)
and 1.180e−5 eV/Å³ (six stresses). Separate CUPTI traces timed
`diagonalize_projection` at 2802 → 385 ms (Si₂) and 2245 → 310 ms (H₃).
Each trace had zero dropped records, one certificate and one result packet.
The H₃ diagnostic retained 171 host launches for 21 and 25 iterations.
Graph teardown merits further investigation: `cuGraphExecDestroy` occupied
1106 and 761 ms of host time respectively, overlapping graph execution;
the absence of explicit synchronization calls does not prove nonblocking
teardown. The CUDA versus CPU speed gate remains open.

### Short Davidson directions on CUDA

QE 7.6 `KS_Solvers/Davidson/regterg.f90:regterg` and
`KS_Solvers/Davidson/cegterg.f90:cegterg` expand the trial space with
preconditioned residuals. In the full complex basis the Euclidean norm
is `L(z) = √Σ_G (Re(z_G)² + Im(z_G)²)` with no Γ multiplicity correction.
For up to 4096 coefficients, one 256-thread block sums at most 16 terms
per thread and reduces them with CUB. It records `L(Hψ − εψ)` without
scaling. Before and after the two projection passes the same kernel
records the direction norm and multiplies by `1/L` (zero for a zero
direction). This takes O(N_G) work and fixed block scratch, without
separate reciprocal and scale launches. The acceptance thresholds and
independent cuBLAS residual and orbital-norm certification are unchanged.
Longer directions retain the cuBLAS path.

Tack `c-67cf70bd-d24` succeeded in
`/mdata/lijichen/molcrafts/.tack-autodev-runs/pw-device-synchronization-both-opt2-a14b`.
The job rebuilt both solver revisions and passed all 18 tests on each.
Best of three after warm-up on A100 SM80, one rank, four OpenMP threads,
one BLAS thread, affinity unset; CPU and QE are from the after phase.

| Deck | CUDA before (s) | CUDA after (s) | CPU (s) | QE (s) | CUDA vs QE | CUDA vs CPU |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Si₂ | 2.6120 | 2.3394 | 2.5179 | 3.9552 | 1.69x faster than QE | 1.08x faster than CPU |
| H₃ | 1.2686 | 1.0629 | 0.5142 | 6.1557 | 5.79x faster than QE | 2.07x slower than CPU |

Maximum CUDA errors against live QE were below 1.061e−6 Ha in free energy,
4.275e−6 Ha/Bohr across force components and 1.180e−5 eV/Å³ across the
six stresses. Separate CUPTI runs recorded 307.2 and 189.3 ms in the two
leading cuBLAS norm kernels before, versus 44.8 and 21.8 ms in the new
kernel. Projected Jacobi remains the largest kernel (385.5 and 309.5 ms).
Both traces had one certificate, one result transfer and no dropped records.
H₃ retained 171 host launches at 21 and 25 iterations; its CPU speed gate
remains open for CUDA.

### Status

Full family checked 2026-11-05 on CPU (Apple M4): all six pins pass, energy within
1.5e−6 Ha, forces within 1.1e−5 Ha/Bohr, stress within 1.2e−5 eV/Å³. The CUDA
recheck above covers only the two PBEsol decks.

### References

- QE 7.6 XC dispatch: <https://github.com/QEF/q-e/blob/qe-7.6/Modules/funct.f90>
- Perdew et al., *Phys. Rev. Lett.* **100**, 136406 (2008) — PBEsol;
  Zhang & Yang, *Phys. Rev. Lett.* **80**, 890 (1998) — revPBE;
  Hammer, Hansen & Nørskov, *Phys. Rev. B* **59**, 7413 (1999) — RPBE.

## PW86PBE and PBE against QE 7.6

### Method

The same harness, decks and gates as above with `XCType::PW86PBE` and
`XCType::PBE` (`functional` 3 and 4 in `qe_pins.h`). The four inputs copy the
RPBE decks; only `input_dft` changes (`pw86pbe` or `pbe`). PBE is the matched
control, so the PW86PBE − PBE shift isolates the exchange law.

| Case | `input_dft` | QE XC report |
| ---- | ----------- | ------------ |
| `si2-rks-pw86pbe`, `h3-uks-pw86pbe` | `pw86pbe` | `PW86PBE ( 1 4 21 4 0 0 0)` |
| `si2-rks-pbe`, `h3-uks-pbe` | `pbe` | `PBE ( 1 4 3 4 0 0 0)` |

### Oracle

| Item | Value |
| ---- | ----- |
| Engine | Quantum ESPRESSO 7.6 `pw.x`, tag `qe-7.6`, commit `9f93ddec427d2b9a45bb72d828c6d324f62fcabd` |
| Binary SHA256 | `0f25b85ed09c697d7e7379a1b4a23fabdf3d8b63ccb5be731631739dfa617b21` |
| Run | one MPI rank, 4 OpenMP threads, one OpenBLAS thread |
| Inputs and outputs | `qe-inputs/<case>/input.in`, the `.gth` beside it, and QE's stdout as `qe-inputs/<case>/qe.out` |

| File | SHA256 |
| ---- | ------ |
| `si2-rks-pw86pbe/input.in` | `2a102b09f9a1249ef686b967e00b87084044e91b9a81d9ded8338f81ea231453` |
| `si2-rks-pw86pbe/qe.out` | `310dc1f5c6260e56beda89888737e7449cc074e1bbdada6e3b5b5b2d8aba5fdc` |
| `h3-uks-pw86pbe/input.in` | `24aa1424d67c54c6dbaf731616e0e7224c95263ed5c2871df15c810478942415` |
| `h3-uks-pw86pbe/qe.out` | `3d76b4b7ff3b88b6baf28d01e4697d2db6fcef35c16c175c7065b3b3b2ee736b` |
| `si2-rks-pbe/input.in` | `b912ed416e4957ecc6cfb69872bb35cfabfbac7518995823104aa197b830887e` |
| `si2-rks-pbe/qe.out` | `65da73214d85430a2fa6ab4b6537298bc5ee1e684fed931991816dd874093647` |
| `h3-uks-pbe/input.in` | `b50921eebcdf24e35852380d8c56912d74468ba57aa8137e9724611af020d056` |
| `h3-uks-pbe/qe.out` | `2eb7561618e712798d7c3388a2643ccc026cdbb0013c9ede717894b0df3ad5ac` |
| `Si_GTH_PBE_q4.gth` | `222587513bae95c817cba4b9120d634876ce868ee08e019a284c04f109e297c8` |
| `H_GTH_PBE_q1.gth` | `a08012117c66d3f725ac5e672e1a061a22c41c4d16aa4d41b6863e1c9e634916` |

QE prints the start date and wall times, so every capture has a new output
hash; the pins come from the archived `qe.out` above.

Capture (writes `qe.out` beside each input, then prints the `qe_pins.h`
entries and hashes):

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python3 tools/qe_oracle/pin_pbe_family.py run --pw /usr/local/bin/pw.x \
  --inputs regressions/pw/pbe-family/qe-inputs \
  si2-rks-pw86pbe h3-uks-pw86pbe si2-rks-pbe h3-uks-pbe
```

`pins` instead of `run` re-parses the archived outputs without running QE.

### Output excerpts

Final total energy and entropy term (Ry), total forces (Ry/Bohr) and the
total stress (Ry/Bohr³), as printed:

```text
si2-rks-pw86pbe
!    total energy              =     -15.28622771 Ry
     smearing contrib. (-TS)   =      -0.06834986 Ry
     atom    1 type  1   force =     0.03365106    0.04093508    0.03616365
     atom    2 type  1   force =    -0.03365106   -0.04093508   -0.03616365
  -0.00017065  -0.00007177  -0.00005971
  -0.00007177  -0.00014462  -0.00005837
  -0.00005971  -0.00005837  -0.00012910

h3-uks-pw86pbe
!    total energy              =      -2.93591433 Ry
     smearing contrib. (-TS)   =      -0.00346415 Ry
     total magnetization       =     0.99 Bohr mag/cell
     atom    1 type  1   force =    -0.05217248   -0.07843967   -0.05922002
     atom    2 type  1   force =     0.01101208    0.03099141    0.02677520
     atom    3 type  1   force =     0.04116040    0.04744827    0.03244482
  -0.00054165   0.00016748   0.00006778
   0.00016748   0.00015801   0.00024173
   0.00006778   0.00024173  -0.00048796

si2-rks-pbe
!    total energy              =     -15.25142886 Ry
     smearing contrib. (-TS)   =      -0.06848906 Ry
     atom    1 type  1   force =     0.03584083    0.04163713    0.03671977
     atom    2 type  1   force =    -0.03584083   -0.04163713   -0.03671977
  -0.00017083  -0.00007524  -0.00006266
  -0.00007524  -0.00014307  -0.00005922
  -0.00006266  -0.00005922  -0.00012744

h3-uks-pbe
!    total energy              =      -2.91875830 Ry
     smearing contrib. (-TS)   =      -0.00388677 Ry
     total magnetization       =     0.99 Bohr mag/cell
     atom    1 type  1   force =    -0.05202436   -0.07816382   -0.05906587
     atom    2 type  1   force =     0.01195374    0.02953836    0.02564423
     atom    3 type  1   force =     0.04007062    0.04862546    0.03342165
  -0.00053214   0.00016447   0.00006566
   0.00016447   0.00016675   0.00024173
   0.00006566   0.00024173  -0.00047522
```

The pins halve these values (Ha, Ha/Bohr, Ha/Bohr³). The QE PW86PBE − PBE
Mermin shifts are −0.017399425 Ha (Si₂) and −0.008578015 Ha (H₃).

### PW86 exchange

QE 7.6 `XClib/qe_dft_list.f90` defines PW86PBE as IDs (1, 4, 21, 4, 0, 0):
Slater exchange, PW correlation, gradient exchange 21 and PBE gradient
correlation. `XClib/qe_drivers_gga.f90` dispatches `gcxc` and `gcx_spin` to
`XClib/qe_funct_exch_gga.f90:pw86`.

For unpolarized density n (atomic units), A = −0.738558766382022,
C = 6.18733545256027 = 2(3π²)^{1/3}, g = |∇n|² and t = g/(C² n^{8/3}).
With P = 1 + t(1.296 + t(14 + 0.2t)), F = P^{1/15} and
D = (F/P)(1.296 + 28t + 0.6t²)/15:

- e = A n^{4/3} F
- ∂e/∂n = (4A/3) n^{1/3} (F − 2tD)
- ∂e/∂g = A D/(C² n^{4/3})

Spin channel σ contributes e(2n_σ, 4g_σσ)/2, with derivatives e_n and 2e_g.
As in `gcx_spin`, the gradient part is dropped for n_σ ≤ 1e−10 or
|∇n_σ| ≤ 1e−10, keeping Slater exchange. The potential and the strain
derivative follow `PW/src/gradcorr.f90` and `PW/src/stres_gradcorr.f90`.

### References

- J. P. Perdew and W. Yue, *Phys. Rev. B* **33**, 8800 (1986) — PW86 exchange.
- QE 7.6: <https://github.com/QEF/q-e/tree/qe-7.6/XClib>

## Public Python PW

Regenerate the [catalogue pins](qe-periodic-python.jsonl) and the
separate [Si₁₆](qe-si16.jsonl) and [Si₃₂](qe-si32.jsonl) pins from the repository root with QE 7.6
`pw.x` on PATH and the Python benchmark dependencies installed.

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m tools.pw_oracle.periodic > regressions/pw/pbe-family/qe-periodic-python.jsonl
python -m tools.pw_oracle.periodic --bulk > regressions/pw/pbe-family/qe-si16.jsonl
python -m tools.pw_oracle.periodic --bulk 32 > regressions/pw/pbe-family/qe-si32.jsonl
```

The Si₂ and H₃ inputs (including the PBE and PW86PBE controls),
[displaced NC-UPF Si₂](../nc-upf-kb-force/input.in), the
[skew water deck](../../../benchmarks/periodic/fixtures/h2o-rks-pbe.in)
and [displaced diamond](qe-inputs/si2-rks-pbesol/si16.in) specify Γ and
equal smooth and dense FFT grids. Si₁₆ doubles a conventional 5.43 Å
diamond cell along x and displaces one atom by 0.08 Å. It uses 64 electrons,
40 bands and an 80 × 40 × 40 grid. [Si₃₂](qe-inputs/si2-rks-pbesol/si32.in)
replicates this displaced cell along y, with 128 electrons, 80 bands and an
80 × 80 × 40 grid. QE 7.6 prints a total energy of −250.20968539 Ry.
The same absolute energy limit of 1e-5 Ha applies to the entire cell.

Use `PW(..., rounded_pw92=True)` for these comparisons. In QE 7.6,
`XClib/qe_funct_corr_lda_lsda.f90` uses 0.031091, 0.015545 and 0.016887
for the PW92 unpolarized, polarized and spin-stiffness coefficients.
The native defaults are 0.0310907, 0.01554535 and 0.0168869. Spin-polarized
first-order Methfessel–Paxton (MP1) calculations with PBE, PBEsol,
RevPBE or RPBE always use the QE values, even with `rounded_pw92=False`.
The difference in correlation energy accumulates over the cell. The option selects the
coefficients in the existing PW92 expression and its derivatives, so
energy, potential and stress use the same convention. Displaced and
strained finite-difference solves preserve the parent solver's selection.
Water has four fixed bands, the H₃
hydrogen potential and `tests/data/pw/O_ONCV_PBE-1.2.upf`. The deck lists
O first while the positions are H, O, H. Providers match by atomic number.
The H and Si GTH files match the local radii and coefficients and the Si
s and p projector radii and coupling matrices of `kPot_H_GTH_PBE_q1` and
`kPot_Si_GTH_PBE_q4` in `include/atomiverse/cpu/gpw/basis_data/gpw_tables.h`.
Each record includes SHA-256 identities of the executable, input and assets.

QE 7.6 (QEF/q-e `9f93ddec427d2b9a45bb72d828c6d324f62fcabd`) uses
`PW/src/electrons.f90` for SCF, `mix_rho.f90` for density mixing,
`weights.f90` for occupations, and `forces.f90` and `stress.f90` for the
printed derivatives. The common accuracy test is the absolute limits above
for all observables, including every shear. QE uses its density-error
metric with `conv_thr` 1e-11 for silicon and 1e-12 otherwise and initial
Davidson threshold 1e-12. PW uses density-change L2 tolerance 1e-9 except for displaced NC-UPF Si₂,
which uses its catalogue tolerance of 1e-8 with a 48 Ry cutoff, six bands
and a 60 × 60 × 60 grid.
Both must converge at those settings. No numerical equivalence between
the two residuals is assumed. The client also checks independent and
derivative energies within 1e-8 Ha and extensive virial publication within
1e-10 eV. See the [campaign commands](../../../benchmarks/periodic/README.md#public-python-pw-against-qe).
