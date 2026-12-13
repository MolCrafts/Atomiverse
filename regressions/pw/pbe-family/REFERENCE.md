# pw/pbe-family

Archived oracle record: periodic plane-wave PBEsol / revPBE / RPBE compared with
the actual output of an independent Quantum ESPRESSO run. The pins in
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
Unlike `PW/src/g_psi.f90:g_psi`, the signed kinetic denominator floor is
0.01 Ha. Corrections are normalized before two orthogonalization passes;
the squared-norm floor before and after projection is 1e−24.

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

### Status

Full family checked 2026-11-05 on CPU (Apple M4): all six pins pass, energy within
1.5e−6 Ha, forces within 1.1e−5 Ha/Bohr, stress within 1.2e−5 eV/Å³. The CUDA
backend has not been rechecked against this archive.

### References

- QE 7.6 XC dispatch: <https://github.com/QEF/q-e/blob/qe-7.6/Modules/funct.f90>
- Perdew et al., *Phys. Rev. Lett.* **100**, 136406 (2008) — PBEsol;
  Zhang & Yang, *Phys. Rev. Lett.* **80**, 890 (1998) — revPBE;
  Hammer, Hansen & Nørskov, *Phys. Rev. B* **59**, 7413 (1999) — RPBE.
