# gpw/pbe-family

Archived oracle record: periodic GPW PBE-family functionals compared with the
actual output of independent CP2K runs. The pins in `cp2k_rks_pins.h` and
`cp2k_uks_pins.h` were parsed from CP2K's own stdout, never generated from
Atomiverse.

## Common setup

Public `cpu::gpw::GpwDft` (and `cuda::gpw::GpwDft` when built with CUDA),
periodic orthorhombic 12 × 11 × 10 Bohr cell, DZV-GTH-PADE basis,
GTH-PBE-q1 potential, one 80 Ry density grid, local pseudopotential on the grid
(`CORE_PPL GRID`), integer occupations (a zero-temperature energy). CP2K names
the LibXC exchange/correlation pairs explicitly so the PBEsol/revPBE/RPBE
parameters are unambiguous:

| Variant | Exchange | Correlation |
| ------- | -------- | ----------- |
| PBE | GGA_X_PBE | GGA_C_PBE |
| PBEsol | GGA_X_PBE_SOL | GGA_C_PBE_SOL |
| revPBE | GGA_X_PBE_R | GGA_C_PBE |
| RPBE | GGA_X_RPBE | GGA_C_PBE |

| Item | Value |
| ---- | ----- |
| Engine | CP2K 2026.2 (`cp2k.psmp`, EasyBuild `CP2K/2026.2-gmpflf-2026.03`) |
| Binary SHA256 | `454f88e4070ce3679e0e2d10db9b90f2ff1ec5fc74f2afea18fd2d801c8b6f79` |
| Inputs | `cp2k-inputs/<case>/input.inp`, exactly as run |

CP2K 2026.2 aborts analytical stress for `CORE_PPL GRID`
("Virial not debuged for CORE_PPL"), so the pins use CP2K's
`STRESS_TENSOR NUMERICAL` (independently converged strained calculations, same
Hamiltonian). CP2K prints compression-positive stress in bar, converted to GPa
by 1e−4. The public orthorhombic GPW method supports only the diagonal
xx / yy / zz stress, so only those three lanes are compared; no shear support
is claimed.

Gates (all cases): energy 5e−6 Ha, force 5e−5 Ha/Bohr per component, diagonal
stress 5e−5 Ha/Bohr³ per lane. Every lane of every variant is measured before
the case reports failure.

## pbe-family-cp2k-rks — H₂ RKS, PBEsol / revPBE / RPBE (captured 2026-10-27)

Tilted H–H geometry in the cell above.

The CP2K PBEsol energy is −1.158385101258297 Ha. An earlier native energy
(−1.15839043956 Ha) missed CP2K's Gaussian-core overlap term (+5.33892824e−6 Ha,
just above the gate); with that term included the CPU case agrees to
6.3e−10 Ha (checked 2026-11-05 on this archive's sources).

### Single-grid Γ RKS derivative check

The FP64 CPU replay used the archived inputs with CP2K 2026.2 (revision
`9e9476c`) and the public `GpwDft::build`, `forces` and `stress` calls in
`benchmarks/perf/periodic/periodic_dft.cpp`. The rows below give maximum
absolute discrepancies against the fresh CP2K output. The original pins
in `cp2k_rks_pins.h` remain the archived reference.

| Row | Energy (Ha) | Six force components (Ha/Bohr) | Diagonal stress (Ha/Bohr³) |
| --- | ---: | ---: | ---: |
| `gpw.h2-rks.pbesol` | 6.30e−10 | 4.54e−10 | 2.34e−9 |
| `gpw.h2-rks.revpbe` | 6.23e−10 | 1.69e−9 | 2.28e−9 |
| `gpw.h2-rks.rpbe` | 6.24e−10 | 5.53e−9 | 2.29e−9 |

CP2K builds the energy-weighted density in `qs_energy.F` and evaluates
ionic derivatives in `qs_force.F::qs_forces`. On CPU, the accepted DIIS
iterate supplies the energy and effective grid potentials. A final
unshifted diagonalization of its raw KS matrix supplies the occupied
orbital c and energy ε. Both derivative paths use P = 2ccᵀ and W = εP.
The overlap contribution to the force is +Tr(W ∂S/∂R). Each signed force
component is compared directly because the finite grid breaks continuous
translation symmetry.

At self-consistency the orbital variation cancels in the first derivative
of E − Tr(WS). Atomiverse differences this expression at fixed P and W
with strains ±0.002 and divides by −0.004 times the cell volume. CP2K
reconverges each strain in `force_env_methods.F::force_env_calc_num_pressure`.
The CPU solve uses depth-six DIIS, a 100-iteration limit, energy tolerance
and EPS_DEFAULT of 1e−10, and the default residual tolerance of 1e−5.

### CUDA single-grid Γ RKS projection

Before contraction, the grid builder counts retained samples per point.
The prefix sum gives each point its first storage slot. Scattering directly
from the basis buckets in basis order keeps periodic images adjacent for
summation and avoids copying the full sample list. For M retained samples
on G points and B basis functions this takes O(M + G + B) work.

At each active point g the CPU compact basis retains a screened vector
χ(g). The CUDA density and potential projections use that same list of
nonzero entries. Independent Gaussian product cutoffs change the tails
of the density and therefore the converged force.

One thread per active point computes ρ(g) = χ(g)ᵀ P χ(g). After the FFT
and XC operations, a thread adds w V_eff(g) χ(g) χ(g)ᵀ to one triangle
of the AO potential with FP64 atomics. A second kernel mirrors it. This
is the adjoint of the density projection under grid quadrature with
weight w. For k_g entries at g and n basis functions, the two projections
cost O(Σ_g k_g² + n²) plus clearing the grid. They share the sparse
basis and density buffer with the local pseudopotential force.

The raw KS eigenvectors produce canonical P and W in separate device
buffers. The accepted density remains available for the public result.
CUDA contracts the forces on device. Diagonal stress uses the CPU
fixed-density strain calculation after retrieval.

Two alternating FP64 CPU and CUDA runs per row used the public periodic
benchmark above. Across PBEsol, revPBE and RPBE, maximum absolute CUDA
errors against CP2K 2026.2 were below 6.30e−10 Ha, 5.53e−9 Ha/Bohr and
2.34e−9 Ha/Bohr³. The table bounds the largest relative error against
the corresponding CPU component in either run. The gate was 1e−9.

| H₂ functional | Energy | Six force components | Three diagonal stresses |
| --- | ---: | ---: | ---: |
| PBEsol | 9.78e−15 | 1.24e−13 | 3.84e−11 |
| revPBE | 2.25e−15 | 9.49e−14 | 6.39e−12 |
| RPBE | 3.55e−15 | 1.32e−13 | 3.31e−11 |

### PBEsol with one and eight occupied orbitals

The 2026-12-25 replay used CP2K 2026.2 (9e9476c), without dispersion.
The inputs are `tools/cp2k_oracle/inputs/gpw-d2/{off,water_off}.inp`.
[Printed lines and parsed values](pbesol.jsonl) come from the corresponding
records of `tools/cp2k_oracle/pin_gpw_d2.py` at 6bc74af04, using
`benchmarks.periodic.adapters.cp2k_observables`. The total energies were
−1.158385101258298 Ha for H₂ and −34.370427677428729 Ha for the water dimer.

Compile [pbesol.cpp](pbesol.cpp) as C++ and as CUDA, linking each to
`atomiverse`. Supply the atom count followed by one row of Z x y z per
atom in deck order and Bohr. Both clients use the same 12 × 11 × 10 Bohr
cell, one 80 Ry grid and a 200-iteration limit. H₂ uses DZV-GTH-PADE.
Water uses DZVP-MOLOPT-SR-GTH with GTH-PBE-q1 and GTH-PBE-q6.
The client checks convergence, Frame energy and all six virial slots
after public method calls. Compare the printed energy, signed xyz forces
and xx, yy, zz pressures in atomic units to the corresponding JSON values.
Require absolute errors ≤5e−6, 5e−5 and 5e−5 respectively and FP64
CUDA error ≤1e−9 relative to each CPU component (exact for zero).

For multiple occupied orbitals the two densities are sums of 2 cᵢ cᵢᵀ
and 2 εᵢ cᵢ cᵢᵀ over all occupied columns. Force setup and strain share
the same GTH integral routine. It selects the projector image nearest
the Gaussian product center. Near a half-cell tie, contracting the
multiply and add in only one build can change the selected image and
reverse an odd derivative. Sharing this host calculation preserves the
same rounding for the two force paths. CUDA contracts the coefficients
on device. Fixed-density diagonal strain runs on the host after retrieval.

For each ion A, setup evaluates the same Gaussian exp(−t/2) for the
core density and the local potential, with t = |r−R_A|²/rloc². Its
multipliers are Z_A/(2π rloc²)^(3/2) and the GTH polynomial in t,
respectively. The orthorhombic grid lets each axis reuse squared
minimum-image distances. For N ions this takes O(N(nx + ny + nz))
scratch and O(N nx ny nz) work in the worst case. Rows with the first
two axes already giving t > 1500 contribute zero in FP64. Both backends
use this host calculation during setup, including for unwrapped ions.

CPU forces use the same per-axis minimum images in one pass per ion.
With d = r−R_A, s = rloc, G = exp(−t/2), core normalization N and
local polynomial P, the weighted force contribution at each point is
w d G [N V_es + ρ (2 P′(t) − P(t))] / s². This follows by differentiating
the two Gaussian terms with respect to the ion center. The analytic
local route omits the ρ term here. The work and scratch bounds above
also apply to the force pass.

Both methods passed both records. The largest absolute errors across
the two methods and both systems were below 1.58e−8 Ha, 2.64e−5 Ha/Bohr
and 1.26e−7 Ha/Bohr³. Maximum relative CUDA errors were as follows.

| System | Energy | All force components | Diagonal stress |
| --- | ---: | ---: | ---: |
| H₂ | 9.01e−15 | 8.98e−14 | 1.51e−11 |
| Water dimer | 4.08e−14 | 2.88e−11 | 4.69e−11 |

## pbe-family-cp2k-uks — H₃ Γ UKS, PBE / PBEsol / revPBE / RPBE (captured 2026-10-28)

Three H atoms, integer Nα = 2 / Nβ = 1, at the PW H₃ geometry (in Å) in the
same cell; the single 80 Ry grid is 36 × 32 × 30. Each external
numerical-stress calculation converged twenty SCFs and printed spin counts 2/1
throughout. Besides the energy, all nine force components and the three
diagonal stress lanes, the case checks the electron counts from the public
density payload: Tr(PαS) = 2 and Tr(PβS) = 1.

The fixture does not qualify negative raw spin densities or the empty-β
endpoint; those derivative domains are separate open questions.

### Signed Γ UKS orbital energies

`cp2k_uks_levels.json` records CP2K 2026.2 output for each of the four
H₃ cases. In order, `levels_hartree` contains α 2 (occupied), β 1 (occupied)
and β 2 (empty). All three energies retain their sign and absolute reference.
The indexed `mo_lines` include the additional virtual orbital in each spin.
CP2K prints the final rows in `qs_mo_io.F:write_mo_set_to_output_unit`.
A PBE run with the timings threshold set to zero reported 48 calls to
`cp_fm_syevd_base` for the 24 two-spin SCF steps. The six basis functions
fall below the printed ELPA threshold of 64.

The companion decks use the original input with local data filenames,
numerical stress disabled, `ADDED_MOS 1` and the DFT MO print section.
Only the final tables after convergence enter the pin. The pin generator
requires the same 2/1 occupations and agreement with the original deck
within 1e−10 Ha for energy and 1e−8 Ha/Bohr per force component. Energy,
forces and diagonal stress in the JSON come from the original deck.

Run from the repository root with CP2K data in `CP2K_DATA_DIR` and
`ATV_BENCH_PERIODIC` pointing to the built `atv_periodic_dft` executable.

```bash
export OMP_NUM_THREADS=8
python tools/cp2k_oracle/pin_gpw_uks_levels.py --cp2k cp2k.psmp \
  --inputs tools/cp2k_oracle/inputs/gpw-uks-screening \
  --output regressions/gpw/pbe-family/cp2k_uks_levels.json
python -m benchmarks.periodic.gpw_uks_levels
```

The participant uses separate methods for `run(frame)` and `forces(frame)`.
It retains the single-grid local potential, 2/1 fixed occupations,
`eps_default = tol = 1e−10`, DIIS depth six and 100 iterations. The
absolute orbital gate is 1e−5 Ha per level, chosen at the scale of
`residual_tol` before comparison. This is an empirical tolerance.
The fixed-density diagnostic rebuilds each spin Hamiltonian at the
published density and checks each element of HC − SCε within 1e−5 Ha and
CᵀSC − I within 1e−8. Rebuilding H measures finite-SCF consistency because
the accepted raw Hamiltonian precedes the final density update.

The comparison also applies the original energy, full force, diagonal
stress and trace limits. With `--cuda` and `ATV_BENCH_PERIODIC_CUDA`
set, it additionally requires 1e−9 relative FP64 agreement with the CPU
for every signed component and each selected orbital.

### Empty β at default screening

Use the first two H sites of `h3_fixture.h`, set the local count to two,
and call `configure(method, 0)` for occupations (2, 0). Keep the 80 Ry
grid, 1e−10 Gaussian screening and 1e−5 Ha residual threshold. Compare
the energy and all four levels of each spin from `run(frame)` between
backends at 1e−9 relative. The external check is the energy within
5e−6 Ha. With the same data directory as above, run

```bash
cp2k.psmp -i tools/cp2k_oracle/inputs/gpw-uks-screening/gpw-h2-uks-pbe.inp
```

CP2K 2026.2 printed

```
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]             -0.857086624153416
```

### Compact Γ spin integration

The reference contraction is `collocate_density_spin` and
`integrate_potential_spin` in `src/cpu/gpw/internal/collocate.cpp`.
For each active point the device evaluates both
ρσ = Σᵤ χᵤ² Pσᵤᵤ + 2 Σᵤ χᵤ Σᵥ Pσᵤᵥ χᵥ, with the inner sum over v > u.
Using the same coalesced basis values in
Vσᵤᵥ = Σg w Vσ(g) χᵤ(g) χᵥ(g) preserves the energy derivative even when
several periodic images contribute to one orbital. No product weight
threshold depends on the trial density.

One warp contracts each active point for density, using CUB reductions
for both spins. Integration partitions the active list into chunks of
512 points. Setup marks the support of each group of four AOs with a
512-bit mask. Intersecting masks identify occupied upper 4×4 tiles.
Two CUB scans assign storage to occupied groups and tiles. The group
values are transposed for contiguous reads and missing entries are zero.
A tile records which 32-point slices contain a common point.

Each warp sums one pair over those slices for both spins. Two FP64
atomic adds combine its contributions with other chunks. A parallel
pass mirrors the upper triangles. The reduction order may vary.
For k nonzeros per point, n basis functions, C chunks, G occupied groups
and T occupied tiles, setup takes O(Σg k(g) + C n²) work and
O(C n + 512 G + T) extra storage. Each iteration takes
O(Σg k(g)² + 512 T + n²) work beyond the grid field calculation.
The setup uses 32-bit indices for the chunk groups and tile counts.

## Status

Last checked 2026-11-05 on CPU (Apple M4): all seven pins pass, energy within
1.1e−9 Ha, forces within 8.3e−8 Ha/Bohr, diagonal stress within 4.1e−9 Ha/Bohr³.
For the four single-grid Γ UKS H₃ cases, both public calls passed the
signed-level check against CP2K 2026.2 within 6.4e−8 Ha. Maximum CPU–CUDA
FP64 relative differences were below 1.1e−14 for energies, 9.6e−15 for
force components, 4.7e−12 for diagonal stress and 2.9e−14 for levels.
The H₂ empty-β spectrum at default screening agreed within 2.8e−13
relative. The restricted CUDA replays cover H₂ and water.

## References

- CP2K XC input: <https://github.com/cp2k/cp2k/blob/master/src/input_cp2k_xc.F>
- Perdew, Burke & Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996) — PBE;
  Perdew et al., *Phys. Rev. Lett.* **100**, 136406 (2008) — PBEsol;
  Zhang & Yang, *Phys. Rev. Lett.* **80**, 890 (1998) — revPBE;
  Hammer, Hansen & Nørskov, *Phys. Rev. B* **59**, 7413 (1999) — RPBE.

## Public Python RKS replay

`python_rks.jsonl` records CP2K 2026.2 on the three archived H₂ decks
(binary SHA256 `5b32a5171f6ca273d6fa7d8c47784edd9fa891104cde779b8440948ca01ee935`).
The periodic adapter selects the final unstrained FORCE_EVAL QS energy
(Ha), ordered atomic forces (Ha/Bohr) and signed numerical stress
diagonals (Ha/Bohr³, converted from bar) after NUMERICAL STRESS END.
From the repository root with the GPW extension installed, set
`ATV_BENCH_CP2K` to cp2k.psmp and `CP2K_DATA_DIR` to its data directory
for the first command.

```bash
PYTHONPATH=. python regressions/gpw/pbe-family/python_rks.py --pin
PYTHONPATH=. python regressions/gpw/pbe-family/python_rks.py
```

The replay uses the periodic benchmark controls (DIIS depth 6, energy
tolerance 1e−10 Ha, 100 iterations, EPS_DEFAULT 1e−10). CP2K uses Broyden
mixing with six vectors, α = 0.5, EPS_SCF 1e−10 and 200 iterations.
The gates above apply separately to the return values and Frame fields.
Moving atom one by a full cell along each axis preserves the reference.
A −0.4 Bohr x displacement must fail the energy and force gates before
the original geometry is restored on the same solver.

CP2K 2026.2 `force_env_calc_num_pressure` in `src/force_env_methods.F`
reconverges at fixed fractional coordinates for cell changes of ±0.001 Bohr.
For an orthorhombic cell, `write_stress_tensor` in `src/virial_methods.F`
gives compression-positive σₐₐ = −Lₐ (∂E/∂Lₐ) / Ω. GPW instead takes six
energy samples at relative strains ±0.002 with the converged density matrix P
and energy-weighted density W held fixed. The overlap term in E − Tr(W S)
accounts for the moving basis. Stationarity removes the first-order orbital
response. Only the diagonal is compared, at 5e−5 Ha/Bohr³ per component.
PBEsol must also retain signs (+, −, +). Both the SCF snapshot and Frame
energy must agree within 5e−6 Ha. The replay checks publication of σΩ,
including zero shear, after overwriting the metadata with sentinels.

### Restricted periodic grid contractions

CP2K 2026.2 uses the task lists in
`src/grid/cpu/grid_cpu_task_list.c` for collocation and integration.
Atomiverse groups the same quadrature points into spatial tiles. Each
column of the tile matrix X contains the sum of a contracted orbital over
periodic images, with the original per-image screening threshold. Columns
that vanish throughout the tile are omitted. With density matrix P and
quadrature weight w, the tile contributes

- density `ρ_g = Σ_u X_gu (XP)_gu`,
- Hamiltonian `Xᵀ diag(w V) X`,
- force on the center of orbital u along axis d equal to
  `−2 Σ_g w V_g (∂X_gu/∂R_d) (XP)_gu` for the grid term.

Derivative columns use their own support. The projection uses the
corresponding rows of P even where the orbital itself is screened.
The remaining Pulay, projector and ionic terms are unchanged.
For m points and k active orbitals, storage scales as O(mk) and the
two SCF contractions cost O(mk²) per tile. The force projection costs
O(mkq) for q active derivative columns along one axis. The tile sums
partition the original quadrature, with rounding differences from the
order of matrix multiplication and reduction.

### Python Monkhorst–Pack meshes

`python_k_mesh.jsonl` records CP2K 2026.2 FORCE_EVAL energies (Ha) and
ordered forces (Ha/Bohr) for the displaced diamond Si₄ inputs
`si4-rks-kpoints-pbe.inp` and `si4-rks-centered-kpoints-pbe.inp` in
`benchmarks/periodic/fixtures/`. Use the environment above to refresh and replay.

```bash
D=regressions/gpw/pbe-family
PYTHONPATH=. python "$D/python_k_mesh.py" --pin > "$D/python_k_mesh.jsonl"
PYTHONPATH=. python "$D/python_k_mesh.py"
```

Both decks use PBE, DZVP-MOLOPT-GTH, GTH-PBE-q4, one 100 Ry grid,
CORE_PPL GRID, EPS_DEFAULT 1e−12 and a full 1×1×2 grid without crystal
symmetry. CP2K uses EPS_SCF 1e−10 and Broyden mixing (α = 0.4, history 8).
The Python replay uses the periodic benchmark's DIIS depth 8, energy
tolerance 1e−10 Ha and residual tolerance 1e−5 Ha. Both allow 200 iterations.

In CP2K v2026.2, `kpoint_methods.F:kpoint_initialize` calls the generators
in `cryssym.F`. For one-based index i on an axis with n subdivisions,
`full_grid_gen` uses (2i − n − 1 + s)/(2n), where s is 1 on even axes
with Γ centering and 0 otherwise. Each point has weight 1/K. For this
real restricted Hamiltonian, H(−k) = H(k)*, so inversion partners contribute
conjugate densities. Combining their weights preserves real observables.
The ordinary z pair ±0.25 folds to −0.25 with weight 1. The centered points
0 and 0.5 are self-paired and retain weight 0.5 each.

The replay checks 16 electrons from the weighted occupied columns and
compares both full and folded calculations to the same full-grid pin.
For the returned results and Frame fields, absolute limits are 5e−6 Ha
on energy and 5e−5 Ha/Bohr on every force component, with zero relative
tolerance. Swapping centering must fail both limits. The native periodic
benchmark checks diagonal stress separately.

For both sampling choices, the ordinary grid gave maximum errors of
1.90e−6 Ha and 1.78e−7 Ha/Bohr. The centered grid gave 1.91e−6 Ha
and 2.36e−7 Ha/Bohr (upper bounds rounded up). Comparing each calculation
with the other grid gave energy errors above 0.0266 Ha and maximum force
errors above 0.00129 Ha/Bohr in both directions.

## Python Γ UKS energy, forces and signed spin

From the repository root with the GPW extension and benchmark dependencies
installed, run the following commands. The first command reads the archived
CP2K 2026.2 results in `cp2k_uks_levels.json`. The second runs a separate
cold force benchmark with CP2K and its own data directory on the search path.

```bash
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
python -m benchmarks.periodic.gpw_uks_python
python -m benchmarks.periodic.gpw_uks_python --cp2k cp2k.psmp
```

The H₃ cases build independent methods for `run` and `forces`. Both calls
must converge and publish the energy in eV. The returned forces must match
the Frame columns exactly. After conversion to atomic units the absolute
limits are 5e-6 Ha for energy and 5e-5 Ha/Bohr for each ordered Cartesian
force component without subtracting the mean. The signed Mulliken sum
equals Tr[(Pα − Pβ)S] = 2 − 1 within 1e-8 electron. The table gives the
largest absolute differences observed for each functional across both calls.

| XC | Energy (Ha) | Force (Ha/Bohr) | Spin (electrons) |
|---|---:|---:|---:|
| PBE | 1.047e-9 | 4.924e-9 | 1.34e-15 |
| PBEsol | 1.047e-9 | 8.233e-8 | 1.23e-15 |
| revPBE | 1.040e-9 | 5.748e-9 | 2.23e-16 |
| RPBE | 1.044e-9 | 6.595e-9 | 7.78e-16 |

As a negative control, exchange the solver's alpha and beta counts after
validation just before the native build. Energy and forces still pass for
every functional. Both calls fail the signed check by two electrons.

The timing deck replicates the PBE cell three times along each axis
(81 H atoms, 162 basis functions, 54 alpha and 27 beta electrons). It
removes numerical stress, keeps the original single grid and uses one
energy-and-force SCF per participant. Both have a 100-step limit.
CP2K checks density convergence with EPS_SCF = 1e-10. Atomiverse checks
both the energy change and maximum orthogonalized spin commutator at
1e-10. These criteria use different norms. The timed calls include
method construction and build for Python and process startup for CP2K.
