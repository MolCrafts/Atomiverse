# Plane-wave DFT: CPU and CUDA PW

Gate each case against live Quantum ESPRESSO 7.6 `pw.x`: energy including
−TS when smeared within 1e-5 Ha, every force component within 1e-4 Ha/Bohr,
and all six stress components within 2e-3 eV/Å³. Keep decks and reference
records together under `regressions/pw/` and record the oracle pin script.

## pending

Wave 5 · 2026-12-15 · dev `135522822` · **56 pending**. Census ranks 1 and 2
moved to in_progress and done respectively. Ranks 5 and 8
include the two blocked stress branches once each. Ranks 57–58 add
species spin initialization and an external magnetic field. Completed
branch work is excluded even where dev still lacks the merge.

Use Tack/Lavas A100 sm_80 for all execution. Match input, MPI ranks, OpenMP
and BLAS threads across live QE 7.6, CPU and CUDA. Record fresh cold and
warm whole-observable timings, raw output and offline pin commands. Apply
the gate above against QE and CUDA against CPU for every case, with stress
compression positive in xx, yy, zz, xy, xz, yz order. Each backend must run
at least 1.20x faster than QE and CUDA at least 2.00x faster than CPU.
Report timings separately from build, test and accuracy status. Only the
workflow judges speed. Document equations, cost and equivalence for new
algorithms. Analytic tensors require zero strain fallback, full-SCF strain
and rotation controls. QE paths default to `PW/src/` at `qe-7.6` (9f93dde).

3. `pw-nc-f-projectors` (cpu, cuda) — PR #37, `autodev/pw-nc-f-projectors`
   at `5097c9929`. CUDA was 1.19x faster than CPU. Retain l=3 harmonics,
   radial derivatives and the independent projector controls.
4. `pw-d2-dispersion` (cpu, cuda) — PR #38, `autodev/pw-d2-dispersion`
   at `9a7ac8038`. CUDA was 1.50x faster than CPU on skew SiC. Retain
   the water image, cutoff, shear and dispersion-off controls.

For ranks 3–4 only CUDA speed remains open. Keep the CPU reference fixed.
After qualification update the existing PR, mark it ready and comment the
new numbers. Do not open duplicate PRs.

5. `pw-analytic-stress-cuda-gamma-uks-fd` (cuda) — Requalify
   `autodev/pw-analytic-stress-cuda-gamma-uks-fd` at `e110193ad` after
   device residency is restored. The A100 trace found 1,826 D2H transfers
   and 1,570 stream synchronizations despite six passing live comparisons.
   Repeat the six live cases and trace the entire final sweep. Tensor-only
   residency and numerical agreement did not clear the previous trace.
6. `pw-analytic-stress-cuda-multik` (cuda) — Replace Γ-only assembly with
   weighted Bloch RKS/UKS tensors for fixed and FD fillings; include shifted
   and full meshes, one global μ when smeared, and nonlocal projectors.
7. `pw-analytic-stress-cpu-empty-spin` (cpu) — Use `autodev/pw-analytic-stress-cpu-empty-spin`
   (no implementation delta at `60b3b120a`). Extend the fixed Γ LSDA
   exception in `src/cpu/planewave/pw_solver.cpp:1118` to general k and
   PBE-family fixed spins and nominally empty Gaussian channels. Distinguish
   exact zeros from finite tails in the functional virial. Include MP
   endpoints with PR #34 integrated; do not count a
   fixed-only pass as closure. FD already bypasses the nominal count guard.
   Own separate `regressions/pw/empty-spin/` decks and pin script; no CUDA
   solver or PBE-family fixture edits. Compare `stress.f90:stress` and
   `stres_knl.f90:stres_knl` with spin-resolved `sum_band.f90:sum_band`.
8. `pw-analytic-stress-cpu-mp` (cpu, cuda) — Continue
   `autodev/pw-analytic-stress-cpu-mp` at `eac0d18ba` after integrating
   PR #35’s residency changes and PR #34’s qualified signed-density XC. On dev, `pw_solver.cpp:1114`
   restricts analytic MP1 to PBE at actual Γ. Preserve
   the qualified CPU MP1 matrix and reproduce it on device, including signed
   occupations, shared μ and entropy. Recheck all 20 live cases and controls; CPU accuracy alone did not clear speed.
9. `pw-anisotropic-k-mesh` (cpu, cuda) — Expose QE `K_POINTS automatic`
   dimensions and independent half shifts (`setup.f90:552`). The internal
   generator accepts them but `pw_setup.cpp:561` repeats one integer and
   `:591` checks its cube. Pin 2×3×1 with 1 0 1 shifts and unshifted control;
   preserve fractional points under strain. This is input support, not the
   analytic Bloch tensor of rank 6.
10. `pw-explicit-k-weights` (cpu, cuda) — Accept QE `K_POINTS crystal`
   lists (`setup.f90:558`), not just the equal weights of `kpoint.cpp:12`.
   Check a non-grid list with unequal weights, a permutation and uniform
   rescaling. Use normalized weights throughout shared-μ filling, density,
   entropy and derivatives. This is distinct from fixed band populations.
11. `pw-analytic-stress-cuda-gaussian` (cuda) — Gaussian RKS/UKS free-energy
   tensor at Γ and general k, not just smeared energies and numerical stress.
12. `pw-analytic-stress-cuda-empty-spin` (cuda) — Match CPU endpoint and
   finite spin-XC boundary derivatives without host numerical epilogues.
13. `pw-uspp` (cpu, cuda) — Generalized overlap, augmentation charge and
    potential, projector and augmentation derivatives; not UPF parsing alone.
14. `pw-paw` (cpu, cuda) — PAW reconstruction, one-centre terms and their
    derivatives in addition to the ultrasoft machinery.
15. `pw-periodic-hybrids` (cpu, cuda) — Periodic exact exchange including
    k coupling, singularity treatment and derivatives for global and screened hybrids.
16. `pw-noncollinear` (cpu, cuda) — Two-component spinors, vector
    magnetization and XC with a genuinely canted magnetic reference.
17. `pw-soc` (cpu, cuda) — Fully relativistic spin-orbit projectors and
    derivatives on spinors; require an SOC-sensitive reference.
18. `pw-periodic-meta-gga` (cpu, cuda) — Periodic kinetic-density dependent
    XC operator and tensor, not just molecular functional support.
19. `pw-hubbard` (cpu, cuda) — PW DFT+U with matched QE projectors and
    occupation derivatives; GPW Mulliken results are not a PW pin.
20. `pw-external-nc-cuda` (cuda) — Accept CPU's external scalar NC provider
    contract beyond builtins and qualify its off-diagonal KB tensor and forces.
21. `pw-dfpt-mp` (cpu, cuda) — Replace probability-based response projectors
    for signed MP occupations. The ground-state gate is necessary but cannot
    qualify response: require an independent QE phonon reference as well.
22. `pw-cold-smearing` (cpu, cuda) — Add Marzari–Vanderbilt cold occupations
    and entropy (`Modules/wgauss.f90`, `Modules/w1gauss.f90`, index −1).
    Check a metal where Gaussian and cold fillings differ at equal width.
23. `pw-constrained-spin-smearing` (cpu, cuda) — Support the two-Fermi-energy
    branch of `weights.f90:weights` at fixed total magnetization. Verify both
    electron counts and distinct chemical potentials; multiplicity currently
    only seeds a shared-μ smeared calculation.
24. `pw-tetrahedron-occupations` (cpu, cuda) — Implement `weights.f90:weights`
    tetrahedron integration on regular meshes. Qualify Blöchl, linear and
    optimized weights separately on a partially filled band, not by taking
    a small Gaussian width.
25. `pw-periodic-xc-provider` (cpu, cuda) — Admit batched external XC in
    PW with spin/sigma derivatives and matching energy-density units. Pin a
    provider-driven spin GGA against QE, proving the builtin was not used.
26. `pw-standalone-pw92` (cpu, cuda) — Expose Slater/PW92 independently
    of VWN5 and PBE. Re-pin displaced Si and spin-polarized H₃ with QE's
    printed XC identity and a VWN control. `regressions/pw/rks/REFERENCE.md:5`
    rejects the historical Si timing twins; PBE's internal PW92 is not LDA.
27. `pw-nonlocal-correlation` (cpu, cuda) — Bring self-consistent vdW-DF
    and rVV10 to PW. Check each on a skew layered cell with nonzero
    interlayer force and shear; neither GPW nor pairwise D3 qualifies.
28. `pw-explicit-band-occupations` (cpu, cuda) — Match QE `occupations='from_input'`
    at one k point with prescribed fractional spin-band weights. Preserve
    them through SCF and derivatives without a thermal entropy term; integer
    band counts and a fitted smearing width do not reproduce this contract.
29. `pw-two-chemical-potentials` (cpu, cuda) — Match `gweights_twochem`
    on an excited semiconductor with a prescribed conduction population.
    Check valence and conduction counts, separate chemical potentials and
    both entropy contributions; use an equilibrium control at equal total charge.
30. `pw-fixed-charge` (cpu, cuda) — Support QE `tot_charge` in a periodic
    cell with a compensating background. `src/cpu/planewave/internal/nc_potential.cpp:62`
    sums neutral valences and `src/cpu/planewave/internal/pw_setup.cpp:427`
    uses that count unchanged. Check neutral and oppositely charged displaced
    cells, N = ΣZval − charge, the G=0 convention and the volume derivative.
    Do not change ionic valences or fit a chemical potential to emulate charge.
31. `pw-grand-canonical` (cpu, cuda) — Match `gweights_mix` at externally
    fixed μ with variable electron count. Establish a QE-supported electrostatic
    boundary and energy convention before pinning two potentials. Require a
    charge change and all six printed stresses, not a fixed-N replay.
32. `pw-2d-coulomb-cutoff` (cpu, cuda) — Match `assume_isolated='2D'`
    on a displaced polar slab at two vacuum heights. Include truncated
    Hartree, local ionic and Ewald terms and their derivatives. A larger
    three-dimensional vacuum box is not the same Hamiltonian.
33. `pw-esm` (cpu, cuda) — Match `assume_isolated='esm'` at fixed charge
    before coupling to rank 31. Compare vacuum and metallic boundaries on
    an asymmetric slab; require a nonzero image response. Do not substitute
    zeroes for any stress entries the oracle does not supply.
34. `pw-ts-dispersion` (cpu, cuda) — Match `vdw_corr='TS'` with periodic
    density-dependent Hirshfeld volumes. Compare two inequivalent sites
    under displacement and shear; fixed free-atom coefficients do not qualify.
35. `pw-mbd-dispersion` (cpu, cuda) — Match `vdw_corr='MBD'` on a periodic
    molecular crystal. Resolve the many-body contribution against a pairwise
    control and verify the oracle build supplies all derivatives before pinning.
36. `pw-xdm` (cpu, cuda) — Match `vdw_corr='xdm'` with identical functional,
    damping parameters and free-atom data. Require a live correction-on/off
    pair, not the reimplementation pins flagged in roadmap §7.
37. `pw-slab-electric-field` (cpu, cuda) — Match `tefield` and `dipfield`
    on an asymmetric slab, with the sawtooth discontinuity in vacuum.
    Compare opposite fields and dipole correction on/off. See `v_of_rho.f90:93`
    and `forces.f90:281`. Require six live printed stresses; distinguish
    the printed tensor from a full field derivative. Not Berry enthalpy.
38. `pw-dfpt-cuda` (cuda) — Match CPU fixed/FD/Gaussian Γ and finite-q
    response separately from signed MP. Require independent dynamical
    matrices from QE phonons in addition to the ground-state gate.
39. `pw-bands-dos-cuda` (cuda) — Reuse accepted PW state for device NSCF
    bands and DOS; compare spin-resolved eigenvalues and integrated counts
    on matched meshes, not only gap character.
40. `pw-berry-cuda` (cuda) — Reuse converged orbitals for string overlaps;
    match QE polarization changes modulo the polarization quantum.
41. `pw-mlwf-cuda` (cuda) — Match CPU localized-orbital centers modulo
    lattice translations and spreads with independent QE-linked Wannier
    evidence. No implicit second SCF for ranks 39–41.
42. `pw-aimd-reuse` (cpu, cuda) — Predict density and orbitals across geometry
    and cell changes, preserving accepted history across rejected trials.
    Compare snapshots to fresh QE, then check drift and repeatability over
    a trajectory. A single BOMD example does not qualify state reuse.
43. `pw-multi-gpu` (cuda) — Distribute PW work across devices without
    duplicating the full solve. Check single-device and CPU parity against
    live QE. Requires a multi-device allocation beyond the one-A100 recipe.
44. `pw-berry-electric-field` (cpu, cuda) — Match self-consistent `lelfield`
    electric enthalpy on a displaced insulating NC cell at zero and opposite
    fields. Check ionic forces and the printed tensor. `stress.f90:169`
    disables both explicit field stress calls; a match cannot certify those
    terms. USPP with Berry fields returns no tensor. Frozen-potential polarization in
    `src/cpu/planewave/berry_polarization.cpp:118` and rank 40 do not feed
    the field back into the orbitals.
45. `pw-3d-rism` (cpu, cuda) — Couple periodic PW density to a converged
    solvent distribution. Pin solvent data, closure and temperature for a
    displaced polar solute and a solvent-off control. Require a nonzero
    solvation free-energy change and the contributions from `force_rism`
    (`forces.f90:216`) and `stres_rism` (`stress.f90:200`) in the totals.
    Verify the job image supplies the required model before qualification.
46. `pw-hubbard-intersite` (cpu, cuda) — Beyond rank 19's on-site U,
    match QE DFT+U+V generalized occupations across periodic images.
    Use a displaced multi-k cell with atomic projectors, fixed U and V on/off;
    require a nonzero intersite signal, forces and shear. See QE 7.6
    `force_hub.f90:dngdtau_k` and `stres_hub.f90:dngdepsilon_k`.
    Use one OpenMP thread for the QE force path and both participants.
47. `pw-charged-gate` (cpu, cuda) — After fixed charge, match QE's planar
    countercharge at two `zgate` positions on a charged slab with orthogonal
    z axis. Include ion–gate and gate self-energy and `forcegate` from
    `add_gatefield.f90:add_gatefield`. Require all six printed stresses
    before qualification. Uniform background alone does not reproduce it.
48. `pw-irreducible-k-mesh` (cpu, cuda) — Match `setup.f90:530` and
    `kpoint_grid` star reduction with and without time reversal. On a
    symmetry-preserving internal displacement verify fewer solved points,
    multiplicities, reconstructed density and rotated vector/tensor sums
    against a full mesh. Break the symmetry and check the stars change.
    Supplying a manually reduced list does not implement symmetry discovery.
49. `pw-density-cutoff` (cpu, cuda) — Match `input.f90:set_cutoff` for
    explicit `ecutrho`. `internal/pw_setup.cpp:467` fixes the density sphere
    to four times the wavefunction cutoff. Hold `ecutwfc` fixed and verify
    default and enlarged density mode sets, FFT maps, XC and derivatives
    on a skew NC cell. Padding the same retained sphere is not sufficient.
50. `pw-same-element-species` (cpu, cuda) — Match `input.f90:pos_iosys`
    species labels independently of Z. `internal/nc_potential.cpp:41`
    rejects a second potential for one element. Use distinct scalar NC
    files for two Si labels, swap assignments and permute rows; check the
    energy change, tag-resolved forces and stress without inventing Z values.
51. `pw-bare-coulomb-ions` (cpu, cuda) — Match the `tcoulombp` branches of
    `upflib/vloc_mod.f90:vloc_of_g` and `dvloc_of_g`. The smooth-origin
    provider contract cannot represent a singular point ion by sampling.
    Pin displaced periodic H₂ at two cutoffs with QE reporting a 1/r pseudo;
    check the zero mode, Ewald cancellation, force and shear against live QE.
52. `pw-standalone-pz81` (cpu, cuda) — Expose Slater exchange with
    Perdew–Zunger correlation for both unpolarized and spin densities.
    QE `XClib/qe_dft_refs.f90:375` and `XClib/qe_drivers_lda_lsda.f90:277`
    distinguish this model. `regressions/pw/rks/REFERENCE.md:7` identifies
    native LSDA as VWN5. Compare displaced skew Al with FD occupations and
    magnetic H₃ against explicit QE PZ and VWN controls, holding the NC
    files fixed. Capture printed XC identities, spin populations and the
    full observable gate; a filename containing `pz` is not XC selection.

53. `pw-periodic-blyp` (cpu, cuda) — Qualify periodic BLYP on displaced Si₂
    and spin-polarized skew H₃, with matched PBE controls. CUDA rejects
    BLYP at `src/cuda/planewave/pw_solver.cu:266` and in device density.
    Verify QE `XClib/qe_dft_list.f90:120–122` IDs 1,3,1,3,0,0, B88
    exchange and LYP local and gradient terms (`becke88`, `lyp`, `glyp`).
    Require live CPU qualification and all CUDA derivatives. CPU analytic
    dispatch at `pw_solver.cpp:1109` also excludes BLYP, so qualify a
    closed-form CPU tensor separately within this item's reference work.
54. `pw-modified-kinetic-energy` (cpu, cuda) — Match QE's variable-cell
    kinetic functional at nonzero `qcutz`. In Ry, `g2_kin.f90:g2_kin`
    adds qcutz × [1 + erf((|G+k|² − ecfixed)/q2sigma)] to the diagonal.
    `stres_knl.f90:63–66` weights kinetic stress by its full derivative.
    `src/cpu/planewave/internal/frozen_operator_virial.cpp:16–30` uses
    only the quadratic dispersion. Pin displaced skew Si₂ with a populated
    shell in the transition region and a zero-qcutz control, holding basis
    and density cutoffs fixed. Require a resolved energy and stress change
    and check shear against full-SCF strains.
55. `pw-variable-cell-cuda` (cuda) — Bring CPU PW isotropic cell relaxation
    to CUDA Minimize. QE `move_ions.f90:117–121` adds external pressure
    work and calls `cell_force`. The CPU case in
    `regressions/pw/variable-cell/REFERENCE.md:38–65` uses an internal
    equilibrium pin. Requalify CPU against live QE before CUDA parity.
    Use expanded Si₂ with fixed fractional coordinates and isotropic
    `vc-relax` at zero and nonzero pressure. Compare E, forces and stress
    on identical starting, intermediate and final cells from single-point
    decks. Check pressure sign, volume response and the same stopping
    tolerance. Time the complete relaxation and verify device-resident
    cell updates with one accepted SCF state supplying forces and stress.

56. `pw-atomic-magnetization-constraint` (cpu, cuda) — Match QE
   `constrained_magnetization='atomic'` for collinear spins. In
   `input.f90:1531–1558` the targets are species dependent. In
   `add_bfield.f90:add_bfield`, `get_locals` supplies site moments for
   λ Σᵢ (mᵢ − mᵢ,target)² and the corresponding potential. PW exposes
   multiplicity and a global moment only. Pin inequivalent magnetic sites
   on a skew displaced cell with two penalty strengths and a constraint-off
   control. Check site moments, penalty and the live total tensor and forces.
   Distinguish printed derivatives from any omitted moving-region terms.
   A global fixed spin count (rank 23) cannot enforce local targets.

57. `pw-species-spin-seeds` (cpu, cuda) — Match QE initial collinear
    magnetization by species. In `input.f90:1483–1499`, any magnitude
    ≥1 switches the whole list to moments divided by valence before
    clipping. `atomic_rho.f90:atomic_rho_g` weights each species separately.
    The PW multiplicity seed cannot specify opposite local polarizations.
    Use two magnetic species with compensating moments, equivalent fractional
    and absolute seeds, and a parallel control. Check the initial spin
    density and final magnetic branch with live free energy, forces and
    stress. Release the moments during SCF, unlike rank 56.
58. `pw-external-magnetic-field` (cpu, cuda) — After rank 16, match QE
    `B_field` for noncollinear spins. `input.f90:1617–1636` selects
    i_cons=4 and excludes simultaneous constraints. `v_of_rho.f90:77`
    calls `add_bfield.f90:229–248` to shift the spin potential. Pin a
    displaced cell with zero and opposite transverse fields, resolve the
    vector magnetization response and check the printed free energy,
    forces and six stresses. A starting spin direction alone cannot
    represent a field that persists throughout SCF.

## in_progress

**2026-12-14 maintainer rule: CUDA must run at least 2.00x faster than CPU**
(and CPU at least 1.20x faster than QE 7.6). CUDA may use its own algorithm
designed for the GPU; results must match the CPU path within tolerance, the
CPU path is the reference. Continue the following PRs on their kept branches.

- `pw-device-synchronization` (cpu, cuda) — 2026-12-15, wave 5, rank 1,
  attempt 1, PR #35. Continue `autodev/pw-device-synchronization` at
  `e5a96b6b1` next wave. Verification failed because neither CPU nor CUDA
  built. No new accuracy verdict or timings were available from verification.
  - Tack `pw-device-synchronization-cpu-cuda-verify-e5a96b6b1` —
    `c-0553b2fb-788`, `JOB_STATE_FAILED`.
  - Earlier port job `pw-device-synchronization-cuda-port3` —
    `c-d9009ba4-d46` completed. All 15 DeviceBandSolver tests passed.
    On Si₂ CPU ran 1.58x faster than QE and CUDA ran 1.22x faster than CPU
    and 1.92x faster than QE. On H₃ CPU ran 11.65x faster than QE and CUDA
    ran 1.66x slower than CPU and 7.02x faster than QE.
  - Recheck both decks separately. Keep CPU fixed and restrict changes to
    CUDA internal/device_solver, its units and pbe-family evidence. Profile
    projected Jacobi and graph replay while preserving device-side acceptance
    and certification.
- `pw-nc-f-projectors` (cpu, cuda) — PR #37, `autodev/pw-nc-f-projectors`. CUDA 1.19x faster than CPU; needs 2x. CPU 1.23x faster than QE.
- `pw-d2-dispersion` (cpu, cuda) — PR #38, `autodev/pw-d2-dispersion`. CUDA 1.50x faster than CPU; needs 2x.

PR #32 (`pw-nc-upf-kb-force`, CUDA 3.47x faster than CPU) already meets the rule.

## done

- `pw-nlcc` (cpu, cuda) — 2026-12-15, wave 5, rank 2.
  PR #33, kept branch `autodev/pw-nlcc` at `a363f9d6f`, unmerged into
  `dev`. Accuracy was exact. CPU ran 1.24x faster than QE 7.6. CUDA ran
  2.86x faster than CPU and 3.55x faster than QE.
  - Tack `pw-nlcc-cpu-cuda-simplify-74b07d80b` — `c-eb3e7c74-61b`,
    `JOB_STATE_SUCCEEDED`.
  - All 29 tests and live QE accuracy checks passed in the first optimization.
    The CUDA change added 0.005 s to aggregate warm time and was discarded.
    Baseline CUDA ran 2.89x faster than CPU and 3.49x faster than QE.
    The worktree was clean at `3e3939450` after build and profiling cleanup.
    Tack `pw-nlcc-cpu-cuda-opt1-3e3939450` — `c-07ace49d-ea1`,
    `JOB_STATE_SUCCEEDED`.
  - The second optimization ran only 1.01x faster than baseline.
    Tack `pw-nlcc-cpu-cuda-opt2-3e3939450` — `c-5d439000-9bc` completed.

- `pw-mp-density-boundary` (cpu, cuda) — 2026-12-15, wave 4, rank 1.
  PR #34, kept branch `autodev/pw-mp-density-boundary` at `7d3af78a3`,
  unmerged into `dev`. Accuracy was exact. CPU ran 11.71x faster than QE
  7.6. CUDA ran 2.02x faster than CPU and 23.67x faster than QE.
  - CUDA ran 1.59x faster than its optimization baseline. All 10 scoped
    tests and live QE accuracy checks passed. Reusing Ewald derivatives
    improved no deck, so the change was discarded. Reference CUDA took
    0.220224 s, 2.11x faster than CPU and 23.97x faster than QE. The +xx
    candidate ran only 1.93x faster than CPU. The worktree was clean.
  - Tack `c-e6012725-8fa` — `JOB_STATE_SUCCEEDED` in
    `/mdata/lijichen/molcrafts/.tack-autodev-runs/mp-boundary-both-opt2-a3r1`.
  - Wave 3, attempt 2 at `0dc3c6b61`. CPU ran 11.18x faster than QE
    and CUDA ran 1.20x faster than CPU.
  - Tack `pw-mp-density-boundary-cpu-cuda-simplify-r2` — `c-e460754b-a70`,
    `JOB_STATE_SUCCEEDED`, run `a158a4049a0543018761e34befe10cd3`.
  - Wave 2, attempt 1 at `bf48a6be2`. CPU ran 9.81x faster than QE
    and CUDA ran 1.11x faster than CPU.
  - Tack `pw-mp-density-boundary-cuda-simplify-a16` — `c-e3e139c3-caa`,
    `JOB_STATE_SUCCEEDED`, run `9ecd145417de4372aca4194f21c04e4f`.

- `pw-periodic-dispersion` (cpu, cuda) — 2026-12-15, wave 4, rank 2.
  PR #36, kept branch `autodev/pw-periodic-dispersion` at `f6beb4b8f`,
  unmerged into `dev`. Accuracy was exact. CPU ran 4.27x faster than QE
  7.6. CUDA ran 3.93x faster than CPU and 16.78x faster than QE.
  - Across seven optimization rounds CUDA ran 1.58x faster than baseline,
    1.15x faster than baseline, 1.25x faster than baseline, 1.39x faster
    than baseline, 1.01x faster than baseline, 1.29x faster than baseline
    and 1.01x faster than baseline, respectively.
  - All scoped tests and 23 accuracy cases passed. On the original 20
    decks, unchanged CUDA ran 4.31x faster than CPU and 18.80x faster
    than QE. The experiment ran 1.04x slower than baseline and was
    discarded. The worktree was clean at `d46b7144d` after cleanup of
    build and profiler output.
  - Tack `c-17ddf899-1ad` — `JOB_STATE_SUCCEEDED` in
    `/mdata/lijichen/molcrafts/.tack-autodev-runs/pw-periodic-dispersion-both-opt8-paired`.

- `pw-nc-upf-v1` (cpu, cuda) — 2026-12-15, wave 3, rank 1.
  Kept branch `autodev/pw-nc-upf-v1` at `5f5026a01`, still unmerged.
  Accuracy classification was exact. On coupled positional Si₂ at Γ and
  2×2×2, CPU ran 1.30x faster than QE 7.6. CUDA ran 2.17x faster than
  CPU and 2.81x faster than QE. Both cleared the target of 1.20x faster
  than QE and CUDA cleared the target of 2.00x faster than CPU.
  - Tack `pw-nc-upf-v1-both-simplify-5f5026a01` — `c-fbf3fcc8-298`,
    `JOB_STATE_SUCCEEDED`, run `b3a3069695834df0814b68cd7000e149`.
  - The first optimization candidate passed all 27 scoped tests, two
    parser tests and 32 live QE comparisons per backend. Maximum errors
    were 1.415e-6 Ha, 3.177e-6 Ha/Bohr and 9.928e-7 eV/Å³. The paired
    best-of-three warm CPU total did not improve, so the candidate was
    discarded and the worktree left clean. Cold/best-warm times in seconds
    were CPU 2.505/2.523, CUDA 1.331/1.129 and QE 3.816/3.773 at Γ,
    and CPU 6.384/6.384, CUDA 2.960/2.931 and QE 7.614/7.534 at 2×2×2.
    On warm totals CPU ran 1.27x faster than QE and CUDA ran 2.19x faster
    than CPU. The second optimization ran only 1.01x faster than baseline.
  - Tack `pw-nc-upf-v1-both-opt1-profile-18cc0cde1` — `c-8542f72d-4df`
    and `pw-nc-upf-v1-both-opt1-planes-18cc0cde1` — `c-a60f7d27-a5e`
    both succeeded. The verification key returned the completed job
    `pw-nc-upf-v1-both-verify-18cc0cde1` — `c-c3b74ebf-865`, `JOB_STATE_SUCCEEDED`.
  - Wave 2, attempt 2 at `abe883dd2`. On coupled positional
    Si₂ at Γ and 2×2×2, CPU ran 1.18x faster than QE 7.6 against a target
    of 1.20x faster than QE. CUDA ran 2.27x faster than CPU and 2.69x
    faster than QE. Retain the full-D and diagonal v1/XML controls in
    `regressions/pw/nc-upf-v1/`.
  - Tack `pw-nc-upf-v1-both-simplify-df72b7c0c` — `c-b84542c6-f91`,
    `JOB_STATE_SUCCEEDED`, run `2d4a3057b07c458985a6da9457f87188`.
  - Wave 1, attempt 1 at `2325559c3`. CPU was 1.18x slower than QE
    and CUDA was 1.95x faster than CPU.
  - Tack `pw-nc-upf-v1-cuda-simplify-ede4f996` — `c-5cc58d99-a17`,
    `JOB_STATE_SUCCEEDED`, run `ff408a3a436145ce905a552c1b4b0947`.
  - Earlier verification in `pw-nc-upf-v1-both-verify` — `c-9fa79bf4-742`,
    `JOB_STATE_SUCCEEDED`, run `df507ac9922a4079be09d3b45ce3a7e3`.

- `pw-pw86pbe` (cpu, cuda) — 2026-12-15, wave 1, rank 2.
  Kept branch `autodev/pw-pw86pbe` at `0f9f50d73`, still unmerged.
  Accuracy classification was exact. On the combined Si₂ and H₃ benchmark,
  CPU was 1.77x faster than QE 7.6. CUDA was 2.26x faster than CPU and
  3.99x faster than QE. Both cleared the target of 1.20x faster than QE.
  CUDA ran 1.15x faster than its first optimization baseline and 1.39x
  faster than its second.
  - Tack `pw-pw86pbe-cpu-simplify-cont4` — `c-c6548347-843`,
    `JOB_STATE_SUCCEEDED`, run `bf95287130c349b49e0e708e4c80e2fd`.
  - Tack `pw-pw86pbe-cuda-simplify-cont4` — `c-2deefbdb-c37`,
    `JOB_STATE_SUCCEEDED`, run `d1162dd2625e4b84b6b5f48e72cea3d9`.

- `pw-d2-dispersion` (cpu, cuda) — 2026-12-14, wave 1.
  Kept branch `autodev/pw-d2-dispersion` at `9a7ac8038`, still unmerged.
  Verified skew displaced PBE SiC. Accuracy was exact. CPU was 2.89x faster
  than QE 7.6. CUDA was 1.50x faster than CPU and 4.32x faster than QE.
  Both cleared the target of 1.20x faster than QE. CUDA ran 1.14x faster
  than its first optimization baseline and 1.07x faster than its second.
  - Tack `pw-d2-dispersion-both-verify3` — `c-798a78be-eef`,
    `JOB_STATE_SUCCEEDED`, run `5234920f91f343ac922f9fb33f4a7fb5`.

  Earlier wave 4 water verification at `5576292b0` on 2026-12-14.
  All eight scoped unit tests passed. CPU and CUDA passed all seven D2 decks,
  covering cross-boundary pairs, scaling, cutoff, self images, shear and
  dispersion-off controls. Live QE 7.6 reproduced the archived pins exactly.
  Skew H₂O, best of three warm runs, one MPI rank, one OpenMP thread and
  one OpenBLAS thread:
  - D2 on: CPU 3.54x faster than QE; CUDA 5.35x faster than QE and 1.51x faster than CPU.
  - D2 off: CPU 3.53x faster than QE; CUDA 5.19x faster than QE and 1.47x faster than CPU.
  - Tack `pw-d2-dispersion-cuda-verify` — `c-39c789a4-086`, `JOB_STATE_SUCCEEDED`.
    Build tree cleaned; verification left the worktree unchanged.

- `pw-nc-f-projectors` (cpu, cuda) — 2026-12-14, wave 1, rank 1.
  Kept branch `autodev/pw-nc-f-projectors` at `5097c9929`, not merged into
  `dev`. Accuracy: exact. CPU 1.23x faster than QE 7.6; CUDA 1.19x faster
  than CPU and 1.47x faster than QE 7.6. Both meet the requirement to run
  at least 1.20x faster than QE. Optimization rounds in order, each against
  its own baseline: CUDA 2.51x faster than baseline, CUDA 1.32x faster than
  baseline, CPU 1.24x faster than baseline, CUDA 1.59x faster than baseline,
  CPU 1.15x faster than baseline and CPU 1.18x faster than baseline.
  - Tack `pw-nc-f-projectors-cuda-verify` (simplify) — `c-20355211-619`,
    `JOB_STATE_SUCCEEDED`, run `4e11d1f6f3f24d7a860907f4cd08a5c8`.

- `pw-periodic-dispersion` (cpu, cuda) — 2026-12-14, wave 4, rank 1.
  Kept branch `autodev/pw-periodic-dispersion` at `12566a8eb`, not merged
  into `dev`. Accuracy: exact. CPU 2.61x faster than QE 7.6; CUDA 1.63x
  faster than CPU and 4.25x faster than QE 7.6. Both exceed the required
  1.20x faster than QE. CPU optimization rounds: 1.09x faster than the
  first baseline and 1.10x faster than the second.
  - Tack `pw-periodic-dispersion-both-verify` — `c-684952a1-3c8`, `JOB_STATE_SUCCEEDED`.

Wave 3 · 2026-12-14 · Workflow results on kept branches, not merged into
`dev`. CPU and CUDA must each be at least 1.20x faster than QE 7.6, and
CUDA must beat CPU. Tack directories are relative to
`/mdata/lijichen/molcrafts/.tack-autodev-runs/`.

- `pw-nc-upf-kb-force` (cpu, cuda) — `autodev/pw-nc-upf-kb-force` at
  `cca1b64db`. Accuracy: exact. CPU 1.38x faster than QE; CUDA 3.47x
  faster than CPU and 4.79x faster than QE. Optimization rounds: CPU
  2.12x and 1.87x faster than their respective baselines, then CUDA
  6.36x faster than its baseline.
  - `pw-nc-upf-kb-force-cpu-cuda-simplify` — `c-982e729e-baa`, `JOB_STATE_SUCCEEDED`.
  - `pw-nc-upf-kb-force-cpu-simplify-fft` — `c-025b05e6-ca3`, `JOB_STATE_SUCCEEDED`.
- `pw-nlcc` (cpu, cuda) — `autodev/pw-nlcc` at `9495ac014`. Accuracy:
  exact. CPU 1.26x faster than QE; CUDA 1.76x faster than CPU and 2.21x
  faster than QE. CPU optimization rounds: 1.33x, 1.08x and 1.14x faster
  than their respective baselines.
  - `pw-nlcc-cpu-cuda-simplify14` — `c-57d022f4-f8a`, `JOB_STATE_SUCCEEDED`.

### Wave 3 census scope (superseded starting commits and timings)

Select ranks 1 and 2 as capability continuations on their own kept tips.
Use separate worktrees and Tack directories. Their historical diffs overlap;
do not merge them during this wave. New edits are disjoint: freeze all files
changed by `dev...autodev/pw-mp-density-boundary` or
`dev...autodev/pw-device-synchronization`, including solver entry points,
Davidson, setup, XC, device density, shared tests and build registration.
Use case-local harnesses in the staged copies. Reconcile historical overlaps
and repeat all affected gates at integration.

1. `pw-nc-upf-kb-force` (cpu, cuda) — Continue `autodev/pw-nc-upf-kb-force`
   at `e6190e29c` (draft #32). Displaced Γ PBE Si₂: preserve the separate
   six-component nonlocal block, total forces and omission control. See
   `forces.f90:forces`, `force_us.f90:force_us`, `Modules/becmod.f90:calbec_gamma`.
   Own CPU `fft.cpp`, `pw_forces.cpp`, CUDA `fft.cu`, `pw_forces.cu`,
   the case directory and KB pin script. The archived RKS case cannot
   detect dropped KB (`regressions/pw/rks/REFERENCE.md:250`). The draft
   already shares one final sweep: profile FFT planning, transforms and projector
   contractions without changing the solver. Preserve the nonzero QE KB block on both atoms;
   omitting KB must fail all six total-force checks. Use `input.in`,
   `tools/qe_oracle/pin_nc_upf_kb_force.py`, `kb_cpu`, `kb_cuda` and `check.py`.
   Prior accuracy passed; CPU reported 8.03x slower than QE, CUDA 3.56x faster
   than CPU. Retime `/usr/local/bin/pw.x -in input.in` in the staged deck
   directory and `build/autodev/kb_cpu`, `build/autodev/kb_cuda` from the
   staged root with one rank, OMP_NUM_THREADS=4 and OPENBLAS_NUM_THREADS=1
   throughout. Prior Tack: `c-177bc721-ab6`,
   `c-58c51399-a3f`, `c-1ed5293f-503`, `c-16af13eb-6e5`.
2. `pw-nlcc` (cpu, cuda) — Continue `autodev/pw-nlcc` at `dd4e7b1c4`
   (draft #33). Displaced Si₂ RKS/UKS core-on/off: retain valence charge,
   augmented XC, core forces, virial and on-minus-off controls. See
   `upflib/rhoc_mod.f90:init_tab_rhc`, `set_rhoc.f90:set_rhoc`,
   `force_cc.f90:force_cc`, `stres_cc.f90:stres_cc`. Own CPU `pw_subspace.cpp`,
   `pw_final_state.cpp`, `frozen_functional_virial.cpp`, CUDA `grid_map.cu`,
   `veff.cu`, the NLCC case and capture script. Profile repeated state work
   and grid passes. Use one rank and one OpenMP and BLAS thread. Run `tools/qe_oracle/inputs/pw-nlcc/capture.py` then
   `compare.py` with `nlcc_compare` and `nlcc_compare_cuda` on all four decks.
   Prior accuracy passed; CPU 2.56x slower than QE, CUDA 3.28x faster than CPU.
   Prior Tack: `c-5a11b943-653`, `c-2c7873cc-a00`, `c-73b62851-93c`,
   `c-f7abcc31-89f`.

### Wave 2 results

Wave 2 · 2026-12-14 · Workflow results on kept branches, not merged into
`dev`. CPU and CUDA each target at least 1.20x faster than QE 7.6; CUDA
must also beat CPU. Workflow speeds are distinct from per-deck experiments.
Tack run directories are relative to `/mdata/lijichen/molcrafts/.tack-autodev-runs/`.

- `pw-mp-density-boundary` (cpu, cuda) — `autodev/pw-mp-density-boundary`
  at `40670ab32`. Accuracy: exact. CPU 9.84x faster than QE; CUDA 1.02x
  faster than CPU and 10.04x faster than QE. This qualifies the signed LSDA
  density boundary, not analytic MP stress. Deck order: skew MP1 H₃ at
  reference, +0.002 xx and −0.002 xx. Both discarded experiments left the
  kept branch clean; build and profiler outputs were removed.

  - `pw-mp-density-boundary-cuda-opt1-a2-bbce90d` — `c-fec930ef-c6d`
    succeeded. All 10 scoped tests and three live QE comparisons passed.
    The experimental solver improved the reference best of three, but CUDA
    medians regressed: 0.6551→0.6778, 0.6047→0.7298 and 0.5472→0.5969 s.
    CUDA was respectively 1.22x, 1.30x and 1.05x slower than CPU and
    7.95x, 7.45x and 9.29x faster than QE.
  - Round 2: CUDA was only 1.02x faster than CPU.
  - `pw-mp-density-boundary-cuda-opt3-a2-cc6dc3f` — `c-2603d276-0fa`
    succeeded. All 10 scoped tests and nine live QE comparisons passed.
    CUDA medians: 0.5509→0.5675, 0.6229→0.5801 and 0.6078→0.5875 s.
    CUDA was 1.02x faster than CPU at reference but 1.01x slower than CPU
    on each strained deck; it was 9.50x, 9.26x and 9.39x faster than QE.
    The reference regression and missed per-deck target ruled out this change.

- `pw-device-synchronization` (cpu, cuda) — `autodev/pw-device-synchronization`
  at `a18c0949e`. Accuracy: exact. CPU 1.57x faster than QE; CUDA 1.03x
  faster than CPU and 1.62x faster than QE. The two CUDA optimization
  rounds reported 1.92x and 1.12x faster than their respective baselines.
  Tack `pw-device-synchronization-both-opt1-a14` — `c-aaf86d41-a2c` and
  `pw-device-synchronization-both-opt2-a14b` — `c-67cf70bd-d24` both
  succeeded. Round 2 passed all 18 tests on both revisions. In that run
  CUDA was 1.08x faster than CPU on Si₂ but 2.07x slower than CPU on H₃.

### Wave 1 continuation history · 2026-12-13 (superseded)

- `pw-mp-density-boundary` (cpu, cuda) — attempt 1, speed gate.
  Continue `autodev/pw-mp-density-boundary` at `2436daf47`. CPU was 9.83x
  faster than QE 7.6, but CUDA was 1.14x slower than CPU. CUDA must beat
  CPU on every deck. Tack `pw-mp-density-boundary-cpu-cuda-verify-r13`:
  simplify job `c-883c4420-8bd` (`JOB_STATE_SUCCEEDED`), run
  `09554bf4396946458e50affd668f2159`.
- `pw-device-synchronization` (cpu, cuda) — attempt 1, verify.
  Continue `autodev/pw-device-synchronization` at `dbafc9073`, verified
  without edits. All 13 changed tests passed (9 CPU, 4 CUDA). Both decks
  passed energy, every force and all six stress tolerances against live
  QE 7.6 and CUDA versus CPU. **CUDA residency failed:** CUPTI recorded
  two device-to-host copies followed by `cudaStreamSynchronize` after
  every Davidson graph launch (24 Si₂, 70 H₃). Remove the readbacks at
  `src/cuda/planewave/internal/device_solver.cu:903` and host FD filling
  at `src/cuda/planewave/pw_solver.cu:530` and `:689`.
  Si₂: CPU 1.52x faster than QE; CUDA 1.34x slower than QE and 2.04x slower than CPU.
  H₃: CPU 11.96x faster than QE; CUDA 1.38x faster than QE and 8.68x slower than CPU.
  Tack `pw-device-synchronization-both-verify-a13`: `c-4a15c62b-6eb`
  (`JOB_STATE_SUCCEEDED`), run `51eb31729aa7409db710dd0727a53be4`.
  Build and profiler outputs removed; numerical evidence retained.

### Wave 1 census scope (superseded starting commits)

1. `pw-mp-density-boundary` (cpu, cuda) — Continue `autodev/pw-mp-density-boundary`
   at `3a50c16a6` (dev merge over verified `c6b41bb90`). Preserve the signed
   LSDA tangent and shared μ on skew H₃ MP1, 0.04 Ry, reference and ±0.002 xx.
   Require three electrons, joint residual ≤1e-9 within 250 steps, the failing
   clipped-density control and independent fixed-basis xx free-energy slope.
   This does not certify analytic MP stress. See `weights.f90:weights`,
   `sum_band.f90:sum_band_gamma`, `v_of_rho.f90:v_xc`.
   Own `gamma_mp.cu`, `device_density.cu`, matching CUDA units and
   `regressions/pw/mp-density-boundary/`. Review the paired orbital FFT and
   test in `autodev-wip/pw-mp-density-boundary-a12` (`23f2d5218`) before
   reuse; defer `autodev-wip/pw-mp-density-boundary-a11` (`5c361b925`),
   which changes CPU stress dispatch. Both are unverified.
   Run `python CASE_DIR/compare_cuda.py BUILD_DIR` in fresh scratch with
   one rank, one OpenMP and one BLAS thread. It times `mp_cpu` and `mp_cuda`
   with `h3.in all` against `/usr/local/bin/pw.x -in h3.in` three times per
   deck and parses live output via `pin.py`. Do not use the obsolete speed
   verdict in `measure.py:72` for accuracy. CUDA must beat CPU on all three.
2. `pw-device-synchronization` (cpu, cuda) — Continue
   `autodev/pw-device-synchronization` at `6f86f6f0a`. Reconfirm CPU first;
   both recorded Si₂ runs already cleared the CPU threshold. Own `device_solver.cu`,
   `pw_solver.cu`, CPU `davidson.cpp` and `pw_solver.cpp`, solver units,
   `benchmarks/perf/periodic/periodic_dft.cpp` and `regressions/pw/pbe-family/`.
   Defer unverified `autodev-wip/pw-device-synchronization-a11` (`ad094c649`):
   CPU spectral XC edits overlap shared code. Keep spectra, fillings, convergence
   and final derivatives on device. Trace the full loop with CUPTI for host
   waits, transfers and allocations, not just the tensor contraction. See
   `electrons.f90:electrons_scf`, `KS_Solvers/Davidson/cegterg.f90:cegterg`,
   `forces.f90:forces` and `stress.f90:stress`.
   Time Γ FD PBEsol (0.02 Ry) `qe-inputs/{si2-rks-pbesol,h3-uks-pbesol}/input.in`
   separately: `/usr/local/bin/pw.x -in input.in` versus `atv_periodic_dft`
   with matched `pw` and `pw.cuda` stdin, one rank, four OpenMP threads and
   one BLAS thread. Re-pin with `python -m tools.pw_oracle.pbesol CASE OUTPUT`.
   For both continuations report timings separately from build/test/accuracy;
   only the workflow judges speed. Each backend must be at least 1.20x faster
   than QE and CUDA must also beat CPU on every deck.

### Prior verification and simplification

- `pw-mp-density-boundary` (cpu, cuda) — attempt 1, simplify.
  `autodev/pw-mp-density-boundary` at `c6b41bb90`. Shared CPU/CUDA VWN5
  endpoint derivatives and benchmark execution; removed redundant mixer
  forwarding, unused kernel arguments and profiling hooks. All 7 tests and
  all three live QE 7.6 accuracy comparisons passed. On the reference deck
  CPU was 9.35x faster than QE, but CUDA was 1.37x slower than CPU.
  Optimize CUDA to beat CPU on every deck.
  `mp-boundary-cpu-cuda-verify-r12`: `c-1193187b-551` completed;
  post-edit `c-76a99fcb-26e` succeeded. Working tree clean.
- `pw-device-synchronization` (cpu, cuda) — attempt 1, verify.
  `autodev/pw-device-synchronization` at `6f86f6f0a`. All 11 scoped tests
  and both live QE 7.6 PBEsol decks passed all numerical tolerances.
  On Si₂ CPU was 1.57x faster than QE and CUDA was 3.86x slower than CPU.
  On H₃ CPU was 12.28x faster than QE and CUDA was 14.19x slower than CPU.
  CUDA must beat CPU and eliminate synchronization observed by CUPTI during
  band solves, density reductions and final derivative evaluation.
  `pw-device-synchronization-both-verify-6f86`: `c-057dd593-97f`
  (`JOB_STATE_SUCCEEDED`), `.molq/jobs/90e75fcf3fe545899d7f5f38bb7f81a5/results.json`.
  No verification edits; build directory and raw profiler artifacts removed.

### Original census scope (superseded starting commits and timings)

1. `pw-mp-density-boundary` (cpu, cuda) — Continue
   `autodev/pw-mp-density-boundary` at `0c164c499`. Preserve the signed
   LSDA tangent and majority derivative, shared μ and negative control.
   On skew H₃ MP1 (0.04 Ry), reference and ±0.002 xx passed accuracy;
   CPU was at least 4.47x faster than QE, CUDA up to 2.06x slower than CPU.
   Optimize device quadrature, transforms, reductions and frozen XC in
   `device_density.cu`, `xc_frozen_virial.cu` and `xc_lsda.cu`, with their
   unit tests and `regressions/pw/mp-density-boundary/` only. Leave solver
   dispatch, Davidson and CPU XC untouched. The cancelled `autodev-wip/pw-mp-density-boundary-a11`
   (`5c361b925`) changes CPU stress dispatch, not the CUDA bottleneck;
   defer it to the analytic MP review. Follow `weights.f90:weights`,
   `sum_band.f90:sum_band_gamma`, `v_of_rho.f90:v_xc`; the variational
   extension is Atomiverse's, not QE's. Re-pin via `pin.py`; time
   `/usr/local/bin/pw.x -in h3.in` and each native `BIN h3.in all` using
   `measure.py CASE_DIR BIN` and fresh scratch, one rank and one thread.
   Require joint residual ≤1e-9 in ≤250 steps, three electrons, all nine
   force entries, six stresses and independent fixed-basis free-energy
   derivative agreement for xx. Beat CPU on each deck, not only in XC.
2. `pw-device-synchronization` (cpu, cuda) — Continue
   `autodev/pw-device-synchronization` at `d815b7c3c`. Si₂ CPU was 1.21x
   faster than QE; H₃ CPU was 10.45x faster than QE. Both archived medians
   clear today's CPU gate. Reconfirm them before CUDA qualification; do not
   require another CPU optimization if they hold. The cancelled
   `autodev-wip/pw-device-synchronization-a11` (`ad094c649`) changes CPU
   spectral XC projection; defer the shared XC edits. Own `davidson.cpp`, `frozen_operator_virial.cpp`,
   `pw_solver.cpp`, `device_solver.cu`, `pw_solver.cu`, solver tests,
   `benchmarks/perf/periodic/periodic_dft.cpp` and `regressions/pw/pbe-family/`.
   Profile projected solves and orbital FFT reuse. Keep spectra, fillings,
   certification and final sweep on device; trace the full loop for host
   waits, transfers and allocations. See `electrons.f90:electrons_scf`,
   `KS_Solvers/Davidson/cegterg.f90:cegterg`, `forces.f90:forces` and
   `stress.f90:stress`. Time Γ FD Si₂ RKS and H₃ UKS PBEsol (0.02 Ry)
   from `qe-inputs/{si2-rks-pbesol,h3-uks-pbesol}/input.in` using
   `/usr/local/bin/pw.x -in input.in` and `atv_periodic_dft` with matching
   `pw` and `pw.cuda` adapter stdin, one rank, four OpenMP threads and one BLAS thread.
   Parse fresh output with `python -m tools.pw_oracle.pbesol CASE OUTPUT`.
   Require both decks to pass independently; grid controls are diagnostic.

### Earlier continuation evidence

- `pw-device-synchronization` (cpu, cuda) — 2026-12-13, wave 1, implement.
  **UNBLOCKED 2026-12-13: only speed is short; continued in progress.**
  Kept branch `autodev/pw-device-synchronization` at `d815b7c3c`.
  **Si₂ missed the CPU speed gate**: 1.21x faster than QE 7.6, below the
  required 1.50x faster than QE. Grid-controlled comparisons confirmed the
  shortfall. H₃ was 10.45x faster than QE. CUDA was not validated.
  Shared accepted-state forces and stress, threaded Davidson and XC, reused
  per-spin orbitals and cached radial shells. All 28 scoped tests passed;
  both live decks passed energy, every force component and all six stresses.
  Inherited edits were preserved and excluded from validation and commit.
  Roadmap open; no push.

  - `pw-device-synchronization-cpu-xc76` — `c-4b28e387-808` succeeded;
    evidence in `.molq/jobs/b55fe98e923149a3816f90c8afecc33f/`.
  - Earlier jobs: `c-0977bc4f-426` failed, `c-fb020b99-322` cancelled,
    `c-07ad1e33-0f9` failed during comparison, `c-c71b5b8a-0d7` succeeded.

- `pw-mp-density-boundary` (cpu, cuda) — 2026-12-13, wave 1, port CUDA.
  **UNBLOCKED 2026-12-13: only speed is short; continued in progress.**
  Kept branch `autodev/pw-mp-density-boundary` at `0c164c499`.
  **CUDA missed the speed gate**: 2.02x–2.06x slower than CPU. CPU was
  4.47x–4.52x faster than QE 7.6. Ported the analytic signed-density LSDA
  tangent, batched cuFFT quadrature and CUB reductions. All nine scoped
  tests passed, including CPU parity and a negative control. All three H₃
  decks passed live energy, every force component and all six stresses.
  Evidence: `regressions/pw/mp-density-boundary/REFERENCE.md` on the kept
  branch. Worktree clean; no push.

  - `mp-boundary-cuda-gate` — `c-81e95b79-dce` failed the speed gate.
  - `mp-boundary-cuda-batch` — `c-3210dd2d-a38` failed the speed gate.

- `pw-device-synchronization` (cuda) — 2026-12-13, wave 3, rank 1, port.
  Kept branch `autodev/pw-device-synchronization` at `63aa0509b`.
  Device-side Jacobi diagonalization, ordered residual acceptance, Ritz
  freezing and failure tracking replaced per-round and per-band host
  readbacks. Fixed the skipped final Fourier direction. All eight A100
  `DeviceBandSolver` tests passed, including CPU eigenvalue, residual and
  degenerate-projector comparisons. **Full device residency remains blocked**
  by block-level spectrum retrieval, host occupation filling, final
  certification and strain-path transfers. Live QE and performance gates
  were not run. Worktree clean; no push.

  - `pw-device-synchronization-cuda-gate2` — `c-0dcce1cc-369` succeeded.
  - `pw-device-synchronization-cuda-gate` — `c-cba83104-862` cancelled to correct the test target.

- `pw-mp-density-boundary` (cpu, cuda) — 2026-12-13, wave 2, rank 2,
  research. No kept branch or compute job reported. **Algorithm provenance
  resolved 2026-12-13 (own algorithm authorized; see original census scope):** authorize an Atomiverse-specific variational extension based
  on the CUDA tangent prescription or identify a primary source implementing
  a consistent extension. The tangent continuation is not QE's algorithm.

  Recover the historical compressed −xx amplitude from the original evidence,
  not the analytic-MP branch's 1e-7 shell-control step. Preserve the integer
  reciprocal basis, FFT shape, fractional coordinates, spin seed and solver
  settings. Archive reference and ±xx QE decks, potential, raw evidence and
  `REFERENCE.md` in `regressions/pw/mp-density-boundary/`. Use skew Γ H₃,
  GTH-PBE-q1, explicit `SLA+VWN+NOGX+NOGC`, 6/24 Ry, five bands per spin,
  free magnetization seeded at one electron and MP1 0.04 Ry.

  Once authorized, replace only the positive-part LSDA boundary and zeroed
  nonpositive-channel potentials at `src/cpu/planewave/internal/xc_builder.cpp:95`.
  Use one energy-and-two-partials result for XC energy, potential, contraction
  and `add_point_virial`. The CUDA candidate extends energy linearly using the
  endpoint minority potential and corrects the majority derivative with the
  cross derivative. Verify it analytically or independently justify a stable
  evaluation rather than copying the fixed 1e-8 forward difference. Preserve
  the physical interior, spin symmetry, vacuum, GGA, signed weights, shared μ
  and adjoint projection. Keep solver dispatch and band assembly separate.

  Mirror single-method derivative tests across backends: both sides of zero,
  both spin orders, majority derivative with negative minority, exact endpoint,
  vacuum and positive controls. Use multiple scales and absolute errors near
  zero. Qualify CPU first, then reconcile `src/cuda/xc/xc_lsda.cu:217` and
  normalization/reduction at `:298`. Check `src/cuda/planewave/internal/device_density.cu:1110`
  and `src/cuda/planewave/internal/xc_frozen_virial.cu:242`.

  Run scoped builds and changed tests via disconnected Tack/Lavas jobs in
  `/src-copy` (sm_80). Outside CTest, independently converge all three states
  on each backend to joint residual ≤1e-9 within 250 iterations. Record steps,
  residual, signed-density extrema and crossings, electron count, μ,
  magnetization and smearing correction. Apply the live QE and CUDA/CPU gates
  above to free energy, all nine force entries and six stresses. Compare
  −[F(+δ)−F(−δ)]/(2δΩ₀) with xx stress at fixed reference integer basis.
  This full-SCF check is distinct from frozen-density numerical stress and
  does not certify closed-form MP stress.

## blocked

Wave 5 · 2026-12-15 · No new blocks or build-only backends.

Wave 4 · 2026-12-15 · No new blocks or build-only backends.

Wave 3 · 2026-12-15 · No new blocks or build-only backends.

Wave 1 · 2026-12-15 · No new blocks or build-only backends.

Wave 1 · 2026-12-14 · No new blocks or build-only backends.

Wave 4 · 2026-12-14 · No new blocks or build-only backends.

Wave 3 · 2026-12-14 · No new blocks or build-only backends.

Tack run directories below are relative to `/mdata/lijichen/molcrafts/.tack-autodev-runs/`.

- `pw-analytic-stress-cuda-gamma-uks-fd` (cuda) — 2026-12-13, wave 2,
  rank 1, verify. Kept branch `autodev/pw-analytic-stress-cuda-gamma-uks-fd`
  at `e110193ad`; verification made no branch changes. **Device residency
  failed** on NVIDIA A100 80GB PCIe: the final sweep recorded 1,826 D2H
  transfers and 1,570 stream synchronizations. The contraction alone recorded
  only 135 D2D copies. Blocking sites include
  `src/cuda/planewave/internal/device_solver.cu:776`, `:1216` and
  `src/cuda/planewave/pw_solver.cu:719`.

  All 31 scoped unit tests, six live QE 7.6 cases on both backends,
  CUDA-versus-CPU comparisons and native memchecks passed. Build cleanup
  completed. Tack `pw-uksfd-cuda-verify21` — `c-d688d2c1-6f5`,
  `JOB_STATE_SUCCEEDED`, run `b9547075b5c14ab5bfce78c41ab360a2`.

- `pw-analytic-stress-cpu-mp` — 2026-12-13, wave 1, implement. Kept branch
  `autodev/pw-analytic-stress-cpu-mp`, commit `eac0d18ba`. CUDA remains
  unimplemented and unqualified: host-dependent Davidson synchronization at
  `src/cuda/planewave/internal/device_solver.cu:776` and `:896` violates
  the device-resident execution contract.

  CPU qualification passed: all 20 live QE 7.6 comparisons, eight controls,
  37 CTests and 11 Python tests. Maximum absolute errors: 1.540e-6 Ha,
  1.902e-5 Ha/Bohr and 3.633e-5 eV/Å³. Dispatch instrumentation confirmed
  one final sweep, one assembly and zero numerical stress calls. Added
  independent CPU/CUDA comparison support and stricter record validation.
  Worktree clean; nothing pushed.

  - `mp1-requal-cpu-final` — `c-b54a43f8-221` succeeded.
  - `mp1-requal-cpu-live` — `c-46800910-6e0` captured all 20 QE pins before the build failed.
  - `mp1-requal-cpu-trace` — `c-2554a136-a4f` failed.
  - `mp1-requal-cpu-dispatch` — `c-82ec4622-08c` cancelled.
  - `mp1-requal-cpu-gate` — `c-e369c0e9-dd7` cancelled.

### Historical blocks lifted on 2026-12-13

1. `pw-analytic-stress-cuda-gamma-uks-fd` — Wave 1, implement. Kept branch
   `autodev/pw-analytic-stress-cuda-gamma-uks-fd`. CUDA implementation and
   qualification are blocked: the repository requires GH200, but the supplied
   environment provides A100. No CUDA capability claim changed.

   CPU changes committed: corrected the QE Fermi–Dirac occupation tail,
   extended frozen-functional tests to all nine ordered strains, and added a
   magnetic SiH projector fixture with live QE 7.6 pins and raw output. All 21
   scoped CPU tests and six live comparisons passed. Maximum absolute errors:
   1.77e-7 Ha, 4.29e-6 Ha/Bohr, 3.23e-5 eV/Å³. The tail test failed before
   the fix and passed afterward. Build trees cleaned; worktree clean, no push
   or merge.

   Tack directories use prefix `pw-analytic-stress-cuda-gamma-uks-fd-cpu-`:

   - `oracle` — `c-3521b67e-f9f` succeeded.
   - `pin` — `c-48da3750-60a` succeeded.
   - `check` — `c-0d905ff2-e1c` failed on the offline cxxbridge dependency lock.
   - `retry` — `c-99240014-3d1` succeeded with the compatible vendored dependency.
   - `proof` — `c-58e1f43c-b10` succeeded.

2. `pw-analytic-stress-cpu-mp` — Wave 1, simplify. Kept branch
   `autodev/pw-analytic-stress-cpu-mp`, commit `08353c5f5`. CUDA verification
   is blocked: neither prescribed script enables or measures CUDA, and
   additional commands were prohibited.

   Consolidated complex BLAS declarations, reused projector storage, and
   removed redundant harness code and debug output. CPU passed both CTests,
   pytest, dispatch checks, and all 28 comparisons against live QE 7.6 and
   archived pins. Maximum absolute errors: 1.540e-6 Ha, 1.902e-5 Ha/Bohr,
   3.633e-5 eV/Å³. Best warm totals over 20 decks: CPU 168.576 s, QE 173.923 s.
   Generated coverage reports removed; worktree clean, not pushed.

   - `pw-analytic-stress-cpu-mp-simplify-19e879` — `c-7dbdec40-c94` succeeded.
   - `pw-analytic-stress-cpu-mp-verify-c61276-dispatch` — `c-bf304566-43b` succeeded.
   - `pw-analytic-stress-cpu-mp-verify-c61276` — `c-23afa34e-48b` cancelled
     after a gcov filename error, corrected in the successful rerun.
