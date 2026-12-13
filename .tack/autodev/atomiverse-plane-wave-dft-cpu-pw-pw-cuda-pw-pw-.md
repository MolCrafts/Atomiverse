# Plane-wave DFT: CPU and CUDA PW

Gate each case against live Quantum ESPRESSO 7.6 `pw.x`: energy including
−TS when smeared within 1e-5 Ha, every force component within 1e-4 Ha/Bohr,
and all six stress components within 2e-3 eV/Å³. Keep decks and reference
records together under `regressions/pw/` and record the oracle pin script.

## pending

Wave 1 census · 2026-12-13 · `dev` at `591dd0d3c` · **33 open gaps**.
Select 1–2 in parallel: CUDA solver control and signed-density XC have
disjoint sources, tests and cases. Count each blocked entry once. Ranks 3–4
remain capability continuations: both drafts change the PW entry points and
force assembly, so integrate them serially. No new measurements.

Compared with QEF/q-e `qe-7.6` (`9f93ddec427d2b9a45bb72d828c6d324f62fcabd`).
`set_occupations.f90:52` selects `ngauss=1` for MP. Higher orders are not
a stock pw.x deck gap; retire `pw-analytic-stress-cuda-mp` as previously
defined, not as delivered. Rank 8 owns matched MP1; rank 9 adds f projectors.

For every item use Tack/Lavas only (A100 sm_80), matched live QE 7.6 and
same-settings CPU as the CUDA reference. Apply the gate above to converged
states, compression-positive xx, yy, zz, xy, xz, yz. Require CPU at least
1.50x faster than QE and CUDA faster than CPU. Record MPI ranks, OpenMP and
BLAS threads, identical inputs, cold and warm whole-observable wall times,
raw output and offline pin commands. Do not compare unequal thread counts,
individual kernels or cached outputs against a fresh solve. Analytic stress
requires proof of no strain fallback, plus independent full-SCF deformation
and rotation checks. Fortran paths refer to QEF/q-e `qe-7.6/PW/src/` unless
qualified. Check those sources before transplanting algorithms.

1. `pw-device-synchronization` (cuda, backend) — Resume the partial port on
   `autodev/pw-device-synchronization` at `63aa0509b`. This unblocks 5, 6
   and 8. Follow `electrons.f90:electrons_scf` → `c_bands.f90:c_bands` →
   `sum_band.f90:sum_band` → `weights.f90:weights`, then density mixing.
   Keep spectra, occupations, convergence, certification and strain work on
   device in `internal/device_solver.cu` and `pw_solver.cu` under CUDA PW.
   Preallocate band scratch and batch reductions. Trace whole SCF, force
   and stress loops: zero host waits, D2H reads, host decisions from device
   values or allocations. Eight solver units alone do not qualify this.
   Use `regressions/pw/pbe-family/qe-inputs/{si2-rks,h3-uks}-pbesol/input.in`
   (Γ FD), `pw.x -in input.in` in each deck directory and the branch's
   `python -m tools.pw_oracle.pbesol CASE qe.out`. Compare both complete
   native runs. Leave density/XC kernels and MP fixtures to rank 2.
2. `pw-mp-density-boundary` (cpu, cuda, capability) — Algorithm authorized
   2026-12-13. Recover the original failing −xx amplitude, not the MP1
   shell-control step. Start from `tools/qe_oracle/inputs/pw-spin-smear-stress/captures/lsda-mp1-0.04/h3.in`;
   own `regressions/pw/mp-density-boundary/` with reference and ±xx decks,
   potential, offline parser, raw pins and derivation (equations and cost).
   Compare `v_of_rho.f90:v_xc`, `weights.f90:weights` and `stress.f90:stress`.
   Use one variational LSDA energy and both partials in CPU `xc_builder.cpp`,
   CUDA `xc_lsda.cu`, `device_density.cu` and `xc_frozen_virial.cu`; keep
   the solver unchanged. Test both spin orders, signed crossings, vacuum
   and interior. Preserve signed weights and shared μ. Require joint residual
   ≤1e-9 within 250 iterations for all three states on both backends and
   independent full-SCF −ΔF/(2δΩ₀) agreement with σxx within 2e-3 eV/Å³
   at fixed integer basis. See blocked history for controls. Convergence
   does not by itself qualify analytic MP stress.
3. `pw-nc-upf-kb-force` (cpu, cuda) — Continue `autodev/pw-nc-upf-kb-force`
   at `e6190e29c` (draft #32). Displaced Γ PBE Si₂: preserve the separate
   six-component nonlocal block, total forces and omission control. See
   `forces.f90:forces`, `force_us.f90:force_us`, `Modules/becmod.f90:calbec_gamma`.
   Own the PW solver entry points, `pw_forces.cpp`, `frozen_operator_virial.cpp`
   and `regressions/pw/nc-upf-kb-force/`; profile repeated solves and reuse
   accepted band/projector work. Use `input.in`,
   `tools/qe_oracle/pin_nc_upf_kb_force.py`, `kb_cpu`, `kb_cuda` and `check.py`.
   Prior accuracy passed; CPU reported 8.03x slower than QE, CUDA 3.56x faster
   than CPU. Retime with equal threads. Prior Tack: `c-177bc721-ab6`,
   `c-58c51399-a3f`, `c-1ed5293f-503`, `c-16af13eb-6e5`.
4. `pw-nlcc` (cpu, cuda) — Continue `autodev/pw-nlcc` at `dd4e7b1c4`
   (draft #33). Displaced Si₂ RKS/UKS core-on/off: retain valence charge,
   augmented XC, core forces, virial and on-minus-off controls. See
   `upflib/rhoc_mod.f90:init_tab_rhc`, `set_rhoc.f90:set_rhoc`,
   `force_cc.f90:force_cc`, `stres_cc.f90:stres_cc`. Own `davidson.cpp`,
   `xc_builder.cpp`, `frozen_functional_virial.cpp`, `device_density.cu`
   and `regressions/pw/nlcc/`; profile subspace and grid work. Reconcile
   ranks 1–3 first. Run `tools/qe_oracle/inputs/pw-nlcc/capture.py` then
   `compare.py` with `nlcc_compare` and `nlcc_compare_cuda` on all four decks.
   Prior accuracy passed; CPU 2.56x slower than QE, CUDA 3.28x faster than CPU.
   Prior Tack: `c-5a11b943-653`, `c-2c7873cc-a00`, `c-73b62851-93c`,
   `c-f7abcc31-89f`.
5. `pw-analytic-stress-cuda-gamma-uks-fd` (cuda, blocked) — Requalify
   `autodev/pw-analytic-stress-cuda-gamma-uks-fd` at `e110193ad` after rank 1.
   Repeat the six live cases and trace the entire final sweep. Tensor-only
   residency and numerical agreement did not clear the previous trace.
6. `pw-analytic-stress-cuda-multik` (cuda) — Replace Γ-only assembly with
   weighted Bloch RKS/UKS tensors for fixed and FD fillings; include shifted
   and full meshes, one global μ when smeared, and nonlocal projectors.
7. `pw-analytic-stress-cpu-empty-spin` (cpu) — Extend the fixed Γ LSDA
   exception in `src/cpu/planewave/pw_solver.cpp:1118` to general k and
   PBE-family fixed spins and nominally empty Gaussian channels. Distinguish
   exact zeros from finite tails in the functional virial. Include MP
   endpoints once the signed-density boundary is resolved; do not count a
   fixed-only pass as closure. FD already bypasses the nominal count guard.
   Own separate `regressions/pw/empty-spin/` decks and pin script; no CUDA
   solver or PBE-family fixture edits. Compare `stress.f90:stress` and
   `stres_knl.f90:stres_knl` with spin-resolved `sum_band.f90:sum_band`.
8. `pw-analytic-stress-cpu-mp` (cpu, cuda, blocked) — Continue
   `autodev/pw-analytic-stress-cpu-mp` at `eac0d18ba` after ranks 1–2. Preserve
   the qualified CPU MP1 matrix and reproduce it on device, including signed
   occupations, shared μ and entropy. Recheck all 20 live cases and controls; CPU accuracy alone did not clear speed.
9. `pw-nc-f-projectors` (cpu, cuda) — Lift the scalar l≤2 ceiling in
   `nc_potential.cpp:121`, PW setup, Davidson and radial derivatives.
   Match `upflib/init_us_2_acc.f90:init_us_2_acc` and `ylmr2` for a displaced
   scalar NC-UPF with l=3. Require a nonzero f-channel omission control,
   general-k forces and shear, not just successful UPF ingestion.
10. `pw-analytic-stress-cuda-gaussian` (cuda) — Gaussian RKS/UKS free-energy
   tensor at Γ and general k, not just smeared energies and numerical stress.
11. `pw-analytic-stress-cuda-empty-spin` (cuda) — Match CPU endpoint and
   finite spin-XC boundary derivatives without host numerical epilogues.
12. `pw-uspp` (cpu, cuda) — Generalized overlap, augmentation charge and
    potential, projector and augmentation derivatives; not UPF parsing alone.
13. `pw-paw` (cpu, cuda) — PAW reconstruction, one-centre terms and their
    derivatives in addition to the ultrasoft machinery.
14. `pw-periodic-hybrids` (cpu, cuda) — Periodic exact exchange including
    k coupling, singularity treatment and derivatives for global and screened hybrids.
15. `pw-noncollinear` (cpu, cuda) — Two-component spinors, vector
    magnetization and XC with a genuinely canted magnetic reference.
16. `pw-soc` (cpu, cuda) — Fully relativistic spin-orbit projectors and
    derivatives on spinors; require an SOC-sensitive reference.
17. `pw-periodic-meta-gga` (cpu, cuda) — Periodic kinetic-density dependent
    XC operator and tensor, not just molecular functional support.
18. `pw-hubbard` (cpu, cuda) — PW DFT+U with matched QE projectors and
    occupation derivatives; GPW Mulliken results are not a PW pin.
19. `pw-external-nc-cuda` (cuda) — Accept CPU's external scalar NC provider
    contract beyond builtins and qualify its off-diagonal KB tensor and forces.
20. `pw-dfpt-mp` (cpu, cuda) — Replace probability-based response projectors
    for signed MP occupations. The ground-state gate is necessary but cannot
    qualify response: require an independent QE phonon reference as well.
21. `pw-cold-smearing` (cpu, cuda) — Add Marzari–Vanderbilt cold occupations
    and entropy (`Modules/wgauss.f90`, `Modules/w1gauss.f90`, index −1).
    Check a metal where Gaussian and cold fillings differ at equal width.
22. `pw-constrained-spin-smearing` (cpu, cuda) — Support the two-Fermi-energy
    branch of `weights.f90:weights` at fixed total magnetization. Verify both
    electron counts and distinct chemical potentials; multiplicity currently
    only seeds a shared-μ smeared calculation.
23. `pw-tetrahedron-occupations` (cpu, cuda) — Implement `weights.f90:weights`
    tetrahedron integration on regular meshes. Qualify Blöchl, linear and
    optimized weights separately on a partially filled band, not by taking
    a small Gaussian width.
24. `pw-periodic-xc-provider` (cpu, cuda) — Admit batched external XC in
    PW with spin/sigma derivatives and matching energy-density units. Pin a
    provider-driven spin GGA against QE, proving the builtin was not used.
25. `pw-periodic-dispersion` (cpu, cuda) — Qualify periodic D3 through PW
    with matched damping and three-body settings, including image forces
    and cell derivatives. Require a nonzero correction versus dispersion off.
26. `pw-nonlocal-correlation` (cpu, cuda) — Bring self-consistent vdW-DF
    and rVV10 to PW. Check each on a skew layered cell with nonzero
    interlayer force and shear; neither GPW nor pairwise D3 qualifies.
27. `pw-explicit-band-occupations` (cpu, cuda) — Match QE `occupations='from_input'`
    at one k point with prescribed fractional spin-band weights. Preserve
    them through SCF and derivatives without a thermal entropy term; integer
    band counts and a fitted smearing width do not reproduce this contract.
28. `pw-dfpt-cuda` (cuda) — Match CPU fixed/FD/Gaussian Γ and finite-q
    response separately from signed MP. Require independent dynamical
    matrices from QE phonons in addition to the ground-state gate.
29. `pw-bands-dos-cuda` (cuda) — Reuse accepted PW state for device NSCF
    bands and DOS; compare spin-resolved eigenvalues and integrated counts
    on matched meshes, not only gap character.
30. `pw-berry-cuda` (cuda) — Reuse converged orbitals for string overlaps;
    match QE polarization changes modulo the polarization quantum.
31. `pw-mlwf-cuda` (cuda) — Match CPU localized-orbital centers modulo
    lattice translations and spreads with independent QE-linked Wannier
    evidence. No implicit second SCF for ranks 29–31.
32. `pw-aimd-reuse` (cpu, cuda) — Predict density and orbitals across geometry
    and cell changes, preserving accepted history across rejected trials.
    Compare snapshots to fresh QE, then check drift and repeatability over
    a trajectory. A single BOMD example does not qualify state reuse.
33. `pw-multi-gpu` (cuda) — Distribute PW work across devices without
    duplicating the full solve. Check single-device and CPU parity against
    live QE. Requires a multi-device allocation beyond the one-A100 recipe.

## in_progress

## done

## blocked

Tack run directories below are relative to `/mdata/lijichen/molcrafts/.tack-autodev-runs/`.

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

- `pw-mp-density-boundary` (cpu, cuda) — 2026-12-13, wave 2, rank 2,
  research. No kept branch or compute job reported. **Algorithm provenance
  resolved 2026-12-13 (own algorithm authorized; see ## pending):** authorize an Atomiverse-specific variational extension based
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
