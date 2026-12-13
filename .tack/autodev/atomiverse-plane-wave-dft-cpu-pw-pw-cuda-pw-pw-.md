# Plane-wave DFT: CPU and CUDA PW

Gate each case against live Quantum ESPRESSO 7.6 `pw.x`: energy including
−TS when smeared within 1e-5 Ha, every force component within 1e-4 Ha/Bohr,
and all six stress components within 2e-3 eV/Å³. Keep decks and reference
records together under `regressions/pw/` and record the oracle pin script.

## pending

Wave 2 census on `dev` (`a024efac0`), 2026-12-13: 25 open gaps, 24
pending and one blocked. Ranks 1 and 2 are the independent picks. The
completed KB pin stays in done, not counted or reassigned. Neither that
pin nor the kept CPU qualifications are evidence of a merge into `dev`.
Run only via Tack on Lavas A100 (sm_80), including CPU and live QE.

Apply the live gate above to each backend and compare CUDA with same-settings
CPU. Require converged solutions, compression-positive xx, yy, zz, xy, xz, yz
and, for closed-form stress items, proof the analytic path ran: a numerical
strain fallback is not a pass. Keep the full-SCF deformation and rotation
checks separate from the live tensor comparison.
Record inputs, pin command and raw QE evidence alongside each REFERENCE.md.
These are scope findings, not measurements. Fortran paths default to QEF/q-e
`qe-7.6/PW/src/`.

1. `pw-analytic-stress-cuda-gamma-uks-fd` (cuda) — Resume
   `autodev/pw-analytic-stress-cuda-gamma-uks-fd` at `689873073`.
   Cache both spin eigensystems, fill once at shared μ and form both
   densities from matching coefficients. Check H₃ and magnetic SiH with
   projectors, tiny tails, all nine frozen strains, publication/reuse and
   device memcheck (`weights.f90:weights`, `stress.f90:stress`).
   Own CUDA `pw_solver.cu:74`, `internal/device_solver.cu`, the frozen
   functional assembly and the SiH/FD fixtures. Reuse the density and XC
   interfaces unchanged. Resolve the Davidson host waits at device_solver.cu
   lines 776 and 896 on the exercised path before claiming device residency;
   A100 availability does not resolve them. Do not port MP in this item.
2. `pw-mp-density-boundary` (cpu, cuda) — Restore variational LSDA × MP1
   on skew Γ H₃, 0.04 Ry. Retain the failed simple −xx strain and run the
   reference and both strains to joint residual ≤1e-9. Check the independent
   full-SCF free-energy slope against xx stress. Follow `v_of_rho.f90:v_xc`
   and `mix_rho.f90:mix_rho` in the XC/density paths; do not change signed
   occupations, unclip just the potential or increase the iteration budget.
   Own CPU `internal/xc_builder.cpp`, CUDA `src/cuda/xc/xc_lsda.cu`,
   their pointwise derivative tests and `regressions/pw/mp-density-boundary/`.
   Keep solver dispatch and band assembly out of this change. This gate
   tests density convergence and energy derivatives, not analytic MP dispatch.
3. `pw-analytic-stress-cpu-mp` (cpu, cuda; blocked, not selected) — Keep
   `autodev/pw-analytic-stress-cpu-mp` at `eac0d18ba`. CPU MP1 passed on
   that branch; `dev` still restricts MP1 to PBE Γ at `pw_solver.cpp:1114`.
   Reconcile the device solver after rank 1, then qualify the CUDA MP1
   counterpart against CPU and live QE. See blocked for the full record.
4. `pw-nlcc` (cpu, cuda) — Read UPF core charge and include it in XC,
   ionic forces and cell derivatives (`v_xc`, `force_cc`, `stres_cc`).
   Use a displaced cell with a measurable core contribution; parsing or
   adding core charge to the valence electron count is not a solution.
5. `pw-analytic-stress-cuda-multik` (cuda) — Replace Γ-only assembly with
   weighted Bloch RKS/UKS tensors for fixed and FD fillings; include shifted
   and full meshes, one global μ when smeared, and nonlocal projectors.
6. `pw-analytic-stress-cpu-empty-spin` (cpu) — Complete empty/nominally
   empty channel derivatives beyond fixed Γ LSDA, including GGA, general k
   and Gaussian/MP endpoints. FD already bypasses the nominal spin-count
   restriction. Distinguish actual empty channels from small tails.
7. `pw-analytic-stress-cuda-mp` (cpu, cuda) — Beyond rank 3, qualify
   higher-order signed MP tensors on CPU first, then CUDA, including shifted
   general k and both spin modes. Require identical QE order, not MP1 pins.
8. `pw-analytic-stress-cuda-gaussian` (cuda) — Gaussian RKS/UKS free-energy
   tensor at Γ and general k, not just smeared energies and numerical stress.
9. `pw-analytic-stress-cuda-empty-spin` (cuda) — Match CPU endpoint and
   finite spin-XC boundary derivatives without host numerical epilogues.
10. `pw-uspp` (cpu, cuda) — Generalized overlap, augmentation charge and
    potential, projector and augmentation derivatives; not UPF parsing alone.
11. `pw-paw` (cpu, cuda) — PAW reconstruction, one-centre terms and their
    derivatives in addition to the ultrasoft machinery.
12. `pw-periodic-hybrids` (cpu, cuda) — Periodic exact exchange including
    k coupling, singularity treatment and derivatives for global and screened hybrids.
13. `pw-noncollinear` (cpu, cuda) — Two-component spinors, vector
    magnetization and XC with a genuinely canted magnetic reference.
14. `pw-soc` (cpu, cuda) — Fully relativistic spin-orbit projectors and
    derivatives on spinors; require an SOC-sensitive reference.
15. `pw-periodic-meta-gga` (cpu, cuda) — Periodic kinetic-density dependent
    XC operator and tensor, not just molecular functional support.
16. `pw-hubbard` (cpu, cuda) — PW DFT+U with matched QE projectors and
    occupation derivatives; GPW Mulliken results are not a PW pin.
17. `pw-external-nc-cuda` (cuda) — Accept CPU's external scalar NC provider
    contract beyond builtins and qualify its off-diagonal KB tensor and forces.
18. `pw-dfpt-mp` (cpu, cuda) — Replace probability-based response projectors
    for signed MP occupations. The ground-state gate is necessary but cannot
    qualify response: require an independent QE phonon reference as well.
19. `pw-cold-smearing` (cpu, cuda) — Add Marzari–Vanderbilt cold occupations
    and entropy (`Modules/wgauss.f90`, `Modules/w1gauss.f90`, index −1).
    Check a metal where Gaussian and cold fillings differ at equal width.
20. `pw-constrained-spin-smearing` (cpu, cuda) — Support the two-Fermi-energy
    branch of `weights.f90:weights` at fixed total magnetization. Verify both
    electron counts and distinct chemical potentials; multiplicity currently
    only seeds a shared-μ smeared calculation.
21. `pw-tetrahedron-occupations` (cpu, cuda) — Implement `weights.f90:weights`
    tetrahedron integration on regular meshes. Qualify Blöchl, linear and
    optimized weights separately on a partially filled band, not by taking
    a small Gaussian width.
22. `pw-periodic-xc-provider` (cpu, cuda) — Admit batched external XC in
    PW with spin/sigma derivatives and matching energy-density units. Pin a
    provider-driven spin GGA against QE, proving the builtin was not used.
23. `pw-periodic-dispersion` (cpu, cuda) — Qualify periodic D3 through PW
    with matched damping and three-body settings, including image forces
    and cell derivatives. Require a nonzero correction versus dispersion off.
24. `pw-nonlocal-correlation` (cpu, cuda) — Bring self-consistent vdW-DF
    and rVV10 to PW. Check each on a skew layered cell with nonzero
    interlayer force and shear; neither GPW nor pairwise D3 qualifies.
25. `pw-explicit-band-occupations` (cpu, cuda) — Match QE `occupations='from_input'`
    at one k point with prescribed fractional spin-band weights. Preserve
    them through SCF and derivatives without a thermal entropy term; integer
    band counts and a fitted smearing width do not reproduce this contract.

## in_progress

## done

- `pw-nc-upf-kb-force` (cpu, cuda) — 2026-12-13, wave 1. Accuracy: exact.
  Speed: cpu 8.03x oracle, cuda 3.56x cpu (limit 10x). Optimizations:
  1.35x on cpu, 1.45x on cpu. Displaced Γ Si₂ total and separate KB
  forces passed against live QE 7.6; omitting KB failed all six components.
  Tack `c-177bc721-ab6` (CPU), `c-58c51399-a3f` (CPU/A100),
  `c-1ed5293f-503` and `c-16af13eb-6e5` (optimization checks) succeeded.
  Evidence: `regressions/pw/nc-upf-kb-force/REFERENCE.md` on
  `autodev/pw-nc-upf-kb-force` at `e6190e29c`, not merged into `dev`.

## blocked

Tack run directories below are relative to `/mdata/lijichen/molcrafts/.tack-autodev-runs/`.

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
