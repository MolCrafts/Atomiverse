# Plane-wave DFT: CPU and CUDA PW

Gate each case against live Quantum ESPRESSO 7.6 `pw.x`: energy including
−TS when smeared within 1e-5 Ha, every force component within 1e-4 Ha/Bohr,
and all six stress components within 2e-3 eV/Å³. Keep decks and reference
records together under `regressions/pw/` and record the oracle pin script.

## pending

Wave 1: 20 pending gaps from the original 22, retaining census ranks.

Apply the live gate above to each backend and compare CUDA with same-settings
CPU. Require converged solutions, compression-positive xx, yy, zz, xy, xz, yz
and proof the analytic path ran: a numerical strain fallback is not a pass.
Record inputs, pin command and raw QE evidence alongside each REFERENCE.md.
These are scope findings, not measurements. Fortran paths default to QEF/q-e
`qe-7.6/PW/src/`.

3. `pw-mp-density-boundary` (cpu, cuda) — Restore variational LSDA × MP1
   on skew H₃, 0.04 Ry, simple −xx compression. Require joint residual ≤1e-9
   and independent full-SCF energy derivatives through the spin-density zero.
4. `pw-nc-upf-kb-force` (cpu, cuda) — Pin a displaced built-in scalar NC-UPF
   case with demonstrably nonzero nonlocal force (`force_us.f90:force_us`).
   A nonzero total, GTH provider pin or symmetry-zero H test is insufficient.
5. `pw-analytic-stress-cpu-empty-spin` (cpu) — Complete empty/nominally
   empty channel derivatives beyond fixed Γ LSDA, including GGA, general k
   and Gaussian/MP endpoints. FD already bypasses the nominal spin-count
   restriction. Distinguish actual empty channels from small tails.
6. `pw-analytic-stress-cuda-multik` (cuda) — Replace Γ-only assembly with
   weighted Bloch RKS/UKS tensors for fixed and FD fillings; include shifted
   and full meshes, one global μ when smeared, and nonlocal projectors.
7. `pw-analytic-stress-cuda-gaussian` (cuda) — Gaussian RKS/UKS free-energy
   tensor at Γ and general k, not just smeared energies and numerical stress.
8. `pw-analytic-stress-cuda-mp` (cuda) — Signed MP RKS/UKS Γ and general-k
   tensors across CPU-qualified orders and functionals; retain negative tails.
9. `pw-analytic-stress-cuda-empty-spin` (cuda) — Match CPU endpoint and
   finite spin-XC boundary derivatives without host numerical epilogues.
10. `pw-nlcc` (cpu, cuda) — Read core charge and include it in XC, ionic
    forces and cell derivatives (`v_xc`, `force_cc`, `stres_cc`).
11. `pw-uspp` (cpu, cuda) — Generalized overlap, augmentation charge and
    potential, projector and augmentation derivatives; not UPF parsing alone.
12. `pw-paw` (cpu, cuda) — PAW reconstruction, one-centre terms and their
    derivatives in addition to the ultrasoft machinery.
13. `pw-periodic-hybrids` (cpu, cuda) — Periodic exact exchange including
    k coupling, singularity treatment and derivatives for global and screened hybrids.
14. `pw-noncollinear` (cpu, cuda) — Two-component spinors, vector
    magnetization and XC with a genuinely canted magnetic reference.
15. `pw-soc` (cpu, cuda) — Fully relativistic spin-orbit projectors and
    derivatives on spinors; require an SOC-sensitive reference.
16. `pw-periodic-meta-gga` (cpu, cuda) — Periodic kinetic-density dependent
    XC operator and tensor, not just molecular functional support.
17. `pw-hubbard` (cpu, cuda) — PW DFT+U with matched QE projectors and
    occupation derivatives; GPW Mulliken results are not a PW pin.
18. `pw-external-nc-cuda` (cuda) — Accept CPU's external scalar NC provider
    contract beyond builtins and qualify its off-diagonal KB tensor and forces.
19. `pw-dfpt-mp` (cpu, cuda) — Replace probability-based response projectors
    for signed MP occupations. The ground-state gate is necessary but cannot
    qualify response: require an independent QE phonon reference as well.
20. `pw-cold-smearing` (cpu, cuda) — Add Marzari–Vanderbilt cold occupations
    and entropy (`Modules/wgauss.f90`, `Modules/w1gauss.f90`, index −1).
    Check a metal where Gaussian and cold fillings differ at equal width.
21. `pw-constrained-spin-smearing` (cpu, cuda) — Support the two-Fermi-energy
    branch of `weights.f90:weights` at fixed total magnetization. Verify both
    electron counts and distinct chemical potentials; multiplicity currently
    only seeds a shared-μ smeared calculation.
22. `pw-tetrahedron-occupations` (cpu, cuda) — Implement `weights.f90:weights`
    tetrahedron integration on regular meshes. Qualify Blöchl, linear and
    optimized weights separately on a partially filled band, not by taking
    a small Gaussian width.

## in_progress

## done

## blocked

Tack run directories below are relative to `/mdata/lijichen/molcrafts/.tack-autodev-runs/`.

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
