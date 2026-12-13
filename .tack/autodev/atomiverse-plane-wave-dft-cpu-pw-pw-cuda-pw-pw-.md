# Plane-wave DFT: CPU and CUDA PW

Gate each case against live Quantum ESPRESSO 7.6 `pw.x`: energy including
−TS when smeared within 1e-5 Ha, every force component within 1e-4 Ha/Bohr,
and all six stress components within 2e-3 eV/Å³. Keep decks and reference
records together under `regressions/pw/` and record the oracle pin script.

## pending

Wave 1 census on `dev`, 2026-12-13: 24 open gaps. Select ranks 1 and 3
in parallel (stress dispatch/virials versus force pin/kernels). Rank 2
shares CUDA solver and virial files with rank 1; serialize those ports.
The two historical blocks below are lifted and counted once here. Resume
on the named branches; branch-only CPU evidence is not a pass on `dev`.
Run only via Tack on Lavas A100 (sm_80), including CPU and live QE.

Apply the live gate above to each backend and compare CUDA with same-settings
CPU. Require converged solutions, compression-positive xx, yy, zz, xy, xz, yz
and, for closed-form stress items, proof the analytic path ran: a numerical
strain fallback is not a pass. Keep the full-SCF deformation and rotation
checks separate from the live tensor comparison.
Record inputs, pin command and raw QE evidence alongside each REFERENCE.md.
These are scope findings, not measurements. Fortran paths default to QEF/q-e
`qe-7.6/PW/src/`.

1. `pw-analytic-stress-cpu-mp` (cuda remaining) — Continue
   `autodev/pw-analytic-stress-cpu-mp` at `08353c5f5`. Retain the CPU work;
   port the complete `regressions/pw/mp1-stress/` matrix, not just Γ PBE.
   Check all 20 Si₂ RKS/skew H₃ UKS decks, five XC models, Γ and eight k
   points, signed tails and shared μ. Use `stress.f90:stress`,
   `weights.f90:weights` and `Modules/{wgauss,w1gauss}.f90`. Require
   device tensor assembly, dispatch proof, rotation and strain controls.
2. `pw-analytic-stress-cuda-gamma-uks-fd` (cuda) — Resume
   `autodev/pw-analytic-stress-cuda-gamma-uks-fd` at `689873073`.
   Cache both spin eigensystems, fill once at shared μ and form both
   densities from matching coefficients. Check H₃ and magnetic SiH with
   projectors, tiny tails, all nine frozen strains, publication/reuse and
   device memcheck (`weights.f90:weights`, `stress.f90:stress`).
3. `pw-nc-upf-kb-force` (cpu, cuda) — Continue `autodev/pw-nc-upf-kb-force`;
   preserve its displaced Γ Si₂ input under `regressions/pw/nc-upf-kb-force/`.
   Pin scalar NC-UPF without core correction. Capture the nonlocal vector
   separately from the total (`forces.f90:forces`, `force_us.f90:force_us`);
   require a component above the force tolerance and a failed comparison
   when KB is omitted. The displaced GTH CPU twin and mixed-cell totals do
   not prove this. Keep changes in the case, dedicated pin and force kernels.
4. `pw-mp-density-boundary` (cpu, cuda) — Restore variational LSDA × MP1
   on skew Γ H₃, 0.04 Ry. Retain the failed simple −xx strain and run the
   reference and both strains to joint residual ≤1e-9. Check the independent
   full-SCF free-energy slope against xx stress. Follow `v_of_rho.f90:v_xc`
   and `mix_rho.f90:mix_rho` in the XC/density paths; do not change signed
   occupations, unclip just the potential or increase the iteration budget.
   Own `regressions/pw/mp-density-boundary/`.
5. `pw-analytic-stress-cuda-multik` (cuda) — Replace Γ-only assembly with
   weighted Bloch RKS/UKS tensors for fixed and FD fillings; include shifted
   and full meshes, one global μ when smeared, and nonlocal projectors.
6. `pw-analytic-stress-cpu-empty-spin` (cpu) — Complete empty/nominally
   empty channel derivatives beyond fixed Γ LSDA, including GGA, general k
   and Gaussian/MP endpoints. FD already bypasses the nominal spin-count
   restriction. Distinguish actual empty channels from small tails.
7. `pw-analytic-stress-cuda-mp` (cpu, cuda) — Beyond rank 1, qualify
   higher-order signed MP tensors on CPU first, then CUDA, including shifted
   general k and both spin modes. Require identical QE order, not MP1 pins.
8. `pw-analytic-stress-cuda-gaussian` (cuda) — Gaussian RKS/UKS free-energy
   tensor at Γ and general k, not just smeared energies and numerical stress.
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
23. `pw-periodic-xc-provider` (cpu, cuda) — Admit batched external XC in
    PW with spin/sigma derivatives and matching energy-density units. Pin a
    provider-driven spin GGA against QE, proving the builtin was not used.
24. `pw-periodic-dispersion` (cpu, cuda) — Qualify periodic D3 through PW
    with matched damping and three-body settings, including image forces
    and cell derivatives. Require a nonzero correction versus dispersion off.

## in_progress

## done

## blocked

Both entries below were unblocked on 2026-12-13; see the top of ## pending.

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
