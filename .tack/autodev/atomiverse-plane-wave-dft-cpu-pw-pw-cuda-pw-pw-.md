# Plane-wave DFT: CPU and CUDA PW

Gate each case against live Quantum ESPRESSO 7.6 `pw.x`: energy including
−TS when smeared within 1e-5 Ha, every force component within 1e-4 Ha/Bohr,
and all six stress components within 2e-3 eV/Å³. Keep decks and reference
records together under `regressions/pw/` and record the oracle pin script.

## pending

Wave 1: 22 open gaps, ranked. Select 1 and 2 only. Each owns its backend's
`src/<backend>/planewave/` and mirrored headers and units, plus a separate
`regressions/pw/<slug>/` case and `tools/qe_oracle/inputs/<slug>/` capture.
No shared smearing or fixture edits are needed for these two items.

Apply the live gate above to each backend and compare CUDA with same-settings
CPU. Require converged solutions, compression-positive xx, yy, zz, xy, xz, yz
and proof the analytic path ran: a numerical strain fallback is not a pass.
Record inputs, pin command and raw QE evidence alongside each REFERENCE.md.
These are scope findings, not measurements. Fortran paths default to QEF/q-e
`qe-7.6/PW/src/`.

1. `pw-analytic-stress-cuda-gamma-uks-fd` (cuda) — Extend fixed populated
   Γ UKS to Fermi–Dirac. Cache both fresh eigensystems, fill once at shared μ,
   and reuse each spin's coefficients for density, forces and tensor. Follow
   `weights.f90:weights`, `gweights.f90:gweights_only`, `sum_band.f90:sum_band`
   and `stres_knl.f90:stres_knl`. Require skew H₃ and a magnetic nonzero-KB
   case, tiny tails, nine frozen strains, repeat requests and native memcheck.
   `pw_solver.cu:frozen_functional_admitted` excludes all smeared spin runs.
   Extend `internal/frozen_functional_virial.cu` without a second spin solve,
   new host waits or changing accepted SCF metadata. Start with the existing
   `pbe-family/qe-inputs/h3-uks-pbesol` geometry at 0.02 Ry.
2. `pw-analytic-stress-cpu-mp` (cpu) — Extend the Γ PBE MP1 exception to
   converged semilocal RKS and populated UKS across Γ and general k, including
   other supported orders. Preserve signed weights and entropy from
   `gweights.f90:gweights_only` in final-band sums (`stres_knl.f90:stres_knl`,
   `stres_us.f90:stres_us_k`). Check full-SCF deformations and rotations.
   `pw_solver.cpp:PW::evaluate_` admits MP only at actual Γ, PBE, order 1.
   Exercise `internal/pw_final_state.cpp` and `internal/frozen_functional_virial.cpp`
   on displaced Si₂ and skew H₃, including shifted k and MP2/3 controls.
   Use `Modules/wgauss.f90:wgauss` and `Modules/w1gauss.f90:w1gauss` from
   the QE root. This does not resolve the failing compressed SCF in item 3.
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
