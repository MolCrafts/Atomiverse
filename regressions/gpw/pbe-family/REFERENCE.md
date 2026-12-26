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

## pbe-family-cp2k-uks — H₃ Γ UKS, PBE / PBEsol / revPBE / RPBE (captured 2026-10-28)

Three H atoms, integer Nα = 2 / Nβ = 1, at the PW H₃ geometry (in Å) in the
same cell; the single 80 Ry grid is 36 × 32 × 30. Each external
numerical-stress calculation converged twenty SCFs and printed spin counts 2/1
throughout. Besides the energy, all nine force components and the three
diagonal stress lanes, the case checks the electron counts from the public
density payload: Tr(PαS) = 2 and Tr(PβS) = 1.

The fixture does not qualify negative raw spin densities or the empty-β
endpoint; those derivative domains are separate open questions.

## Status

Last checked 2026-11-05 on CPU (Apple M4): all seven pins pass, energy within
1.1e−9 Ha, forces within 8.3e−8 Ha/Bohr, diagonal stress within 4.1e−9 Ha/Bohr³.
The CUDA control replay below uses the periodic JSON Lines records.

## References

- CP2K XC input: <https://github.com/cp2k/cp2k/blob/master/src/input_cp2k_xc.F>
- Perdew, Burke & Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996) — PBE;
  Perdew et al., *Phys. Rev. Lett.* **100**, 136406 (2008) — PBEsol;
  Zhang & Yang, *Phys. Rev. Lett.* **80**, 890 (1998) — revPBE;
  Hammer, Hansen & Nørskov, *Phys. Rev. B* **59**, 7413 (1999) — RPBE.

## Periodic SCF control reference, CP2K 2026.2

[`cp2k-2026.2.jsonl`](cp2k-2026.2.jsonl) records the 28
`dft.gpw.periodic` cases from `benchmarks/periodic/bench_gpw.py`. Each
case identifies the archived input by SHA-256. The row's `oracle_input`
locates its deck under `cp2k-inputs/` or `benchmarks/periodic/fixtures/`.
Use the basis and potential tables shipped with CP2K. From the repository
root, with the benchmark dependencies and CP2K 2026.2 on PATH, run

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python - <<'PY'
import json
from benchmarks.periodic.bench_gpw import SPEC
from benchmarks.periodic.adapters import oracle_adapter

for row in SPEC.rows:
    if row.capability != "dft.gpw.periodic":
        continue
    participant = next(p for p in row.participants if p.id == "cp2k.cpu")
    for system in row.systems:
        run = oracle_adapter(row, system, participant, 4)()
        meta = run["metadata"]
        print(json.dumps(dict(case=row.id, version=meta["engine_version"],
                              deck_sha256=meta["archived_input_sha256"],
                              observables=run["observables"]), allow_nan=False))
PY
```

Use the same rows with `atv_adapter` and participant `atv.cpu` to replay
the public GPW calculation. The periodic participant checks the Frame
virial against volume times stress, with the same sign. Compare energy in
Ha, ordered Cartesian forces in Ha/Bohr and xx, yy, zz stress in Ha/Bohr³
at the componentwise gates above. The independent observables come from
CP2K Quickstep's `scf_env_do_scf` in `src/qs_scf.F` and `do_general_diag`
or `do_general_diag_kp` in `src/qs_scf_diagonalization.F`.

### What the iteration checks establish

CP2K's mixing schedule can differ. Atomiverse checks the maximum entry
magnitude of R = X†(HPS − SPH)X, X†SX = I, over all spins and k-points.
After a previous energy exists, both |ΔE| < tol and max|R| < residual_tol
must hold to skip the density update. Criteria then judge the completed
iteration. Stop takes precedence over convergence. The energy at the
accepted density comes from the physical Hamiltonian.

At Γ the spin channels share Pulay coefficients minimizing the sum of the
squared residual norms under Σc = 1. At multiple k-points each spin has
its own history with Gram entries Σₖ |wₖ| Re Tr(Rᵢₖ†Rⱼₖ). Only the metric
uses absolute weights. Densities and energies retain signed weights.
A singular system keeps the most recent physical Hamiltonian. Synthetic
unit checks cover these control decisions independently of SCF step counts.

### CUDA control and replay

Build the periodic participant with GPW and CUDA. Set both
`ATV_BENCH_PERIODIC` and `ATV_BENCH_PERIODIC_CUDA` to the resulting
`atv_periodic_dft`. Use the same adapter and system for `atv.cpu` and
`atv.cuda` wherever the row declares both. Check each against CP2K at
the gates above. Check FP64 CUDA against CPU separately at relative
error 1e−9 per component, including the diagonal virial. Zero reference
components require exact zeros.

The 27 periodic rows with a CUDA participant passed the CP2K 2026.2
gates and the CPU energy comparison. At the separate 1e−9 CPU parity
gate, 25 rows missed at least one force component and 22 missed at
least one diagonal stress component. All 236 component failures also
occurred before device control at `47963dd4e`. Error magnitudes moved
in both directions. These results establish SCF energy parity only.

The device stores Hamiltonians with stride n² per k-point and residuals
with stride max(mₖ)², where mₖ is the retained overlap rank. Only the
first mₖ² residual entries participate. An interleaved real dot product
computes the real part of the complex inner product. The newest row of
the circular Gram matrix costs O(d Σₖ mₖ²) for history depth d. Partial
pivoting solves the unscaled bordered equations Bc − λ1 = 0, 1ᵀc = 1
in O(d³). Mixing costs O(d Σₖ n²). The eigenproblem uses X†HX and
reconstructs the occupied projector in the AO basis. Solver information
is latched before committing the trial.

A conditional graph guards the KS phase. The orbital graph runs outside
the conditional node so cuSOLVER can use its full graph implementation
at larger ranks. The eigensolver writes scratch on every submission.
Retaining the density suppresses history updates and orbital commits
even if a second criterion requires another KS build. A terminal verdict
also suppresses further KS builds. The
criterion reduction takes O(number of registered policies) per submission.
Trace the interval from the first phase launch through the final
composition, excluding setup, result retrieval and derivatives.

### Bounded SCF submission

After each group of C = 4 submissions (including a short final group),
copy the device enable flag into a pinned slot. A callback on that stream
publishes the slot in order. The producer waits on a host condition variable
only with W = 2 outstanding groups. It drains completed slots before reuse.
A terminal iteration s can be first in its group, so the last submitted
iteration is at most min(max_iter, s + WC − 1). No later vote can alter s.
Trace storage costs O(CW) and verdict traffic costs one integer per group.

For a control replay, register a required criterion that stays unsatisfied
and a guard that stops on iteration 3, 4 or 5 (one-based). Compare the
device policy with host polling and an exact budget for each stop. Check
the first reason, energy, residual, iteration count and ordered trace.
A budget ending before the guard must report only the completed prefix.
The same checks apply at Γ for both spins and with multiple k-points.

### Dense Hermitian eigensolve

A zero host workspace query alone does not guarantee residency. The
large-matrix path of CUDA 13 XsyevBatched reads back a norm and waits.
Above rank 256, use the round-robin pivot schedule of
`src/cuda/scf/eigen_solver.cu` across a cooperative grid. For
b = Aⱼᵢ, g = (Aⱼⱼ − Aᵢᵢ)/2, set
t = |b|/(g + copysign(hypot(g, |b|), g)), c = 1/√(1+t²) and
s = ct b/|b|. The columns (c, −s) and (conj(s), c) define a unitary
rotation J. Each round transforms disjoint tiles by J†AJ and accumulates
VJ, preserving the eigenvalues and the AO projector after back transformation.
An odd rank uses an idle partner. A sweep without a pivot above
2.22e−16 max(1, |Aᵢᵢ|, |Aⱼⱼ|) ends the solve. Failure to settle in
48 sweeps latches an error. Each sweep costs O(m³) and the vectors
occupy O(m²) scratch. Stable diagonal ranks order the eigenpairs.

### Final Γ projector

The accepted density sets the energy and grid potential. As in CPU
`store_converged_state` and `store_converged_state_uks`, diagonalize that
physical Hamiltonian without extrapolation or level shift. For occupied
columns C and occupations f, publish P = C f Cᵀ and use it alongside
W = C f ε Cᵀ in the derivatives. At finite residual P can differ from
the density used to build the potential. The resident force path keeps
that input intact and stores the final projector separately. The canonical
solve already forms both the occupied columns and P, so this takes one
additional n × n buffer and no extra diagonalization.

### Reproducible single-grid Γ integration

The adjoint of compact density accumulation is
Vᵤᵥ = Σₐ w V(a) χᵤ(a) χᵥ(a). As in CPU `integrate_potential`, split
the active grid into fixed contiguous chunks. One block accumulates the
upper triangle for each chunk in point order and another kernel folds
the chunks in order and mirrors the result. This keeps the reduction
order independent of block scheduling when nearly dependent residuals
make DIIS sensitive to rounding. With kₐ active functions at point a
and q chunks the cost is O(Σₐ kₐ² + q n²), with q n² scratch doubles
allocated at setup. The CPU chunk policy caps scratch at 64 MiB or one
matrix, whichever is larger.

### Grid energy and the stop decision

The Hartree, local and XC terms integrate ρV/2, ρV_loc and ρ ε_xc
respectively, using the same charge and spin densities as the corresponding
potentials. Each grid block writes one partial sum. A final block reads
those sums in fixed strides and applies the quadrature weight after a
fixed tree reduction. This removes block arrival order from the energy
difference used for stopping. Work is linear in the grid size and scratch
holds one double per contributing block per term, allocated at setup.

### Periodic multigrid density replay

For ρ(g) = Σᵢ wᵢ χᵢ(g), the periodic KS chain assigns contiguous
product ranges to private density grids. Each block visits products in
order. A window wider than the periodic cell is split into tiles at most
one period wide per axis. Each tile therefore writes any wrapped grid
point at most once, and successive tiles retain all image contributions.
A final kernel sums partial grids in chunk order before prolongation.
This prevents scheduling differences from perturbing the residual history.

For N points, q chunks and W total product window volume, work is
O(W + qN). The workspace is reused across levels. As in CPU
`multigrid.cpp`, the 64 MiB chunk budget has an eight-grid minimum
for parallelism and a 64-grid maximum. Empty levels need no scatter.
