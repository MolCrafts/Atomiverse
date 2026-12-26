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
relative. These checks do not cover the other archived cases on CUDA.

## References

- CP2K XC input: <https://github.com/cp2k/cp2k/blob/master/src/input_cp2k_xc.F>
- Perdew, Burke & Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996) — PBE;
  Perdew et al., *Phys. Rev. Lett.* **100**, 136406 (2008) — PBEsol;
  Zhang & Yang, *Phys. Rev. Lett.* **80**, 890 (1998) — revPBE;
  Hammer, Hansen & Nørskov, *Phys. Rev. B* **59**, 7413 (1999) — RPBE.
