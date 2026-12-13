# Periodic PBE D3 — fixed occupations, Γ

## Oracle and reproduction

`pins.jsonl` contains the final totals printed by unmodified QE 7.6 `pw.x`,
one MPI rank, four OpenMP and OpenBLAS threads. Each row records the SHA-256
of the executable, input, pseudopotentials and raw output. The `.out` files
are retained in the `pw-periodic-dispersion-cpu-oracle` Tack job directory
(`c-6ae45c4b-cd9`, run `ddc70f485f674ea49a35cbd151b6ea42`). From the source
copy in the job image:

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python3 tools/qe_oracle/inputs/pw-periodic-dispersion/capture.py \
  --pw /usr/local/bin/pw.x --cases regressions/pw/periodic-dispersion/qe-inputs \
  --output "$JOB/results.json"
```

The capture program stages `tests/data/pw/O_ONCV_PBE-1.2.upf` and
`regressions/pw/pbe-family/qe-inputs/h3-uks-rpbe/H_GTH_PBE_q1.gth` as needed.
Divide the final `!` energy and ordered Ry/au forces by two. Multiply the
Ry/bohr³ stress by `13.605693122994 / 0.529177210903³` for eV/Å³, in
xx, yy, zz, xy, xz, yz order (compression positive).

`water` is the periodic benchmark's skew H–O–H deck. `dense` shortens the
cell and stretches one OH bond (QE prints H coordination 0.591). With just
two atoms every triangle in `hydrogen` necessarily repeats a basis index.
Each geometry has an uncorrected control and both damping choices with and
without ATM. The consumer `probe.cpp` links only `atomiverse` (C++20);
`python3 regressions/pw/periodic-dispersion/check.py build/autodev/pw_d3`
runs it from the source root. One `forces(frame, true)` publishes energy,
forces and extensive virial from the same SCF. Total limits are 1e-5 Ha,
1e-4 Ha/Bohr per component and 2e-3 eV/Å³ per stress component. Differences
against off and against the corresponding two-body run separately require
nonzero energy changes and errors below 1e-7, 1e-6 and 2e-5 in those units.

The clean Release build in `pw-periodic-dispersion-cpu-verify` (Tack
`c-efdc6164-485`, run `173828558fbf4aaf93458c951ce33457`) passed all five
`PeriodicD3` units. The first 15 public-consumer comparisons gave these
maximum absolute errors, rounded up:

| Observable | Ha | Ha/Bohr | eV/Å³ |
| --- | ---: | ---: | ---: |
| Total | 1.05e-6 | 8.55e-6 | 8.72e-6 |
| D3 minus off or ATM minus pair | 3.58e-9 | 4.79e-9 | 8.80e-7 |

`results.json` in that run contains per-case elapsed seconds and errors;
`repeat/results.json` holds the same-pod QE measurements. Both subprocess
timers include program startup and the entire energy/forces/stress solve.
QE uses the deck's 72³ FFT mesh and PW selects its native FFT mesh from the
same cutoff. No separate energy-only timing is included.

Same-pod repeat, one rank and four threads each, wall seconds (join the
second CPU pass with `repeat/results.json` by case, not the initial
`qe_seconds` pin field):

| Case | QE | CPU | CPU relative to QE |
| --- | ---: | ---: | --- |
| water-zero | 5.8452 | 2.1376 | 2.73x faster than QE |
| water-zero-atm | 6.6722 | 2.1137 | 3.16x faster than QE |
| dense-bj | 7.9383 | 1.1291 | 7.03x faster than QE |
| dense-bj-atm | 10.4230 | 1.1986 | 8.70x faster than QE |
| dense-zero-atm | 10.7347 | 1.1826 | 9.08x faster than QE |

### Independent energy derivatives

Repeat the capture with `--cases regressions/pw/periodic-dispersion/derivatives`
in a separate job directory. `derivatives/pins.jsonl` records job
`c-2d46422c-34d` (`pw-periodic-dispersion-cpu-derivatives`, raw run
`2173a18be30e4358b46c43635f15ade5`). For each perturbation subtract the
uncorrected energy from BJ+ATM before central differencing. `xp`/`xm` move
the first H by ±0.001 Å in x. `sp`/`sm` apply x → x ± 0.001 y to positions
and lattice columns, so the negative derivative divided by volume is σxy
without a factor of two. From the printed QE totals:

| Correction | Energy difference | QE analytic difference |
| --- | ---: | ---: |
| First H Fx (Ha/Bohr) | 0.0029872054 | 0.0029884750 |
| σxy (eV/Å³) | 0.0016055105 | 0.0016031033 |

## Algorithms and data

QE source tag `qe-7.6`: `PW/src/input.f90` (`dftd3_iosys`),
`PW/src/electrons.f90` (`dftd3_pbc_dispersion`), `PW/src/forces.f90` and
`PW/src/stress.f90` (`dftd3_pbc_gdisp`). The reference is the ordinary
`dft-d3/core.f90` `pbcncoord`, `getc6`, `get_dC6_dCNij`, `pbcedisp`,
`pbcthreebody` and `pbcgdisp` path, not the Hessian implementation.
The H/O rows of `dft-d3/pars.f90` (Grimme et al., JCP 132, 154104, 2010)
are ordered by H CN (0.9118, 0) and O CN (0, 0.9925, 1.9887); cross terms
are transposed when species order reverses. The scaled covalent radii,
`r2r4` and triangular H–H/H–O/O–O damping radii follow QE's D3 tables.
Other species and non-PBE functionals are not extrapolated.

Wrap fractional positions and enumerate translations bounded by the ceiling
of the cutoff divided by each face height. Order sites by basis index, then
lexicographic translation. Anchor the least site at translation zero. Its
forward neighbors include all images of larger indices and only positive
translations of its own index. Each pair and each unordered pair of forward
neighbors thus represents one translation orbit, even for identical indices;
no further symmetry weight is applied. The closing edge is the difference of
the two displacements. Squared cutoffs are 9000 bohr² for dispersion and
1600 bohr² for coordination and every ATM edge.

Each short edge adds `h = 1/(1+exp(-16(Rcov/r-1)))` to both endpoints.
Interpolate C6 once per basis pair using normalized `exp(-4 |CN-CNref|²)`
weights. The derivative is `Σ w' (Cref-C6) / Σ w`; use the nearest reference
when weights vanish. `C8/C6 = 3 q_i q_j`. PBE zero uses s6=1, s8=0.722,
sr6=1.217, sr8=1 and exponents 14,16. BJ uses s6=1, s8=0.7875 and
`D = 0.4289 sqrt(C8/C6) + 4.4407` bohr. Both pair energies are linear in C6.

For squared triangle edges x,y,z let P=xyz, B=(y+z−x)(x+z−y)(x+y−z),
U=1+3B/(8P), A=U/P^(3/2). This is the cosine law without inverse angles.
With `g = (sqrt(P)/(R0ij R0ik R0jk))^(1/3)`, `f = 1/(1+6(0.75g)^−16)`,
and C9 the geometric square root of the three C6 factors, E=C9 f A.
The same traversal evaluates

```
A_x = P^(-3/2) [3 (B_x − B/x)/(8P) − 3U/(2x)]
E_x = C9 f [A_x + (8/3) A (1−f)/x],    E_C6 = E/(2 C6).
```

Accumulate the C6 chain into λ = ∂E/∂CN. Each short edge then adds
`−16 (λ_i+λ_j) Rcov h(1−h)/r³` to `p = 2 E_x`. For displacement d from
i to j, forces receive +pd and −pd, and W receives −p d⊗d even for self
images. The reported stress is W/Ω. No density or SCF iteration changes.

For N atoms, T candidate translations and m_i short forward neighbors,
work is O(N²T + Σ m_i²), storage O(N² + T + Σ m_i). Triangles are streamed,
not stored. Large lists use 16 interleaved OpenMP tiles with independent
force, CN and virial sums merged in tile order.
