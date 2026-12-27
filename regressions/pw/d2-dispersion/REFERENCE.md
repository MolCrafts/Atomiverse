# Periodic Grimme D2: skew Γ PBE water and displaced SiC

Grimme D2 on CPU and CUDA PW against QE 7.6 `pw.x`: total energy, every
force component and all six stress components, plus the D2-only differences
(each deck minus its `-off` twin).

Files: `qe/<case>.in` + `qe/<case>.out` (9 decks and QE outputs),
`pins.jsonl` (9 pins), `C_GTH_PBE_q4.gth` (the C potential the SiC decks
read), `case.h` + `cpu.cpp` / `cuda.cu` (the Atomiverse case, public API
only: `pw::D2` from the deck's `london_*` lines).

## Cases

| Deck | s6 | cutoff (Bohr) | C6 (Ry Bohr⁶) | R0 (Bohr) | QE Dispersion Correction (Ry) |
| --- | ---: | ---: | --- | --- | ---: |
| `water-off` | — | — | — | — | — |
| `water-on` | 0.82 | 17.3 | O 48, H 6 | O 2.7, H 2.1 | −0.00215664 |
| `water-scaled` | 0.41 | 17.3 | O 48, H 6 | O 2.7, H 2.1 | −0.00107832 |
| `water-short` | 0.82 | 9.4 | O 48, H 6 | O 2.7, H 2.1 | −0.00163704 |
| `water-long` | 0.82 | 22.7 | O 48, H 6 | O 2.7, H 2.1 | −0.00221217 |
| `water-self` | 0.82 | 17.3 | O 48, H 0 | O 2.7, H 2.1 | −0.00063759 |
| `water-below` | 0.82 | 6.5 | O 48, H 0 | O 2.7, H 2.1 | 0.00000000 |
| `sic-off` | — | — | — | — | — |
| `sic-on` | 0.82 | 17.3 | Si 120, C 32 | Si 3.1, C 2.6 | −0.01904448 |

Water: skew 4.4/4.2/4.0 Å cell, one H wrapped by −a, `ecutwfc/ecutrho =
12/48` Ry, explicit 72³ grid, O ONCV (`tests/data/pw/O_ONCV_PBE-1.2.upf`)
and H GTH-PBE-q1. `water-self` keeps only O–O pairs, i.e. the self images of
the one O: nonzero energy and stress, no force change. `water-below` has no
O–O image within 6.5 Bohr, so QE prints a correction of exactly zero.
SiC: distorted zincblende primitive cell with C displaced off the
quarter-sum of the lattice vectors, four doubly occupied bands, 16/64 Ry,
16³ grid, Si and C GTH-PBE-q4 (Krack, TCA 114, 145 (2005), CP2K v2025.1
`data/GTH_POTENTIALS`; Atomiverse uses the same analytic rows). The C6/R0
values are fixture parameters (QE `london_c6`, `london_rvdw`), not material
defaults; the Grimme 2006 table (`core/dispersion/dftd2_parameters.h`) applies
to elements a deck does not replace. All decks: PBE, fixed occupations, Γ,
`nosym`, `mixing_beta = 0.3`, `conv_thr = 1e-12`.

## Oracle

Quantum ESPRESSO 7.6 `pw.x` (`/usr/local/bin/pw.x` in the autodev image), one
MPI rank, `OMP_NUM_THREADS=4`, each deck run as `<case>.in` next to its
pseudopotentials. Every pin row records the SHA-256 of its deck, its QE output
and the pseudopotentials it read:

| File | SHA-256 |
| --- | --- |
| `O_ONCV_PBE-1.2.upf` | `212d0bcacf75a66f5e086100069a3ddf5d754afd335f054ddfb4ca4b9e730400` |
| `H_GTH_PBE_q1.gth` | `a08012117c66d3f725ac5e672e1a061a22c41c4d16aa4d41b6863e1c9e634916` |
| `Si_GTH_PBE_q4.gth` | `222587513bae95c817cba4b9120d634876ce868ee08e019a284c04f109e297c8` |
| `C_GTH_PBE_q4.gth` | `dce9b7b95853515792792acf3f9c6b3399bd7725f57b523cec9a9b408ddd3e46` |

`pins.jsonl` is

```sh
python3 tools/qe_oracle/pin_periodic_dispersion.py capture \
  --decks regressions/pw/d2-dispersion/qe \
  --command 'OMP_NUM_THREADS=4 pw.x -in <case>.in (one MPI rank; pseudopotentials staged next to the deck)' --output regressions/pw/d2-dispersion/pins.jsonl
```

on the archived outputs: final `!` energy / 2 (Ha), the ordered total-force
block / 2 (Ha/Bohr), the total stress × 13.605693122994 / 0.529177210903³
(eV/Å³, compression positive, xx yy zz xy xz yz) and QE's printed
`Dispersion Correction` (Ry). Each row keeps the quoted QE lines.

## Check

For the Python CPU replay, use a PW-enabled installation from the repository
root. Set `TMPDIR` to a writable scratch directory. The client checks all
nine totals and seven differences, including the unchanged forces for
`water-self` and exact zero correction for `water-below`. One thread keeps
the independent SCF replays comparable for these exact checks.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=".:${PYTHONPATH}" \
  python3 regressions/pw/d2-dispersion/python.py "$TMPDIR/pw-d2-python.jsonl"
python3 tools/qe_oracle/pin_periodic_dispersion.py check \
  regressions/pw/d2-dispersion/pins.jsonl "$TMPDIR/pw-d2-python.jsonl"
```

Run `cpu` / `cuda` on the decks from the source root and compare:

```sh
build/d2_cpu regressions/pw/d2-dispersion/qe/*.in > cpu.jsonl
python3 tools/qe_oracle/pin_periodic_dispersion.py check \
  regressions/pw/d2-dispersion/pins.jsonl cpu.jsonl
```

Totals: 1e-5 Ha, 1e-4 Ha/Bohr per component, 2e-3 eV/Å³ per component.
D2-only differences (deck minus `-off`): 1e-7 Ha, 1e-6 Ha/Bohr,
2e-5 eV/Å³, and a nonzero energy change unless QE printed a zero
correction (`water-below`). The difference checks certify the D2 term: the
SiC force change (6e-5 Ha/Bohr) is below the total force tolerance.

## Algorithm

QE tag `qe-7.6`: `Modules/mm_dispersion.f90` (`init_london`,
`energy_london`, `force_london`, `stres_london`), `Modules/rgen.f90`,
`PW/src/input.f90` (`london_*`). Method and table: S. Grimme, J. Comput.
Chem. 27, 1787 (2006); QE's `vdw_coeffs` (C6 in Ry Bohr⁶, R0 in Bohr,
Z = 1..86) are `core/dispersion/dftd2_parameters.h` verbatim.

C6_ij = √(C6_i C6_j), R_ij = R0_i + R0_j, x = 20 (r/R_ij − 1),
f = 1/(1 + e⁻ˣ) (f = 1 for x ≥ 40, as `energy_london`), A = s6 C6_ij f/r⁶,

```
E = −Σ A,   ∂E/∂r² = A (6 − 20 r/R_ij · e⁻ˣ f) / (2 r²).
```

A displacement d from i to j with p = 2 ∂E/∂r² adds +p d and −p d to the
forces and −p d⊗d to the virial; the stress is W/Ω. Sites are wrapped and
the translations bounded by ceil(cutoff / h_k) for face heights h_k, which
holds every image within the cutoff; each pair i < j is one translation
orbit, a self pair uses the positive half of its images (QE's ½ Σ_ij).
D2 does not enter the Kohn–Sham potential: the term is added once to
energy, forces and stress, through the same path as PW D3.

Host: one pass over pairs and translations. CUDA: one block row per pair,
translations strided over blocks, enqueued on the solver stream before the
SCF with the D3 two-body reduction and publication.

## Displaced SiC supercell benchmark

With the Python package installed and QE 7.6 `pw.x` on PATH, run from the
repository root with OpenMP affinity unset.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -m benchmarks.periodic.pw_d2 --system sic16 --repeat 5
```

The benchmark repeats `sic-on.in` twice along each lattice vector (16 atoms,
32 bands, 32³ FFT grid). It sets QE `conv_thr` and `diago_thr_init` to
1e-9 Ry and uses the replay's 1e-9 density tolerance. These convergence
measures differ. Each alternating pair, including warmup, must pass the
same total energy, force and stress limits as the archived decks.

When atomic guesses are insufficient, the CPU Davidson solver seeds the
lowest kinetic modes. For a reflection-invariant operator it completes any
split pair and uses the orthonormal columns
`(e_q + e_-q)/sqrt(2)` and `i(e_q - e_-q)/sqrt(2)`, keeping self-partners
as unit columns. This unitary rotation preserves the pair's span and makes
each column conjugate symmetric, so the existing real projected solver
can be used. Without reflection symmetry the unit columns remain complex
basis vectors. For B kinetic seeds over G modes, direct initialization
costs O(GB) including zero fill, avoiding O(GB²) Gram-Schmidt work.
Incoming trial orbitals still undergo both projection passes.
