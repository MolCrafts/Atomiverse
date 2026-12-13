# Periodic London D2: skew Γ PBE water

`qe-7.6.jsonl` contains the live PWSCF 7.6 records, not an Atomiverse
baseline. Each line includes SHA-256 of the input, raw output and both
potentials, the printed correction in Ry, total energy in Ha, ordered H–O–H
forces in Ha/Bohr and compression-positive xx, yy, zz, xy, xz, yz stress in
eV/Å³. The decks translate the mixed NC H₂O fixture by 2.67 Å along x and
wrap the first H by −a. O precedes H in the potential list. The capture
stages the two versioned assets directly from `tests/data/pw/O_ONCV_PBE-1.2.upf`
and `regressions/pw/pbe-family/qe-inputs/h3-uks-pbesol/H_GTH_PBE_q1.gth`.

| Deck | s6 | cutoff (Bohr) | O, H C6 (Ry Bohr⁶) | QE Dispersion Correction (Ry) |
|---|---:|---:|---|---:|
| off | — | — | — | disabled |
| on | 0.82 | 17.3 | 48, 6 | −0.00215664 |
| scaled | 0.41 | 17.3 | 48, 6 | −0.00107832 |
| short | 0.82 | 9.4 | 48, 6 | −0.00163704 |
| long | 0.82 | 22.7 | 48, 6 | −0.00221217 |
| self | 0.82 | 17.3 | 48, 0 | −0.00063759 |
| below | 0.82 | 6.5 | 48, 0 | 0.00000000 |

Radii are 2.7 and 2.1 Bohr. `self` has only O self images: nonzero energy
and stress, zero force difference on every atom. `below` removes those
images as well. No electronic potential or occupation changes between decks.

## Reproduction

From a fresh writable job copy with the benchmark Python dependencies,
`JOB` pointing at a fresh results directory and `atv_periodic_dft` built:

```sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export ATV_BENCH_PERIODIC=$PWD/build/autodev/bin/atv_periodic_dft
python3 tools/qe_oracle/inputs/pw-d2-dispersion/capture.py --pw /usr/local/bin/pw.x --cases regressions/pw/d2-dispersion --output "$JOB/results.json"
python3 regressions/pw/d2-dispersion/check.py "$JOB/results.json"
```

Each `qe/<sample>/qe.out` is stdout from `/usr/local/bin/pw.x -in qe.in`.
Tack `c-96f9997a-cf7`, run `2d6e82741531439f815955870670fa99`, used one
MPI rank, eight OpenMP threads, one OpenBLAS thread. The first measured
`on` run and one warm repeat each launch a fresh process and SCF, with
no restart or cache flush. Wall time covers E, all forces and stress together:
QE 6.331 and 6.444 s, CPU 2.105 and 2.124 s (3.01x faster than QE on the
first sample and 3.03x faster than QE on the repeat).

| Maximum absolute error over decks | Ha | Ha/Bohr | eV/Å³ |
|---|---:|---:|---:|
| Total | 9.794e-7 | 6.183e-7 | 6.703e-7 |
| Total gate | 1e-5 | 1e-4 | 2e-3 |
| Difference from off | 3.770e-9 | 4.436e-9 | 8.661e-7 |
| Difference gate (printed precision) | 1e-8 | 1e-8 | 1.1e-6 |

## Observable and implementation

QE tag `qe-7.6`: `PW/src/input.f90` (`iosys`), `Modules/mm_dispersion.f90`
(`init_london`, `energy_london`, `force_london`, `stres_london`),
`Modules/rgen.f90` (`rgen`), `PW/src/electrons.f90` (`electrons_scf`),
`PW/src/forces.f90` and `PW/src/stress.f90`. QE adds a geometry-only
correction to its SCF totals. Here it is added once after the electronic
derivatives, including when electronic stress uses a strain calculation.

For cell columns H, displacement d = rⱼ − rᵢ + Hn and r = |d| in Bohr,
tabulate A = s6 √(Cᵢ Cⱼ)/2 in Ha Bohr⁶ and b = 20/(Rᵢ + Rⱼ). With
t = exp(20 − br), f = 1/(1 + t), u = −Af/r⁶ and g = (−u/r²)(6 − brtf),
add u, opposite forces ±gd, and extensive virial −g d⊗d. The latter follows
from δd = δε d at fixed fractional coordinates; divide by volume once for
stress, without engineering shear factors. For br ≥ 60 the tail is negligible.

The involution (i,j,n) ↔ (j,i,−n) leaves energy and virial unchanged.
Visit every translation for i < j and only lexicographically positive n for
i = j. Self images move together, so have no force. Fold fractional offsets
s first; |sₖ + nₖ| ≤ cutoff ‖rowₖ(H⁻¹)‖ bounds each integer interval.
Reject distances outside the inclusive sphere and r² ≤ 1e−10 |a|² before
the square root. The fused pass needs O(S² + N² M) time and O(S² + N)
storage for S species, N atoms and at most M candidate translations per
pair. It neither sorts nor stores images and skips zero-strength pairs.
