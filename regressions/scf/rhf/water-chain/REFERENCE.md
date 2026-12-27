# Parallel water chains, RHF/STO-3G

The external records in `pyscf.jsonl` come from PySCF 2.15.1. Reproduce
them from the repository root with eight OpenMP and BLAS threads.

```bash
d=regressions/scf/rhf/water-chain
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
python -B tools/pyscf_oracle/pin_rhf_water_chain.py \
  --inputs "$d/inputs.jsonl" --out raw-replay.jsonl \
  --basis sto-3g --guess minao --tol 1e-12 --density-tol 1e-12 \
  --commutator-tol 1e-6 --max-cycle 200 --level-shift 0
python -B "$d/check.py" cpu
```

Each input selects a neutral singlet chain from
`benchmarks/perf/scf/pin_pyscf.py::atoms`. The three atoms of each
monomer share an x coordinate, increasing by 4 Å per monomer. The dimer
exercises the convergence controls. The 22–23 water failures, 24-water control and 25–30 water
sweep use the same Cartesian basis and orientation. The compact 22-water control
places monomer w (zero-based) at x = 3.2 (w mod 5) Å and adds
3.2 floor(w / 5) Å to y. Its incomplete last row breaks both chain
reflections, so every component receives the relative check.

## Pin and convergence

PySCF's `scf/hf.py::kernel` builds the physical Fock after each density
update. The callback requires all three strict inequalities, including
on the final diagonalization.

- Absolute total energy change below 1e-12 Ha.
- Frobenius norm of the change in spin-summed AO density below 1e-12.
- Orthonormal commutator norm below 1e-6. For a doubly occupied
  projector the two off-diagonal blocks have opposite signs and equal
  norms, so this is √2 times PySCF's occupied–virtual gradient norm.

The reference starts from MINAO with zero damping and shift. Once the
density change falls below the square root of its tolerance the reference
finishes with unmixed Focks to avoid extrapolating nearly dependent
residuals. A rejected final check resumes from the last determinant and
counts against the 200-cycle budget. Each output line contains the first,
last and canonical checks, total energy in Ha and the negative of
`grad/rhf.py::Gradients.kernel` in Ha/Bohr. For example, the 30-water
record gives −2248.851158771694 Ha.

## Replay and limits

The replay uses fresh methods for `run` and `forces` to avoid a warm start.
It converts eV/Å to Ha/Bohr with the constants in `benchmarks/scf/hf.py`.
Both energies must pass 1e-9 relative and 1e-8 Ha absolute. Every force
must meet the existing 1e-6 Ha/Bohr absolute check, and each nonzero
component must also meet 1e-9 relative with no denominator floor.

Reflection across y = 0 exchanges the two hydrogens and fixes each
oxygen, so every oxygen y force vanishes. In odd chains reflection about
the central monomer's x plane fixes all three central atoms, so their x
forces vanish too. The replay prints the signed differences for these
zeros and the worst remaining component (zero-based atom index).

The strict relative force check currently fails even though the energy
and absolute force checks pass. Small longitudinal forces near the center
are sensitive to cancellation. Independent PySCF runs also differ by more
than 1e-9 relative there. The replay exits unsuccessfully for any failed
case after printing the whole sweep.

### Checking the precision of a pin

The replay reports `pin_reflection_atoms` and `pin_reflection_bound`.
For two corresponding atoms in opposite monomers let the printed x
forces be a and b. Reflection requires exact forces f and −f. If each
relative error is at most r, the triangle inequality gives
|a+b| ≤ |a−f| + |b+f| ≤ r (|a|+|b|). The largest lower bound over
noncentral pairs measures how well a reflection-symmetric answer could
possibly match this pin. It leaves the comparison and verdict unchanged.

For example, in the 30-water record the x forces on atoms 43 and 46
are 1.2638506745061423e-9 and −1.2638504610267345e-9 Ha/Bohr.
This pair alone requires r ≥ 8.4455e-8. The discrepancy in the reference
does not explain the entire observed CPU error.

With a CUDA-enabled installation, run `python -B "$d/check.py" cuda`
for the same coordinates and energy tolerance. The standalone CUDA
constructor exposes no separate density or orbital threshold. The
replay records exceptions for each operation and continues the sweep.

### Repeatability on identical coordinates

Repeating the pin command above with only the 30-water input gave
−1.2638500538003986e−9 Ha/Bohr for atom 46 along x after 23 cycles.
The archived 22-cycle solve gave −1.2638504610267345e−9 Ha/Bohr.
Both PySCF 2.15.1 canonical checks passed, with density changes of
5.6675e−13 and 6.1648e−13 respectively. Applying the triangle inequality
to the difference of these two values gives a minimum relative error
of 1.61105e−7 for any single answer compared with both runs. The replay
continues to compare against the archived value at 1e−9.

## Independent precision study

Use fresh output paths. The raw command above saves the entire iteration
history and exits unsuccessfully if any solve exhausts its budget. The study
records failed solves too. Each case runs in a fresh process. Set
`PIN_WORKERS` to limit concurrent processes (default one).

```bash
d=regressions/scf/rhf/water-chain
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=8 \
python -B tools/pyscf_oracle/pin_rhf_water_chain_precision.py \
  --inputs "$d/inputs.jsonl" --out precision.jsonl
python -B -m unittest discover -s "$d"
python -B "$d/compare.py" raw-replay.jsonl precision.jsonl
```

For each chain translate x by its mean. Verify all pair displacements,
species and permutations under x reversal (reverse monomer order) and
y reversal (swap the two H atoms). Retain the original axes. PySCF
`grad.rhf.grad_elec` contracts derivatives of the core, Coulomb, exchange
and overlap integrals with the density and energy-weighted density.
Negate its sum with `grad_nuc`. Apply PySCF `grad.rhf.symmetrize` to this
force, equivalent to averaging I, Rx, Ry and RxRy acting on both atom
indices and vectors. Store the unprojected values, pair bounds, correction,
net force, torque and norm of FDS − SDF from a rebuilt physical Fock.
The compact case stays in C1 without projection.

PySCF 2.15.1 ran at one and eight OpenMP threads with BLAS set to one,
using screened direct J/K (threshold 1e-16) and cached packed integrals.
Compare every ordered pair at the replay limits. The comparison exits
unsuccessfully on disagreement or incomplete convergence. The controls
exercise the same force comparison using the archive and deliberate
corruptions. For an independently certified set the replay command is
`python -B "$d/check.py" cpu certified.jsonl`.

**Certification failed.** In two sweeps only the dimer passed all pairwise
checks. In the second sweep the 30-water projected x force on atom 43
was 1.2638506120560976e-9 (one thread, direct) and
1.2638497776541056e-9 (one thread, cached) Ha/Bohr. The respective
physical commutator norms were 1.0677623753624142e-12 and
1.0832429645583114e-12. The relative difference was 6.6021e-7.
The compact cached one-thread solve exhausted 200 cycles in both sweeps.
The other compact runs differed by up to 2.6360e-9 relative in the second
sweep. The initial eight-thread raw compact solve also exhausted 200 cycles.
Its repeat converged in 142 cycles before the final check. All 11 raw
CPU replays missed the relative force limit.

No certified file is published. Establishing the small longitudinal
components requires independent higher-precision analytic gradients.
PySCF's libcint interface uses double-precision inputs and outputs.
Increasing precision after the derivative contractions cannot recover
digits lost there.
