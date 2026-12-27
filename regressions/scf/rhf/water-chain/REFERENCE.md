# Parallel water chains, RHF/STO-3G

The external records in `pyscf.jsonl` come from PySCF 2.15.1. Reproduce
them from the repository root with eight OpenMP and BLAS threads.

```bash
d=regressions/scf/rhf/water-chain
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
python -B tools/pyscf_oracle/pin_rhf_water_chain.py \
  --inputs "$d/inputs.jsonl" --out "$d/pyscf.jsonl" \
  --basis sto-3g --guess minao --tol 1e-12 --density-tol 1e-12 \
  --commutator-tol 1e-6 --max-cycle 200 --level-shift 0
python -B "$d/check.py" cpu
```

Each input selects a neutral singlet chain from
`benchmarks/perf/scf/pin_pyscf.py::atoms`. The three atoms of each
monomer share an x coordinate, increasing by 4 Å per monomer. The dimer
exercises the convergence controls. The 24-water control and 25–30 water
sweep use the same Cartesian basis and orientation. No compact geometry
is inferred from this series.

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
