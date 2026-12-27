# UHF state selection in parallel OH chains

PySCF 2.15.1 supplies the independent cold starts and stationary determinants
in `pins.jsonl.gz`. Run from the repository root with PySCF, molpy and an
HF-enabled Atomiverse Python installation. The CMake include adds only an
explicitly requested diagnostic executable.

```sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
d=regressions/scf/uhf/oh-chain
python tools/pyscf_oracle/pin_mulliken.py --oh-chain | gzip -n9 > "$d/pins.jsonl.gz"
cmake -S . -B build -DATV_BUILD_HF=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PROJECT_Atomiverse_INCLUDE="$PWD/$d/client.cmake"
cmake --build build --target oh_determinant
export PYTHONPATH="tools/pyscf_oracle:regressions/scf/properties/mulliken-ground:${PYTHONPATH:-}"
build/oh_determinant | python "$d/compare.py"
```

Each neutral radical has O at (i d, 0, 0) and H at (i d, 0, 0.96966)
in Å, starting at i = 0. Use spherical def2-SVP, 4000 MB, zero damping,
DIIS starting at cycle index 1 and no initial spin symmetry breaking.

| OH | d (Å) | AOs | α, β | DIIS space | cycle cap | PySCF cycles | energy (Ha) | ⟨S²⟩ |
|---|---|---|---|---|---|---|---|---|
| 5 | 1.5 | 95 | 25, 20 | 6 | 200 | 169 | −375.9332128767679 | 8.804105041124451 |
| 16 | 3.5 | 304 | 80, 64 | 8 | 400 | 135 | −1205.1769503204455 | 72.07774849806886 |

PySCF `scf/hf.py:init_guess_by_minao` projects occupied atomic ANO
orbitals. Atomiverse transforms the target cross overlap B into the spherical
basis before solving S C = B. Each spin starts at C diag(f) Cᵀ / 2 without
rescaling. This uses one metric solve and matrix products, cubic in basis size.
The one-radical seed check uses the same geometry at i = 0. PySCF
`UHF.get_init_guess()` with `init_guess_breaksym=0` gives the normalized
first diagonal 1.0819260541158786 and spin trace 4.492092100354493.

Both solves require an energy change below 1e-12 Ha and residual below
1e-10. PySCF `hf.kernel` reports the strict iteration before its extra
canonicalization. Use `direct_scf_tol=1e-16` because default screening left
a rebuilt 16-OH gradient of 3.28e-10. The comparison also checks the
physical occupied–virtual gradient below 1e-10 on the published determinant
via `uhf.get_grad` with a fresh potential. The two independent PySCF
runs agreed within 3e-12 Ha and 3e-14 in spin square for five OH and
within 3e-12 Ha and 1e-13 in spin square for sixteen OH.

The full overlap check verifies the shared real spherical ordering.
With D the diagonal ratio of AO norms, use D⁻¹ S D⁻¹, D C and D P D to
preserve Tr(P S). The archive rounds matrix entries to 14 decimal places.
All limits are absolute. Seed entries and spin traces must agree within
1e-9, occupations within 1e-12, energies within 1e-8 Ha and ⟨S²⟩ within
1e-9. Each singular value of Coccᵀ S Cref must be within 1e-9 of one.
For S = L Lᵀ compare occupied projectors of Lᵀ C in Frobenius norm
within 1e-8. This avoids cancellation in 2 Σ(1 − σ²). A sign change or
occupied permutation passes. Exchanging the last occupied and first virtual
alpha orbitals and updating the density must fail.

PySCF `uhf.mulliken_pop` and `uhf.mulliken_spin_pop` on the C++ density
and the independent pin both check the first Python population read.
The limit is 1e-8 electrons per atom and for the molecular totals.
The historical Hcore fallback with constructor mixing missed by
1.286543759 electrons in spin for five OH and up to 0.0035362 electrons
in charge for sixteen OH. These are failed comparisons. With projected
MINAO and default mixing, five OH exhausted 200 cycles and sixteen OH
still missed by 0.00328 electrons. Use fresh methods and match both
the seed and the mixing controls to select the archived states.

For the sixteen-radical benchmark, use the same environment and a fresh
output directory. The framework interleaves Atomiverse and PySCF for five
warm samples each, reversing their order on alternate repeats. Each call
starts from MINAO and checks the resulting energy and spin square.

```sh
python -m benchmarks.scf.bench_uhf --tier performance --system oh16 \
  --threads 8 --warmup 1 --repeats 5 --out build/uhf-oh16
```
