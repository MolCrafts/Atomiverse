# CPU omegaB97M target-basis energy qualification

2026-11-19, base `loop/dft` 799bf4bd8, item `dft/wb97m-energy-cpu`.
The existing CPU Fock/energy algorithm passed; no production code changed.
This is spherical def2-TZVPPD H2O RKS / H2O+ UKS (5/4), wb97m-v with
NLC=0 and dispersion disabled, not the full SPICE reference model.
[Reproduction and timing boundaries](../../benchmarks/compare/WB97M_ENERGY.md).

The two private ExactJK units passed in 0.643 seconds. Maximum component errors:

| Spin case | full K (Ha) | erf K (Ha) |
| --- | ---: | ---: |
| RKS spin density | 4.9737991503207013e-14 | 1.2448375663609568e-14 |
| UKS independent spins | 2.3092638912203256e-14 | 1.2356001638513803e-14 |

All eight fresh public solves passed convergence, finite energy, |delta E| <=
1e-6 Ha, const Frame preservation and mutable Frame Hartree-to-eV publication.
Maximum observed energy errors: RKS 4.13e-13 Ha; UKS 1.28e-12 Ha.
Both run overloads are exercised twice per spin case. Native SCF cycles were
21 for RKS and 28/28/27/27 for UKS; both oracle cases took 11 cycles.
The shared exact level-3 quadrature has 33,698 points and 74 spherical AOs.
No full solve is registered in CTest.

| Complete calls | cold seconds | best of three warm seconds | process peak RSS KiB |
| --- | ---: | ---: | ---: |
| Native RKS | 1.043438569 | 1.027257805 | 178612 |
| Native UKS | 2.529176133 | 2.286749142 | 193344 |
| PySCF water | 1.983965181 | 1.829938641 | 453116 |
| PySCF water-cation | 2.507369122 | 2.405143691 | 453116 |

Both used OMP_NUM_THREADS=8 and OPENBLAS_NUM_THREADS=8, with no binding knobs.
Each timed trial creates a fresh method and starts from MINAO; warm means
process/library caches, never a prior converged density. PySCF includes grid
construction; native loads the frozen quadrature before timing. Iteration
policies differ. No matched speedup is claimed. RSS is process cumulative
high-water memory, not allocator instrumentation. An earlier passing consumer
run reused accepted densities (two warm SCF iterations); its raw output is
retained separately and is excluded from the timing table.

Scoped build passed (Release, C++20, OpenBLAS):

```sh
export ATV_MOLPY_PATH=/mdata/lijichen/dft-loop/molpy
cmake -S /mdata/lijichen/dft-loop/wt/wb97m-energy-cpu \
  -B /root/data/dft-loop/build/wb97m-energy-cpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DATV_BUILD_TESTS=ON -DATV_BUILD_HF=ON \
  -DATV_BUILD_CUDA=OFF -DATV_BUILD_PW=OFF -DATV_BUILD_GPW=OFF \
  -DBLA_VENDOR=OpenBLAS -DATV_BUILD_BENCHMARKS=ON
cmake --build /root/data/dft-loop/build/wb97m-energy-cpu \
  --target atomiverse atv_tests atv_compare_wb97m_energy -j 12
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  /root/data/dft-loop/build/wb97m-energy-cpu/tests/atv_tests \
  --gtest_filter=Wb97mEnergy.RestrictedFullAndErfSpinExchange:Wb97mEnergy.UnrestrictedFullAndErfSpinExchange \
  --gtest_output=xml:/root/data/dft-loop/wb97m-energy-cpu-units.xml
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 python3 \
  benchmarks/compare/run_wb97m_energy.py \
  /root/data/dft-loop/build/wb97m-energy-cpu/benchmarks/atv_compare_wb97m_energy
```

Raw build logs, unit XML, comparison outputs and validation JSON remain under
`/root/data/dft-loop/wb97m-energy-cpu-*`; the created build tree was deleted
at completion. Offline pins contain PySCF 2.15.1 / libxc 7.1.2 source hashes,
basis hash, AO ordering, geometry, convergence controls/records, frozen spin
densities, unscaled K matrices, energy components and all four oracle timings.

Qualified binary SHA256 before build-tree removal:

- `tests/atv_tests`: `46e5f1f094eed84f6a499035066b87fcb4ace7ae4cf816aa1d032665acbe2aa9`
- `benchmarks/atv_compare_wb97m_energy`: `21ef96793efa20397bb25fcf5b262b33ec2d80c97c8c0891e43d4251bf0d15f6`
- `libatomiverse.a`: `ffa3490206f8e02f8440cacaa17326bb22a0e213df3be81cf65040febce5613f`

CUDA builds/runs: zero (CPU item). D3(BJ), analytic gradients, multipoles and
CUDA public SCF remain unqualified by this energy gate. SPICE settings,
quadrupole conventions and reference acceptance remain separate and pending.

Simplification recheck (2026-11-19): inlined the one-use oracle solve wrapper,
resolved unit-fixture Frame columns once, and shared the benchmark's fixed
basis argument. Production code, public entries, pins and acceptance limits
are unchanged. The exact requested configure/build, two-case CTest, native
comparison, external frozen-grid PySCF timing script and RKS-only CTest repeat
all passed (maximum native energy error 1.37e-12 Ha, gate 1e-6 Ha).
The repeat retains RKS error properties after CTest overwrites
the shared XML. Logs, both XML files and current binary hashes are retained
under `/root/data/dft-loop/verify-wb97m-energy-*`; the build tree was removed
after verification. The external PySCF timing script uses the frozen grid,
whereas the earlier offline pin timings above include grid construction.
CUDA runs: zero (CPU-only simplification).
