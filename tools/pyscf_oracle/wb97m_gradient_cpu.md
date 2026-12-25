# CPU omegaB97M analytic gradients

Scope: molecular H2O RKS and H2O+ UKS, spherical def2-TZVPPD,
PySCF level-3 matched grids, NLC disabled, dispersion-free analytic gradients.
No translation projection. CUDA and matched-setting SPICE-conformer acceptance
are separate requirements; the SPICE-2.0.1 HDF5 checksum verified on this host.

The implementation transplants PySCF 2.15.1 `grad/rks.py`
`get_vxc_full_response` (MGGA), `_tau_grad_dot_`, `_gga_grad_sum_` and
`grad/uks.py`'s independent spin contractions. The pinned sources' SHA256
hashes are in `pins/wb97m_gradient.json`. Source copyright: The PySCF Developers
2014–2019, Apache-2.0. Existing derivative core/Pulay/J/K assembly follows
`grad/rhf.py` and `grad/uhf.py`. Full exchange uses 0.15 K + 0.85 erf(K),
omega=0.3 Bohr^-1. The spherical density dual remains C2S P C2S^T.

AO-gradient products are computed by blocked GEMM. Tau retains its 1/2
factor; differentiating its two symmetric AO factors cancels that half.
AO Hessian contractions enter with opposite signs for moving basis centers
and moving parent-grid coordinates. The signed energy-density Becke-weight
response is unchanged. AO/density/Hessian workspace uses blocks of at most
256 points, independent of the complete grid size.

The offline generator records per-spin densities, total gradients, negative
forces, separate core, Coulomb, full/erf exchange, Pulay, XC/full-response and nuclear derivatives, a separate
WB97M D3(BJ) correction (ATM=false), and independent central **energy**
differences at 0.001 and 0.0005 Bohr. Maximum analytic/FD discrepancies:

| Case | h=0.001 | h=0.0005 |
| --- | ---: | ---: |
| water | 1.31535548e-07 | 3.24645741e-08 |
| water-cation | 1.28129543e-07 | 3.13109902e-08 |

Units are Hartree/Bohr. The approximately fourfold error decrease is consistent
with central-difference truncation. Tests never invoke PySCF.

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 /root/work/.x86_64/bin/python \
  tools/pyscf_oracle/pin_wb97m_gradient.py --systems water,water-cation \
  --basis def2-tzvppd --xc wb97m-v --nlc 0 --grid-level 3 --grid-response \
  --output tools/pyscf_oracle/pins/wb97m_gradient.json
```

The two `Wb97mGradient` units each evaluate a single fixed-density XC derivative
with all moving-grid terms, against the offline XC contribution. They do not
run SCF. Complete public solves, Frame publication, both run overloads, force
reuse, force sign and raw translation balance live only in
`benchmarks/perf/scf/bench_wb97m_gradient.cpp`. Its separate D3BJ check uses
s6=1, s8=0.3908, a1=0.5660, a2=3.1280 through the D3BJ constructor. The
method's former PBE-default `d3bj` flag has been removed; the correction now
composes as a separate Potential. See [D3(BJ) qualification](wb97m_d3bj_cpu.md).

Reproduce native validation and complete-call timings:

```sh
export ATV_MOLPY_PATH=/mdata/lijichen/dft-loop/molpy
cmake -S . -B /root/data/dft-loop/build/wb97m-gradient-cpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DATV_BUILD_TESTS=ON -DATV_BUILD_HF=ON \
  -DATV_BUILD_CUDA=OFF -DATV_BUILD_PW=OFF -DATV_BUILD_GPW=OFF \
  -DBLA_VENDOR=OpenBLAS -DATV_BUILD_BENCHMARKS=ON
cmake --build /root/data/dft-loop/build/wb97m-gradient-cpu \
  --target atomiverse atv_tests bench_wb97m_gradient -j 16
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /root/data/dft-loop/build/wb97m-gradient-cpu/tests/atv_tests \
  --gtest_filter=Wb97mGradient.RestrictedFullGridResponse:Wb97mGradient.UnrestrictedFullGridResponse:Wb97mXc.HybridWeightsAndUnsupportedEntries
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 /root/work/.x86_64/bin/python \
  benchmarks/perf/scf/run_wb97m_gradient.py \
  /root/data/dft-loop/build/wb97m-gradient-cpu/bin/bench_wb97m_gradient \
  --time-pyscf
```

Each timing starts with a fresh method and includes complete SCF, native grid
setup and analytic gradient. Cold then best of three process-warm trials;
no converged density is reused in timed calls. Geometry input and molecule
construction are outside both boundaries. Native accepted-state reuse checks
and separate D3BJ evaluation are outside timing. PySCF timings are optional
benchmark operations, never tests. Native and PySCF iteration policies differ.

The final scoped Release build of `atomiverse`, `atv_tests` and
`bench_wb97m_gradient` passed. All three exact scoped units passed; maximum
XC gradient errors were 1.45e-15 Ha/Bohr (RKS) and 3.67e-15 Ha/Bohr (UKS),
against the 3e-6 gate. The seven oracle gradient contributions sum to the total to within
1.1e-14 Ha/Bohr.

The public acceptance driver passed every full-gradient component at 3e-6
Ha/Bohr: maximum errors 3.12409154048e-10 (RKS) and 9.72225845707e-9 (UKS).
It also passed convergence, energy pins at 1e-6 Ha, returned/Frame energy
agreement, force publication in eV/Angstrom, both run overloads, repeat forces
on the accepted state, and raw translation balance at 1e-9 Ha/Bohr.
The separate WB97M D3BJ checks passed at 1e-10 Ha for energy and 1e-8
Ha/Bohr for every gradient component. This does not change the meaning of
the existing PBE-default method dispersion flags.

CPU/PySCF timing records and boundaries live in
`benchmarks/perf/scf/wb97m-gradient.md`. Raw final build logs, scoped unit XML,
oracle generation and acceptance output are retained under
`/root/data/dft-loop/wb97m-gradient-cpu-*`. CUDA calls: zero; the CUDA gradient
follow-up remains owed, including its device speed gate. SPICE-conformer
acceptance and SCF moments are not qualified by this item.
