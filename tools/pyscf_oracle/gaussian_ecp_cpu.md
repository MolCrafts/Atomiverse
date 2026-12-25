# Gaussian scalar ECP CPU qualification

The private `EcpIntegrals` workspace retains its local/type-1 and
nonlocal/type-2 energy integration and adds analytic spatial bra derivatives.
The derivative algorithm is transplanted from PySCF 2.15.1
`lib/gto/nr_ecp_deriv.c` (`_uncontract_bas`, `_deriv1_cart`, `_l_down`, `_l_up`).
Raised-shell primitive coefficients retain the original AO normalization;
weighting each primitive by `-2*alpha` before contraction absorbs the oracle's
s/p normalization ratios without normalizing a fictitious shifted orbital.
The local radial workspace includes the extra angular order for f derivatives.

Nuclear derivatives follow `grad/rhf.py` `get_hcore` / `hcore_generator`:
subtract spatial bra derivatives on owned AO rows, add the selected-center
`iprinv`, then add the ket transpose. Atom ownership is retained separately
from hot integral descriptors. The SCF gradient contracts this derivative with
the total density (alpha plus beta for UKS), using exactly the energy's
Cartesian-to-spherical transform; Pulay terms and valence ionic charges remain
in their existing owners. There are no finite-difference ECP matrix rebuilds.

## Offline reference

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /root/work/.x86_64/bin/python \
  tools/pyscf_oracle/pin_gaussian_ecp.py \
  --output tools/pyscf_oracle/gaussian_ecp_pins.json
```

The JSON records PySCF/libxc versions, source SHA256s, raw def2-TZVPPD and
def2-ECP parameters, Bohr geometry, separate local/nonlocal/total Cartesian and
spherical ECP matrices, `ipnuc`, center-selected `iprinv`, atom-resolved `dU/dR`,
and fixed-density contractions. Distorted CH3I uses converged RKS density
(17 alpha/17 beta); iodine uses UKS (13 alpha/12 beta). Both oracle KS controls
use `wb97m-v`, NLC disabled, level-3 grids, energy tolerance 1e-12 and gradient
SCF tolerance 1e-8. Dispersion is excluded from these ECP pins.

Cartesian pins carry the ratio of raw primitive-normalized engine coefficients
to PySCF's contracted-normalized `_env` coefficients, including the CINT s/p
common factors. The density uses the inverse ratio on each AO leg. Spherical
pins use PySCF's standard normalization and AO order. This distinction matters
for tight multi-primitive iodine contractions. Tests do not import PySCF.

The generated header contains all lower-triangle energy lanes, spatial and
nuclear derivative samples spanning every AO row, three axes and the largest
bra-derivative lanes, and complete fixed densities/contractions. The full
tensors remain in JSON for subsequent acceptance work.

## Scoped CPU checks

`tests/cpu/scf/test_ecp_gradient.cpp` uses its existing CMake registration;
no shared registration file was changed. The five named checks are:

- `EcpAnalytic.MethylIodideLocalNonlocalPins`
- `EcpAnalytic.OpenShellIodinePins`
- `EcpAnalytic.CoincidentAtomsHaveDistinctOwners`
- `EcpGradient.RhfEcpRunsSiblingsThrowSingleAtomZeroForce`
- `EcpGradient.PackRetainsEcpCenters`

The earlier all-five-pass claim was invalidated by scoped CTest verification:
CH3I exceeded the unchanged 10-second timeout (11.647 seconds in a direct
accuracy diagnostic). That first stop recorded timeout=1 and missing-harness=1;
a later CPU verify recorded the second missing-harness stop. Neither
diagnostic overrode the CTest failure. Both causes are resolved by the retained
cache repair and the complete-call harness below; their historical counts
remain 1 and 2.

The CPU follow-up shares an evaluated bra-derivative workspace between pin
inspection and nuclear assembly. Following `ECPtype2_cart`'s block angular
factorization, private block scratch retains each Cartesian expansion,
center-direction harmonic and component projector table. Raising/lowering
component mappings are prepared before ket contraction. The radial rule,
primitive normalization, numerical gates and CTest timeout are unchanged.
Returned derivative tensors own their storage; the ownership unit checks that
consumer mutation cannot alter subsequent nuclear assembly.

The retained primitive follow-up reproduced every parsed pin scalar exactly and
left the generated header unchanged. Its Release `atomiverse` / `atv_tests` build passed on 2026-11-20 after merging
`loop/dft` be3a6a20c. All five scoped CTest cases passed with the unchanged
10-second per-test limit: CH3I 6.98 s, open-shell iodine 0.13 s, ownership
0.02 s, single-atom gradient 0.22 s and retained centers 0.02 s. These are
unit-gate runtimes, not matched-engine performance measurements. Log:
`/root/data/dft-loop/gaussian-ecp-cpu-scoped-ctest.log`.
Historical numerical diagnostics reported:
Maximum checked energy error is 1.231e-11 Ha; maximum checked derivative-lane
error is 5.752e-9 Ha/Bohr across both representations and all channel parts.
Complete fixed-density contractions also pass their original tolerance.

Energy matrix tolerance is 1e-8 Ha; derivative lanes and complete
fixed-density contractions use 3e-6 Ha/Bohr. Translational cancellation is
checked without projection at 1e-12. Coincident-coordinate ownership checks
cover both the production basis builder and the analytic assembly.

These five units qualify CPU ECP primitives and gradient assembly. Complete
public SCF/force comparisons and timing run outside CTest; see the follow-up
below. No complete native SCF solve or timing runs in these units.

Reproduce the scoped checks after the authorized CPU configuration:

```sh
cmake --build /root/data/dft-loop/build/gaussian-ecp-cpu --target atomiverse atv_tests -j 24
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /root/data/dft-loop/build/gaussian-ecp-cpu/tests/atv_tests \
  --gtest_filter='EcpAnalytic.MethylIodideLocalNonlocalPins:EcpAnalytic.OpenShellIodinePins:EcpAnalytic.CoincidentAtomsHaveDistinctOwners:EcpGradient.RhfEcpRunsSiblingsThrowSingleAtomZeroForce:EcpGradient.PackRetainsEcpCenters'
```

The item build tree is deleted after validation; configure it again before
replaying the command. Logs and gtest XML from this run are retained outside
the repository under `/root/data/dft-loop/gaussian-ecp-cpu-*`.

The anchored CTest command for this CPU follow-up was:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ctest \
  --test-dir /root/data/dft-loop/build/gaussian-ecp-cpu --output-on-failure \
  -R '^(EcpAnalytic\.(MethylIodideLocalNonlocalPins|OpenShellIodinePins|CoincidentAtomsHaveDistinctOwners)|EcpGradient\.(RhfEcpRunsSiblingsThrowSingleAtomZeroForce|PackRetainsEcpCenters))$'
```

## CPU implementation follow-up (2026-11-20)

Current `loop/dft` 6178f4252 was merged into the retained worktree as e9f6299ab,
preserving the landed D3 Potential behavior and the ECP implementation. The
merge Release build of `atomiverse`, `atv_tests`, `bench_wb97m_gradient` and all
five scoped units passed (CH3I 6.28 s; 8.11 s total). No timeout was changed.
The ownership unit now also checks invalid ECP owners and separately selected
potentials at coincident centers with distinct nuclear owners.

The offline generator retains the original primitive-density controls. It adds
full analytic grid-response gradient pins and explicit matched public grid/SCF
settings, plus molecular CH3I+ UKS (17/16 electrons) and a second C-I geometry.
The public atomic iodine pin uses a PySCF D2h preparation to select an
axis-aligned p hole, followed by an unconstrained C1 SCF. Both timing engines
receive the identical final offline C1 density. The native method retains its
unconstrained C1 solver and the original tolerances; this does not qualify
arbitrary atomic MINAO or rotated-hole starts. Primitive-density generation
keeps the original default-grid/MINAO settings and header unchanged.

Four failed convergence diagnostics remain recorded: explicit-grid PySCF
MINAO, two native arbitrary-hole density replays, and tighter PySCF Newton
refinement (orbital-gradient plateau about 3.16e-8). The axis preparation is a
different seed algorithm that resolves this selected fixture, not a general
solver repair. Any broader atomic-start follow-up has convergence stops=4,
ranks after every other open gap, and requires a different algorithm/research
plan rather than repeated DIIS/Newton/tolerance changes.

KS gradients and the geometry-only D3(BJ) correction are pinned independently.
Molecular D3 energies/gradients are checked against PySCF/simple-dftd3 and the
original Grimme executable. The original program produces no one-atom gradient
file, so that atomic datum is explicitly energy-only; no missing gradient is
invented. Atomic D3 gradients are supplied by the PySCF oracle only.

The missing harness is implemented through ECP modes in the existing registered
benchmark and `benchmarks/perf/scf/run_gaussian_ecp.py`, without shared CMake
changes. Both Frame run overloads, full const purity, energy/force overwrite,
force sign and units, reuse, changed geometry and repeated nested KS+D3 calls
are checked outside CTest. The original water RKS/UKS driver still passes:
maximum full-gradient errors 3.123e-10 / 9.722e-9 Ha/Bohr.

[Exact complete-call boundaries, command and timing evidence](../../benchmarks/perf/scf/gaussian-ecp.md).
The matched eight-thread replay meets the <=10x CPU timing bound on every
control (largest native/PySCF warm ratio 4.02569). Independent CPU verification,
CUDA and production SPICE-wide acceptance are separate stages; these iodine
controls establish no production or device performance claim.

The final Release build of `atomiverse`, `atv_tests` and
`bench_wb97m_gradient` passed. All five exact scoped CTest cases passed with
unchanged limits (CH3I 6.11 s; 8.00 s total). The primitive header is byte-for-byte
unchanged by the extended oracle generation. Full spherical tensor acceptance
now checks every matrix/derivative lane: maxima 1.2303e-11 Ha and
1.3498e-8 Ha/Bohr, below 1e-8 / 3e-6 gates. These full-tensor errors cover more
lanes than the retained sampled derivative header.

The complete public follow-up passed 23 energy/full-gradient checks, including
nonzero-force molecular UKS and changed/reverted geometry, plus both run
overloads, const purity, overwrite, result units/sign and repeated nested
KS+D3. Maximum errors are 1.08571e-11 Ha and 1.65944e-8 Ha/Bohr, below
1e-6 / 1e-5 gates. Molecular D3 dual-oracle maxima are 3.2791e-9 Ha and
1.2012e-10 Ha/Bohr. The independent PySCF timing worker also passed every
accuracy gate. The final report retains cold/three-warm times, all SCF
iterations, settings, hashes and process high-water RSS; see the linked
complete-call record. No CUDA job or SPICE production replay was run.

## Simplification recheck (2026-11-20)

The cleanup is restricted to this item's diff against `loop/dft`. ECP block
scratch now initializes in one place, and ket-independent raised/lowered
component maps are built once per bra block. The harness shares timing output
and input parsing, drops an unused primitive-density payload and unused return
values, inlines single-use settings, and removes redundant diagnostics. The
unrelated water fixture generalization is removed. Public CPU/CUDA method
shape, original coefficients, offline pins and numerical gates are preserved.

The requested CPU configure/build sequence was rerun. Its initial default
configuration reproduced the known missing `bench_wb97m_gradient` target;
reconfiguration with the existing `ATV_BUILD_BENCHMARKS=ON` option and the
24-job build of `atomiverse atv_tests bench_wb97m_gradient` passed. Exactly the
five specified CTest cases passed in 7.94 s (CH3I 6.12 s, unchanged 10 s limit).
The unbound eight-thread replay with three warm repetitions and
`--enforce-speed-gate` passed every native/PySCF accuracy check and all five
speed comparisons; the largest native/PySCF warm ratio was 3.713759, below 10.
Full spherical matrix/derivative maxima remain 1.230293910029086e-11 Ha /
1.349740949726269e-8 Ha/Bohr. `md5sum -c SPICE-2.0.1.hdf5.md5` returned OK.
This checksum does not qualify production SPICE observables.

Retained evidence under `/root/data/dft-loop/`:
`gaussian-ecp-cpu-verify-build.log`, `gaussian-ecp-cpu-verify-ctest.xml`,
`gaussian-ecp-cpu-verify-gtest/`, and
`gaussian-ecp-cpu-verify-timing-8.{json,log}`. The timing JSON contains all
cold/warm times, iterations, errors, process RSS and binary/fixture hashes;
the fixture SHA256 is unchanged. The build tree was removed after validation.
No new blocker or stop was added; prior convergence boundaries remain scoped
as above. CUDA calls=0; device qualification remains separate.
