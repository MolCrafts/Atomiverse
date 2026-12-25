# Norm-conserving MP1 free energy, ionic forces and stress

`qe_pins.jsonl` contains only printed Quantum ESPRESSO 7.6 `pw.x` results
from Tack `c-5ccb68d7-cc6` (run `f05b50b72b444d37975e9764ee191387`).
All 20 QE processes converged and printed `JOB DONE.`; the separate native
build in that job failed while installing cxxbridge. Each row records the
SHA-256 of the input, potential and complete `qe.out` and the engine banner.
The job image digest is `sha256:b8608178b8f0332f7e8284db0bc499031d0c14758fceeedce18873dbb1eeb020`.

| System | Potential | WFC/density Ry | FFT | Bands per spin | MP width Ry | QE threshold Ry | Mixing / steps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Si₂ RKS | Si GTH-PBE-q4 | 12/48 | 40³ | 6 | .02 | 1e-11 | .2 / 200 |
| skew H₃ UKS | H GTH-PBE-q1 | 6/24 | 72³ | 5 | .04 except PBEsol Γ .03 | 1e-12 | .35 / 250 |

The geometry and GTH records are from the sibling `pbe-family` cases.
LSDA means `SLA+VWN+NOGX+NOGC`; the other decks use PBE, PBEsol, revPBE
and RPBE. All use Davidson (`diago_thr_init=1e-12`), `nosym`, `noinv`,
and either actual Γ or eight explicit crystal points `{0, 1/2}³`, each
with weight 1/8. Each point maps to itself modulo a reciprocal vector under
time reversal. UKS starts at 1/3 per H, not a fixed magnetization; the two
channels share a chemical potential. The native density tolerance is 1e-9.
The Si pair has nonlocal projectors; H has none. The initial H₃ PBEsol Γ
.04-Ry trial (`c-e4815673-76d`) stopped in QE `electrons` with integrated
charge 2.99330310 rather than 3. It is not a pin. The separate H₃ LSDA
.04-Ry compressed −xx SCF failure remains open.

Run from the source copy in a fresh compute job (one directory per deck):

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for deck in regressions/pw/mp1-stress/*.in; do
  name=$(basename "$deck" .in)
  python3 tools/qe_oracle/inputs/pw-spin-smear-stress/capture.py \
    /usr/local/bin/pw.x --mp1-deck "$deck" --out "$JOB/$name" >> "$JOB/pins.jsonl"
done
```

Each invocation runs `pw.x -in case.in` with the named potential in its
own directory. Read `! total energy` (already includes the signed
`smearing contrib. (-TS)`), the ordered total `force =` rows before the
decomposition, and the first three columns of `total stress (Ry/bohr**3)`,
not kbar. Divide Ry and Ry/Bohr by two for Ha and Ha/Bohr. Multiply
Ry/Bohr³ by `13.605693122994 * 1.8897261245650618³` for eV/Å³. Compare
compression-positive xx, yy, zz, xy, xz, yz. Absolute limits are 1e-5 Ha,
1e-4 Ha/Bohr per force component and 2e-3 eV/Å³ per stress component.

`measure.cpp` is a standalone scientific driver linked to `atomiverse`, not
a CTest. Run `mp1_measure NAME combined` for every deck stem; capture stdout
as `$JOB/NAME.combined`. For `si2-rks-pbesol-full` and `h3-uks-pbe-gamma`
also run `stress`, `rotate`, `fd` and `mpirun -np 2 mp1_measure NAME mpi`,
using the corresponding suffixes. Rotation cycles Cartesian axes of both
cell and atoms. The FD control checks integer shells and FFT dimensions,
then uses twelve fresh SCFs at ±1e-5 (Si₂) or ±1e-7 (H₃) with fixed
fractional positions and reduced k, dividing symmetric shear by two. The
H₃ density shell gains ±(1,−4,−4) in five samples at 1e-5 and one at
1e-6. Neither step qualifies; all twelve retain 851 modes at 1e-7
(Tack `c-09a3abd4-51f`).
Run `python3 benchmarks/periodic/mp1_stress.py "$JOB" --pins "$JOB/pins.jsonl"`.

For a second backend, add `--cuda-logs DIR` with the same filenames in a
separate directory, excluding the CPU-only `.mpi` controls. A driver must
emit its single `MP1` row only after convergence and charge checks. Each row
contains free energy (Ha), signed entropy energy (Ry), magnetization,
six stresses (eV/Å³) and, except for `stress` and `fd`, three forces per
atom (Ha/Bohr) in deck order. The checker rejects nonfinite, duplicate or
wrong-length rows. In the JSON output `qe` and `serial` refer to the live
pin and CPU combined result respectively. CUDA controls also compare with
`cuda_combined`. Rotation applies to each reference before comparison.

## Acceptance record

The 2026-12-13 recheck used fresh QE 7.6 output from Tack `c-46800910-6e0`
(`mp1-requal-cpu-live`, run `e6de03d5aae44569878f74b48dc3cd27`). All 20
captures completed before that job failed to install the locked cxxbridge
dependency. Tack `c-b54a43f8-221` (`mp1-requal-cpu-final`, run
`1a08dd70c79b47159f623357629657e3`) installed `cxxbridge-cmd` 1.0.205
offline from the vendor directory without `--locked`, verified the raw
hashes and parsed observables, then passed 37 CTests, 11 Python units and
all 28 CPU records. Both MPI2 and both twelve-SCF deformation controls
were regenerated. Maximum absolute combined errors were 1.540e-6 Ha,
1.902e-5 Ha/Bohr and 3.633e-5 eV/Å³.

Job-only counters recorded one final sweep, one assembly and no numerical
stress calls per combined and stress-only request. The two modes agreed
on final solve counts and auxiliary occupations:

| Case | Solves | Minimum | Maximum | Absolute charge residual (e) |
| --- | ---: | ---: | ---: | ---: |
| H₃ PBE full | 16 | −0.030709 | 1.033977 | 4.20e-11 |
| Si₂ PBEsol full | 8 | −0.026862 | 2.070727 | 1.49e-11 |
| H₃ PBE Γ | 2 | −0.004877 | 1.005833 | 4.45e-16 |

Tack `c-4f759c7c-23b` (`pw-analytic-stress-cpu-mp-stable`) passed 39 scoped
CTest units, all 20 live combined comparisons, the Si₂ PBEsol full-mesh
and H₃ PBE Γ controls, and a Si₂ PBE QE mesh with the signs of the reduced
k coordinates reversed. The largest absolute errors against QE were
1.540e-6 Ha, 1.902e-5 Ha/Bohr and 3.633e-5 eV/Å³. The native density FFTs
were 28³ and 16×14×14 respectively, distinct from the finer QE grids above.
The Si₂ FD and both MPI2 logs came from `c-7970aa0e-dd6`, whose separate
combined driver had failed before solving. The corrected H₃ FD is from the
stable job. Both FD logs contain 12 converged samples. Maximum discrepancies
from serial across the controls were 1.07e-14 Ha, 4.44e-13 Ha/Bohr and
2.72e-8 eV/Å³. On full-mesh H₃ PBE, gcov reported one SCF, one final sweep,
16 local band solves, one assembly and zero numerical stress calls for
each request shape. No coverage instrumentation is in the product.

The image lacks Pydantic. After separating parser imports from schema
construction, `c-48cd7141-9ec` (`pw-analytic-stress-cpu-mp-parser`) passed
both pytest units, cross-checked the adapter against every raw QE capture,
and replayed all 28 measurements against the archived pins.

## Algorithm provenance (QEF/q-e, tag qe-7.6)

- `PW/src/weights.f90:weights/weights_only` routes the shared-charge
  calculation through `PW/src/gweights.f90:gweights/gweights_only`.
  `PW/src/stress.f90:stress` collects the kinetic and projector terms
  alongside local, Hartree, XC and Ewald terms once per reference cell.
- `Modules/wgauss.f90:wgauss`, `w1gauss.f90:w1gauss`,
  `w0gauss.f90:w0gauss/w2gauss`, `PW/src/efermig.f90:efermig`,
  `bisection_find_efermi`, `newton_minimization`, `PW/src/sumkg.f90:sumkg*`
  and `PW/src/gweights.f90:gweights_only`: Gaussian seed, signed Hermite
  occupations and generalized entropy. Atomiverse reverses the reduced
  energy and entropy signs and retains the stricter count check. Stock
  `PW/src/set_occupations.f90:set_occupations` selects MP1, not MP2/3.
- `PW/src/stres_knl.f90:stres_knl`, `PW/src/stres_us.f90:stres_us_k` and
  `Modules/becmod.f90:calbec`: use the full complex G+k basis even at Γ,
  without the packed `stres_us_gamma` multiplicity. For NC, Q=0. Compute
  B=β†Ψ and contract Ψ times the adjoint of the weighted D B once per atom.
  Reuse that matrix against the Cartesian radial/angular jets for all nine
  derivatives, then include projector normalization. No derivative of μ or
  standalone entropy pressure enters the stationary fixed-charge virial.
