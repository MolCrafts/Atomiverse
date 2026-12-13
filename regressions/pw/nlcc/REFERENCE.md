# Scalar NC nonlinear core correction: displaced Si₂

`reference.json` contains only quantities printed by `/usr/local/bin/pw.x`
(Quantum ESPRESSO 7.6) and unit conversions. Each deck has a same-stem
directory containing unedited `stdout.txt` and `stderr.txt`. SHA-256 hashes
cover the executable, capture script, decks, UPFs and both streams. The
Tack image digest is `sha256:b8608178b8f0332f7e8284db0bc499031d0c14758fceeedce18873dbb1eeb020`.

`Si.upf` is the unmodified Si member of [PseudoDojo scalar-relativistic
PBE standard 0.4](https://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard_upf.tgz),
SHA-256 `39822757f53f36e3bf3bfb779356152a8d3f21199c7db9dd5a931e5d18c45282`.
The embedded ONCVPSP 3.3.0 notice identifies the GNU GPL and credits
D. R. Hamann, Phys. Rev. B 88, 085117 (2013). The parser copies this as
`Si-on.upf` and constructs `Si-off.upf` only by removing `PP_NLCC` and
changing `core_correction` from T to F. Both codes read those same files.

The four Γ calculations share the skew cell and displaced positions in the
decks, 12/48 Ry cutoffs, PBE, eight valence electrons, mixing 0.25 and a
250-iteration limit. RKS uses seven bands and Fermi–Dirac width 0.02 Ry;
UKS fixes five up and three down electrons (five bands, multiplicity three).
QE uses `conv_thr=1d-12` Ry, no symmetry and a 48³ FFT; the native solver
uses its own padded XC quadrature and `tol=1e-9`. The energy is the final
`! total energy` including −TS, not the extrapolated zero-temperature energy.
Forces use the total Cartesian block, not a contribution. Stress uses the
first three columns of the Ry/Bohr³ tensor, compression positive, with no
factor of two for shear. The gate checks absolute errors of 1e-5 Ha,
1e-4 Ha/Bohr per force component and 2e-3 eV/Å³ per xx, yy, zz, xy, xz, yz.

## Qualification

Tack `c-5a11b943-653` ran the four decks and the CPU comparison together.
`results.json` is the job's JSON-lines record of all arrays, maxima, spin,
occupations, −TS and on-minus-off differences. The final orbital density's
zero mode times the volume was checked against the valence occupation sum
to 1e-8 electrons for both core-on cases. The force-sign unit failed with
the NLCC sign deliberately reversed, then passed after restoration.

| Case | Absolute energy error (Ha) | Max force error (Ha/Bohr) | Max stress error (eV/Å³) |
| --- | ---: | ---: | ---: |
| RKS off | 1.004e-7 | 1.866e-6 | 4.756e-7 |
| RKS on | 7.780e-7 | 3.916e-7 | 4.998e-7 |
| UKS off | 7.395e-8 | 1.334e-6 | 4.161e-5 |
| UKS on | 5.261e-7 | 7.198e-7 | 3.911e-5 |

Tack `c-2c7873cc-a00` repeated all four live QE captures and both native
comparisons in one A100 job. The CUDA results below also passed the same
componentwise limits against that job's CPU results. Times are single
process wall times in seconds, including startup and separate `forces` and
`stress` solves, not isolated kernel timings.

| Case | CUDA vs QE energy (Ha) | Max force (Ha/Bohr) | Max stress (eV/Å³) | CPU s | CUDA s |
| --- | ---: | ---: | ---: | ---: | ---: |
| RKS off | 1.051e-7 | 1.882e-6 | 4.521e-7 | 7.66 | 3.87 |
| RKS on | 7.760e-7 | 2.601e-7 | 5.383e-7 | 8.16 | 3.44 |
| UKS off | 7.528e-8 | 1.286e-6 | 4.159e-5 | 19.75 | 4.65 |
| UKS on | 5.250e-7 | 6.911e-7 | 3.911e-5 | 17.87 | 4.57 |

In Tack `c-8ddd8ff9-cdc`, deliberately omitting the core from device
packing failed `DeviceDensity.ExchangeCorrelationAugmentsOnlyXcWithCore`
on the effective potential. Restoring the implementation passed all five
selected XC tests.

## Reproduction in the isolated Tack source copy

With `JOB` pointing to the job directory, use the disconnected PW-only
Release configuration. The comparison executable is local to the scientific
job, not a CTest target. Before configuring the copy, append these two lines
to its root CMakeLists.txt:

```cmake
add_executable(nlcc_compare regressions/pw/nlcc/compare.cpp)
target_link_libraries(nlcc_compare PRIVATE atomiverse)
```

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 tools/qe_oracle/inputs/pw-nlcc/capture.py /usr/local/bin/pw.x --cases regressions/pw/nlcc --out "$JOB/qe-nlcc"
cmake --build build/autodev --target nlcc_compare atv_tests -j 12
python3 regressions/pw/nlcc/compare.py "$(find build/autodev -type f -name nlcc_compare)" "$JOB/qe-nlcc"
```

For the same-job comparison, also copy `compare.cpp` to
`build/autodev/compare.cu` in the isolated tree before configuring, enable
`ATV_BUILD_CUDA` with `CMAKE_CUDA_ARCHITECTURES=80`, and append:

```cmake
add_executable(nlcc_compare_cuda build/autodev/compare.cu)
target_compile_definitions(nlcc_compare_cuda PRIVATE NLCC_CUDA)
target_link_libraries(nlcc_compare_cuda PRIVATE atomiverse CUDA::cufft)
set_target_properties(nlcc_compare_cuda PROPERTIES CUDA_STANDARD 20)
```

Build `nlcc_compare_cuda`, `atv_tests_cuda` and
`test_cuda_planewave_internal_device_density`. Run CTest with
`-R 'DeviceDensity\.ExchangeCorrelation'`, then repeat `compare.py` with
the `nlcc_compare_cuda` executable and the same capture directory.

## Algorithm provenance

Ported from [QEF/q-e qe-7.6](https://gitlab.com/QEF/q-e/-/tree/9f93ddec427d2b9a45bb72d828c6d324f62fcabd),
commit `9f93ddec427d2b9a45bb72d828c6d324f62fcabd`, GNU GPL, Quantum ESPRESSO
Foundation and contributors:

- `upflib/read_upf_new.f90:read_upf_new` and `Modules/read_pseudo.f90:readpp`:
  physical core samples, distinct from the radial valence charge, and odd
  Simpson integration prefix through the first node beyond 10 Bohr.
- `upflib/rhoc_mod.f90:init_tab_rhc, interp_rhc, interp_drhc, interp_tab,
  interp_dtab` and `PW/src/set_rhoc.f90:set_rhoc`: volume-normalized sinc
  table, 0.01 Bohr⁻¹ spacing, forward cubic value and physical derivative,
  density shells and species phases. Strain rebuilds the table and phases.
- `PW/src/v_of_rho.f90:v_xc` and `PW/src/gradcorr.f90:gradcorr`: augment
  only XC and gradients, splitting the core equally between spins. Potential
  double counting uses valence alone. There is no core-only subtraction.
- `PW/src/force_cc.f90:force_cc, add_nlcc_force`: average the final spin
  potentials and reuse atomic phases in the full-sphere force loop.
- `PW/src/stress.f90:stress`, `PW/src/stres_gradcorr.f90:stres_gradcorr` and
  `PW/src/stres_cc.f90:stres_cc`: the augmented point virial already includes
  the core diagonal, including G=0. Only the radial derivative tensor is
  added to it, using full-sphere unit weights and the final XC potential.

The CUDA transplant uses `DeviceDensity` for `v_xc` and `gradcorr`, with
one geometry upload of `set_rhoc` coefficients. `orbital_core_xc` evaluates
the final orbital density without replacing the SCF valence state.
`add_nlcc_force` reuses the local force kernel with the core form factor and
XC potential. `add_core_virial` contracts the same phase-weighted radial
derivative as the CPU for the radial part of `stres_cc`. Only the
FFT uses half-complex storage; neither contraction doubles conjugate pairs.
