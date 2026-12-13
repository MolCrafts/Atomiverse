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
