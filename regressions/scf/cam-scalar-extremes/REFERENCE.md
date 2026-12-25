# CAM-B3LYP at a vacant or dilute spin channel

## External reference

PySCF 2.15.1 with LibXC 7.2.2, functional 433, returned
`rsh_coeff("CAM-B3LYP") = (0.33, 0.65, -0.46)`. The input deck and
pin generator are [pin_cam_xc.py](../../../tools/pyscf_oracle/pin_cam_xc.py).
Run from the repository root with these versions.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B tools/pyscf_oracle/pin_cam_xc.py \
  --out cam-libxc.json --header cam_extremes.h
cmp cam_extremes.h tests/cpu/xc/oracle/cam_extremes.h
```

The printed result was `pinned 108 points, 30 ITYH spin samples; PySCF 2.15.1 libxc 7.2.2`.
The [frozen output](../../../tests/cpu/xc/oracle/cam_extremes.h) records every
FP64 input and six-channel result in order for full semilocal CAM, B88,
ITYH at ω = 0.33 Bohr⁻¹, VWN5 and LYP. The first 15 rows retain the original
Cartesian gradients. The remaining rows include adjacent representable
densities around records 7–9, the smallest positive double, a dilute
empty-spin case, and minority densities around 1e-15, 1e-14, 5e-13 and
a minority/majority ratio of 1e-6. Both spin orders and zero and scaled
minority gradients are represented.

PySCF `dft/libxc.py::eval_xc` passes a (2,4,N) array through
`lib/dft/libxc_itrf.c::LIBXC_eval_xc`. The three invariants are Cartesian
dot products aa, ab, bb. Only exc is multiplied by the original total
density. The output order is energy density (Ha/Bohr³), two density
derivatives (Ha) and three gradient-invariant derivatives (Ha Bohr⁵).
The ab derivative has no extra factor of two. PySCF 2.15.1 / LibXC 7.2.2
printed these full CAM vectors (zero-based indices).

```text
7  -0.19422843385332375 -0.6660583687688247 -0.2554460080950475  -0.008970206216691144 0.01553525351739782 0.011651440138048414
8  -0.19422843385332375 -0.25544600809504747 -0.6660583687688247 0.011651440138048414 0.01553525351739782 -0.008970206216691144
9  -0.2635422260838245 -0.7241772587511849 -0.26410437852663643 -0.006914036511914607 0.011236400091963143 -1829257.7833829562
```

## Version comparison and gate

The [historical header](../../../tests/cpu/xc/oracle/cam_b3lyp_pins.h)
does not identify its library build. Its 12 accepted CAM and 30 ITYH
checks remain independent. All 15 inputs match. Five historical diagnostic
channels differ from 7.2.2 beyond the gate. Records 7 and 8 had vacant-spin
potential −0.25544601202507305 and diagonal gradient derivative
0.011643167661523372. Record 9 had ββ derivative −1829257.783492076.
The separate [LYP 7.0.0 qualification](../../../tests/cpu/xc/oracle/README.md)
remains unchanged.

Compare every finite output from `ATV::cpu::xc::evaluate_xc` with
`XCType::CAMB3LYP` and the component kernels using
`libxc_parity_helpers.h`. The bound is 1e-12 times the maximum of both
magnitudes and one, replacing one by total density for energy density.
The negative control changes the LYP energy coefficient to 0.80 and
fails the energy assertion. The molecular checks in `benchmarks/scf/dft.py`
use level 3, energy and gradient convergence 1e-12 and 1e-8, and bounds
1e-8 Ha and 1e-6 Ha/Bohr per force component for RKS and UKS. The historical
nonstandard H₂ composition is a separate case.

## Evaluation

LibXC `src/hyb_gga_xc_cam_b3lyp.c` and `src/mix_func.c::xc_mix_func`
combine 0.35 B88, 0.46 ITYH, 0.19 VWN5 and 0.81 LYP. Fock terms stay
outside this local observable. The native point evaluation takes constant
space and work per point. Following the LibXC exchange channels, suppress
exchange at or below 1e-15 Bohr⁻³ and floor diagonal σ at 1e-40 Bohr⁻⁸.
Scale the summed exchange energy by physical density over the sum of
floored spin densities. Use direct 2ρs/ρ fractions in VWN5 and LYP.

For each occupied spin reuse B88 energy f and its derivatives in ITYH.
With a = ω√(−f/(18π))/ρs, the attenuated energy is f A(a).
For G = A + a A′/2, its density derivative is G fρ − f a A′/ρs and
its σ derivative is G fσ. At a ≥ 1.35 evaluate the attenuation polynomial
through a⁻¹⁸ and its derivative together. Computing G directly removes
the cancelling a⁻² terms. The extra term resolves the derivative near
the series boundary without changing the analytic limit.
