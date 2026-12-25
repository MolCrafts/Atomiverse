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
its σ derivative is G fσ. At a ≥ 1 evaluate the attenuation polynomial
through a⁻²² and its derivative together. Computing G directly removes
the cancelling a⁻² terms. At a = 1.3334 the FP64 device
closed form missed the standalone σ derivative by 5.90e-12. Starting
the series at one avoids this subtraction. For q = a⁻² ≤ 1, the first
omitted term bounds the alternating remainder in G by 6.02e-19 q¹².

## Device evaluation

Pass the same five input columns as device spans to
`ATV::cuda::xc::xc_cam_grid` with six caller-owned output spans. The gate
above applies to every output against both the scalar CPU path and the
108 LibXC records. One thread evaluates one point in constant space,
so work is linear in the number of points. No reduction is required.

Device FP64 has no extended precision from `long double`. Below the
series switch, with u = a² and m = expm1(−1/(4u)), combine the CPU
expressions for A and its derivative before evaluating

    G = 1 − 4a√π erf(1/(2a)) + (8/3)u [3 + (12u − 3)m].

Use a A′ = 2(G − A). The unit sweep brackets a = 1 and 1.35 at zero gradient.

For LYP, let n be the sum of floored densities, x = 2ρα/n, y = 2ρβ/n.
In the CPU Miehlich expression, the product of each spin's inverse
density power and its fraction power reduces to (2/n)^(8/3). If the
fraction is clamped to X, retain the multiplier (X/x)^(8/3).
Collect the resulting coefficients of σ before differentiation. With
ε the weighted per-electron correlation and S the derivative along
(dx,dy) = (1,−1), the two potentials are ε + ∂ε/∂ln n + y S and
ε + ∂ε/∂ln n − x S. This avoids differentiating large reciprocal
powers separately in the dilute channel. Only the energy uses the
physical density in place of n as its final multiplier.

## Standalone spin exchange

The same frozen header records all 30 one-spin triples from PySCF 2.15.1
and LibXC 7.2.2 in `cam_extremes::spins`. For each spin of the first 15
rows, evaluate unpolarized GGA_X_ITYH at (2ρs, 2∇ρs). Spin scaling gives
energy density ρs exc, vrho and twice vsigma. This avoids extracting a
minority spin by subtraction. Use ρs for the energy scale in the 1e-12
gate, including zero for a vacant spin. The device comparison isolates
ITYH by setting (α, β, μ) = (0, 1, 0.33) in the fused exchange expression.

## Verification results

All 648 CAM channels and 90 standalone ITYH channels passed the gate.
The maxima below divide the absolute difference by the scale defined
above and round up. They cover the frozen CAM matrix.

| Comparison | Energy density | vrho α | vrho β | vsigma αα | vsigma αβ | vsigma ββ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU vs LibXC | 7.23e-16 | 9.49e-15 | 3.79e-15 | 3.61e-15 | 1.10e-15 | 3.80e-15 |
| CUDA vs LibXC | 7.23e-16 | 1.12e-14 | 1.07e-14 | 1.17e-15 | 8.73e-16 | 1.17e-15 |
| CUDA vs CPU | 2.78e-16 | 1.69e-15 | 6.82e-15 | 3.00e-15 | 6.46e-16 | 3.04e-15 |

Both CUDA tests passed in double, mixed and single builds, using FP64
scalar arithmetic throughout. The grid test also covers 302 points
around the two switches, including vacuum. In separate CPU builds,
changing the LYP energy coefficient to 0.80 failed the energy check and
multiplying the ITYH σ derivative by 1.01 failed the standalone vsigma check.

All 14 public CPU CAM workloads in the RKS and UKS benchmark matrices
passed against PySCF 2.15.1. Maximum absolute differences were 1.52e-11 Ha
and 3.59e-10 Ha/Bohr. The CUDA comparison covers local XC only.
