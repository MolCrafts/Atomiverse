# Polarized PBE point and projected-field references

## Replay

Use a double-precision LibXC 7.2.2 installation. From the repository root,
with the LibXC headers and library on the compiler search path, run

```sh
D=regressions/scf/xc_spin_domain
cc -std=c11 -O2 tools/libxc_oracle/pin_spin_pbe.c -lxc -lm -o "$B/pin"
"$B/pin" < "$D/points.tsv" > "$B/libxc.jsonl"
diff "$D/libxc.jsonl" "$B/libxc.jsonl"
```

The public Python endpoint tests also use three zero-gradient points.
Replay them with the same pin executable.

```sh
printf 'dilute 0 6e-7 0 0 0\npolarized 2.4 0 0 0 0\nspin 0.5 0 0 0 0\n' | "$B/pin"
```

For `dilute`, LibXC 7.2.2 prints beta-beta sigma partials
-664196.95724638703 (101) and 664197.88870807656 (130).
Their sum is 0.9314616895280778. For `polarized`, the corresponding
beta potentials are 0 and -0.34587348295137899 Ha. At `spin` they are
0 and -0.28238133842994895 Ha.

Here `B` is a disposable build directory. The archived C++ probe is an
opt-in CMake target outside CTest. In a configured CPU environment run

```sh
cmake -S . -B "$B" -DATV_BUILD_PW=ON -DATV_BUILD_GPW=ON \
  -DCMAKE_PROJECT_Atomiverse_INCLUDE="$PWD/$D/probe.cmake"
cmake --build "$B" --target spin_probe
"$B/spin_probe" < "$D/points.tsv" > "$B/cpu.tsv"
python3 "$D/compare.py" < "$B/cpu.tsv"
"$B/spin_probe" native < "$D/points.tsv" | python3 "$D/compare.py" native
```

The comparison exits nonzero for any failed point or field. Absolute
or relative tolerance is 1e-12 per component with exact structural zeros.
The default probe checks the analytic total from public
`cpu::xc::evaluate_xc` and the exchange tuple separately. The native replay
requires the historical 38 disagreements plus the six dense cases in each mode, with both
field checks and the raw slope retained. In a CUDA build with the same
project include, build `spin_cuda` and pipe its output for the same deck to
`compare.py`. It evaluates exact Gram triples on device and contracts the
production grid flux against the cosine derivative for the projected fields.
The raw diagnostic always uses the native CPU evaluator. Pass a grid side
length to `spin_cuda` instead for alternating FP64 CPU and device timings.
For example, `"$B/spin_cuda" 256` generates the grid on device and gives
the CPU the same inputs. Each trial restores the eight input arrays because
the kernel overwrites the gradients. `resident_s` measures the grid kernel
with CUDA events. `total_s` includes the input transfer and retrieval of
all nine outputs. The point replay uses five contiguous input channels and
writes six channels each for total and exchange in one pass over the grid.

Subtracting two rounded totals to recover correlation
can lose the entire correlation sigma derivative near the exchange cutoff.

## Physical point deck

Each row is a label followed by a, b (bohr^-3) and the three gradient
Gram entries aa, ab, bb (bohr^-8). These matrices are positive semidefinite.
The signed fields below are projected before pinning. Each JSON line
contains one functional's epsilon (Ha), va and vb (Ha), then saa, sab,
sbb (Ha bohr^5). Add the channels from 101 and 130. Multiply only the
summed epsilon by the original a+b to obtain energy per volume.

LibXC 7.2.2 sources are `src/gga.c` (xc_gga_exc_vxc, xc_gga_new),
`src/functionals.c` (xc_func_set_dens_threshold) and the polarized
`work_gga_vxc_pol` implementations under `src/maple2c/gga_exc/` in
`gga_x_pbe.c` and `gga_c_pbe.c`. The wrapper screens and sanitizes inputs.
The analytic derivatives apply at the sanitized arguments and omit the
wrapper Jacobian. For each ID the default readbacks were density 1e-15,
sigma 1.0000000000000027e-20 and zeta 2.2204460492503131e-16. Setting
density to 1e-15 explicitly produced identical readbacks and outputs.
The historical 7.0.0 experiment used a different release.

The below/at/above triples use adjacent binary64 values of the named
threshold. They cover spin and total 1e-15, exchange 5e-13, total 1e-12,
GPW floor 10000 epsilon and sum 1e-10, sigma and its square. For the
fraction probes use b=16 times the fraction and a=32-b. The native
guard instead uses a=1+z, b=1-z around z=1-1e-14. Rounding the densities
can coalesce adjacent values of the derived polarization. Parallel and
antiparallel gradients saturate the Gram bound.

At zero gradient and majority density 5.83, LibXC gives minority potentials
of -0.38412595550098455 Ha (empty beta) and -0.38412595549370865 Ha
(empty alpha). The analytic policy retains the product rule even when the
gradient denominator rounds to one. The two large spin terms cancel with
slightly different rounding in the two spin orders. A one-ulp error in
the spin interpolation or PW92 logarithm can change the minority potential
by more than 1e-12 Ha. The device evaluator follows the glibc 2.39
`s_log1p.c` reduction of 1+x to a power of two times a near-unit mantissa,
keeping the addition residual. For the PBE factor 1−exp(y) it uses the
`s_expm1.c` reduced exponential before subtraction for binary exponents
of −2 or less, until saturation. Both operations take constant work per
grid point and leave the native evaluator unchanged.

At majority density 1.705 and majority squared gradient 0.01, with the
other inputs zero, LibXC 7.2.2 gives a minority potential of
0.43948179790358077 Ha in both spin orders. The analytic policy forms
the reduced gradient from the density-scaled Gram sum. It differentiates
the denominator with respect to the reduced gradient and the PBE
coefficient separately, as in `tp2_dev_k` and `pbe_H_g_dev_k`. Combining
these terms before rounding shifts the potential by 1.82e-12 Ha.

At densities 8.48 and 1e-14 with majority squared gradient 0.01 and
other gradients zero, the minority potential is -0.38629207991676245 Ha
and -0.38629207991312448 Ha after spin interchange. The majority derivative
uses the same log1p argument as the interpolation in LibXC `f_zeta_dev`.
Its algebraic cube-root form loses precision in the final cancellation.

With Native, both experiments disagree at 44 of 56 points. The ordinary pair and
its spin swap pass. At a=0.2, b=0, zero gradients, LibXC 7.2.2 correlation
gives vb=-0.24797588864295025 Ha. With aa=0.02 it gives
118.17896142791409 Ha. Exchange vb is zero in both cases. The native
minority potential fails in both cases and after spin interchange.
The minority diagonal sigma derivative also fails around exchange and
GPW floors. All three sigma channels fail near the native total and GPW
sum thresholds. The latter rows test the point evaluator before GPW
preparation. The archive keeps all failures.

## Caller maps and tangents

For a=0.2 and b=-0.01+0.004 cos(pi x), the projected minority is zero
throughout. At phases i pi/4 the raw gradient is g=0.004 d with
d=-pi sin(i pi/4). The three repeated periods of the padded mesh reduce
to eight equal weights. For each spin, work per volume along a constant
is the mean masked local potential. Along cos(pi x) it is the mean
of the masked potential times cosine plus q d. The local cosine
term cancels by half-period translation. The fluxes are qa=sab g and
qb=2 sbb g. This is the periodic adjoint identity for the derivative
of the raw Fourier field. It costs one sum over the quadrature points.

The LibXC 7.2.2 pins give mean energy density -0.11501276047541938,
constant work (-0.7603737016427308, 0) and cosine work
(0.0011332954053504699, 0.0011332954053504699). With b identically
zero the selected inactive-side constant tangent is zero, the occupied
tangent is -0.7603585972383311 and mean energy density is
-0.11501502830638743. These checks pass for the projected operator.
A sign-changing perturbation at b=0 has no claim to a two-sided derivative.

For the separate raw, flat branch -0.01 <= b <= 0, exchange is constant,
PW92 sees a fixed floored minority and H vanishes. Thus the literal
correlation energy is (a+b) epsilon_c and the slope is epsilon_c,
-0.030900389742268528 Ha from the flat LibXC 7.2.2 pin. The raw analytic
vb differs. This distinguishes the internal floor Jacobian even with
the external projection removed.

Below the native total cutoff the energy and tangent are zero. At equality
the active formula supplies the right branch. At the exchange cutoff the
minority exchange switches from zero to the active spin expression,
whose zero-gradient right tangent is -(4/3) Cx_spin b^(1/3).
GPW selects vacuum at equality to its sum cutoff, with zero left tangent.
None of these jumps defines a two-sided derivative. GPW keeps both prepared
potentials after flooring, even when the raw minority is negative. No
canonical spectrum is inferred from a grid or point check.

## Fixed-occupation H2

Run `cp2k.psmp -i tools/cp2k_oracle/inputs/xc_spin_domain_h2.inp` with
`CP2K_DATA_DIR` pointing to the distribution's data directory. CP2K
2026.2 on 2026-12-25 printed

```
 Number of electrons:                                                          2
 Number of electrons:                                                          0
  *** SCF run converged in    19 steps ***
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]             -0.857086624204301
```

With the same CMake include as above, enable HF, PW and GPW, then run
`cmake --build "$B" --target spin_spectrum && "$B/spin_spectrum"`.
Enable CUDA at configure time to include the device comparison.
The `tight` case uses the first two H sites in the periodic PBE-family H3
fixture and fixed occupations (2, 0). Both engines use DZV-GTH-PADE,
GTH-PBE-q1, a periodic 12 × 11 × 10 bohr cell, a single 80 Ry grid
(CP2K printed 36 × 32 × 30), grid local potentials and SCF threshold
1e-10. The probe also sets the SCF residual tolerance to 1e-10 Ha and
the Gaussian screening threshold to 1e-14 on both backends. The CP2K
input sets EPS_DEFAULT, EPS_PGF_ORB and EPS_PPNL to 1e-14. At the H3
fixture's original 1e-10 Gaussian threshold and default 1e-5 Ha residual
tolerance, one alpha and two beta levels exceeded the relative parity
limit even though both total energies passed. These settings changed
together, so the comparison does not isolate either source of error.
The energy tolerance is 5e-6 Ha from the sibling
`gpw/pbe-family/cp2k_uks_pins.h`. Each CUDA energy and all eight
canonical levels must also agree with the matching CPU values to 1e-9
relative. Trial zero warms the process. Each trial times only the public
`run(frame)` call on a newly built method.

The empty beta levels are a compatibility check for this input. CP2K
pins only the total energy. The recovered input below uses a different
geometry and potential.

Both public methods matched the CP2K 2026.2 energy within 1.2e-11 Ha.
CPU and CUDA agreed on all eight levels within 1e-12 relative. Separately,
swapping the two device dispatch branches in `xc_pbe.cu` made both
point comparisons fail for the empty minority. The prepared GPW spectrum
alone cannot detect this swap because both prepared spins can be positive.

## Recovered empty-beta spectrum

The `recovered` case follows commit `51f6c53ad`, files
`tools/diagnostics/gpw-driver/uks_pbe.cpp` (empty branch of `method`)
and `fixtures.h` (unshifted `geometry`, `kinds`, first cutoff and UKS
`configure`). Use the same cell, grid, basis and occupations as above,
with H at (5.45, 5.15, 4.4) and (6.55, 5.65, 4.8) bohr, GTH-PADE-q1
and PBE XC. Keep the original residual tolerance of 1e-9 Ha.
Set Gaussian screening to 1e-14 for both inputs, as in the tight case.
With the original screening of 1e-10, both energies matched CP2K but
alpha[1] and beta[0] differed by 9.2e-9 and 1.4e-9 relative between
backends. The archived probe runs both cases. The energy and
inter-backend limits above apply unchanged.

Run `cp2k.psmp -i tools/cp2k_oracle/inputs/xc_spin_domain_h2_recovered.inp`
with the same data directory. CP2K 2026.2 printed
`ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -0.743392808023015`
when EPS_DEFAULT, EPS_PGF_ORB and EPS_PPNL were all 1e-10. With the
archived 1e-14 settings CP2K 2026.2 printed

```
 Number of electrons:                                                          2
 Number of electrons:                                                          0
  *** SCF run converged in    18 steps ***
 ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]             -0.743392807980128
```

For provenance only, restore `method.eps_default = 1e-10` for the
recovered case and link the CPU probe with the object compiled from
`git show 51f6c53ad:src/cpu/gpw/internal/xc_grid_gga.cpp` before the
current static library. That grid evaluator passes raw spins into PBE.
It reproduces all four historical beta levels to the published rounding
precision (0.0005 Ha). Neither the shifted geometry nor the 100 Ry grid
reproduces the tuple. Commit `70d568fd9` added CP2K-style density
preparation, including the minority floor. With that preparation the
same geometry gives beta levels near [8.336, 9.962, 41.296, 45.005] Ha.
The old tuple identifies the input and operator only. CP2K independently
checks total energy, and the current CPU calculation defines the level
comparison for CUDA.

With screening at 1e-14, both energies agreed with CP2K 2026.2 within
5.7e-11 Ha and all eight levels agreed between CPU and CUDA within
4.1e-12 relative. Only the screening changed in this comparison.


## Analytic endpoint calculation

The shared point formula uses constant work and storage per point. For
$D=10^{-15}$ screen $a+b<D$, then use $A=\max(a,D)$ and $B=\max(b,D)$.
Floor the diagonal Gram entries at the squared sigma readback, bound
the mixed entry by their mean $m$ in magnitude and move a saturated bound
inward by $8\epsilon m$ if either squared sum or difference falls below
$16\epsilon m$. The spin fractions $2A/n,2B/n$ use $n=A+B$ directly.
Fractional powers freeze at machine epsilon with zero derivative there.

For each active spin, use $F=1+\kappa x/(x+\kappa)$ with
$x=\mu\sigma/[4(6\pi^2)^{2/3}r^{8/3}]$. Differentiate its Slater
energy analytically. For PW92 correlation $e$, use the PBE spin factor
$\phi$, $y=e/(\gamma\phi^3)$, $C=(\beta/\gamma)/\operatorname{expm1}(-y)$
and $t=|\nabla n|^2/(4\phi^2 k_s^2 n^2)$ with $k_s^2=4(3\pi^2 n)^{1/3}/\pi$.
The combined correlation is
$\gamma\phi^3\log(1+\operatorname{expm1}(y)/(1+Ct+C^2t^2))$.
This is the single-log form in LibXC 7.2.2 `f_pbe_p_dev_k`. Differentiate
the radius and polarization separately and use the gradient sum to obtain
the correlation sigma ratio 1:2:1. No outer floor derivative enters.

Even when the denominator rounds to unity, the analytic grid retains
both spin terms in the product rule and uses separate multiply and add
operations. The native grid retains its usual compiler settings.

## Matched grid timing

Add `-DSPIN_LIBXC_ROOT="$prefix"` to the CPU configure command, with
LibXC 7.2.2 under that prefix. Build target `spin_time` and run
`OMP_NUM_THREADS=8 "$B/spin_time" 256`. Use the same thread count and
side for `spin_cuda`. Both clients alternate five trials with setup
reported separately. The shared grid has a positive alpha density
(including a dilute region), empty or positive beta and three gradient
components per spin. The CPU loop fuses Gram products, point evaluation
and flux assembly. The reference forms identical products in batches of
512 points per worker, calls polarized `xc_gga_exc_vxc` for exchange and
correlation, then combines potentials and fluxes. Both take linear work.
All nine channels are checked outside the timed intervals. The CUDA
comparison uses 1e-9 relative error and the LibXC comparison uses 1e-12
absolute or relative error.
