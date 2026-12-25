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

Here `B` is a disposable build directory. The archived C++ probe is an
opt-in CMake target outside CTest. In a configured CPU environment run

```sh
cmake -S . -B "$B" -DATV_BUILD_PW=ON -DATV_BUILD_GPW=ON \
  -DCMAKE_PROJECT_Atomiverse_INCLUDE="$PWD/$D/probe.cmake"
cmake --build "$B" --target spin_probe
"$B/spin_probe" < "$D/points.tsv" > "$B/cpu.tsv"
python3 "$D/compare.py" < "$B/cpu.tsv"
```

The comparison exits nonzero for any failed point or field. Absolute
or relative tolerance is 1e-12 per component with exact structural zeros.
The diagnostic exchange tuple uses the native spin exchange kernel.
Only the first tuple, from public `cpu::xc::evaluate_xc(PBE,...)`, decides
point agreement. Subtracting two rounded totals to recover correlation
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

Both experiments disagree at 38 of 50 points. The ordinary pair and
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
The probe uses the first two H sites in the periodic PBE-family H3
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
pins only the total energy. The input of the older published spectrum
has not been recovered, so its approximate levels are not targets here.

Both public methods matched the CP2K 2026.2 energy within 1.2e-11 Ha.
CPU and CUDA agreed on all eight levels within 1e-12 relative. Separately,
swapping the two device dispatch branches in `xc_pbe.cu` made both
point comparisons fail for the empty minority. The prepared GPW spectrum
alone cannot detect this swap because both prepared spins can be positive.
