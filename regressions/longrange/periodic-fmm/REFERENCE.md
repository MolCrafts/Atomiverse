# Periodic conducting Coulomb multipoles

Run `python tools/lammps_oracle/pin_periodic_fmm.py > lammps-20250722.jsonl`
from the repository root with single-rank LAMMPS 20250722, directing
output to this directory. The producer uses the input template in
`tools/lammps_oracle/inputs/ewald/in.ewald`. LAMMPS stable_22Jul2025
`src/KSPACE/pair_coul_long.cpp` (compute) and `src/KSPACE/ewald.cpp`
(coeffs, compute) give the full energy, forces in ID order, and
pressure times volume in xx, yy, zz, xy, xz, yz order in LJ units.

Run `python regressions/longrange/periodic-fmm/replay.py` with Atomiverse.
The gate is 1e-8 relative per component, zero absolute slack. Each pair of
splits must agree at that tolerance too. Reversed rows, a fractional
bond, an excluded bond, a dipolar cell and two Verlet steps crossing the
x face exercise both drivers. Compare positions modulo the cell. Restoring
the excluded interaction must fail. Extra zero-charge probes exercise
the larger grid without changing any charged observable.

## Algorithm

Use a single-level, translation-invariant FMM. The uniform periodic
grid permits a cyclic convolution of box moments instead of separate
upward and downward tree passes. Box centers separate by t, particle
offsets by x. For each center displacement cache the harmonic Taylor
coefficients of the conducting periodic Green function G(t−x) after
subtracting the bare direct image kernels and 2π|x|²/(3V). The latter
removes the constant Laplacian. Its energy for neutral charges is
−2π|Σ q x|²/(3V) with x here the individual offsets. Differentiate
offsets and volume too. This convention includes no vacuum surface term.

With the factorial convention of `multipole_expansion.h`, the real-space
degree n coefficient for image R is the irregular harmonic multiplied
by Q(n+1/2, α²R²), the regularized upper incomplete gamma. This follows
by differentiating the Gaussian integral of erfc(αR)/R under its
integral sign. Subtract one from Q on direct images, using the negative
lower gamma near zero. The central regular limit is −2α/√π.
For each nonzero reciprocal k multiply the solid polynomial
|k|^(2n+1) I_n^m(k) by

    4π exp(−k²/(4α²)) cos(k·t − nπ/2) / (V k² (2n−1)!!).

These are the trace-free Taylor derivatives of the plane waves.
The constant is −π/(Vα²). Lengths use the shortest side as unit and
α=1.6. Real and reciprocal sums include indices through 6 and 9 per
axis respectively, dropping Gaussian exponents above 90 except for
explicit subtractions. Strain moves R with the cell and k by the
inverse transpose, leaving k·t invariant. The six derivatives act on
the same cached operator as energy. Contract moments using the M2L
signs from `fmm_operators.cpp`, limiting combined degree to order p.
Inverse transform the locals and differentiate the regular harmonics.
Wrap owners and refresh moments each launch. The direct sum retains
self images, halves directed energies and virials, and excludes only
central self. Subtract the unscaled fraction once per bonded tag pair.

For B boxes and N uniformly distributed particles the work is
O(Np² + Bp² log B + Bp⁴ + N²(2s+1)³/B) for s direct layers.
Storage is O(N+Bp²). Crowding can make the direct work quadratic.
