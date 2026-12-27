#pragma once
#include <array>
namespace nc_example {
// Genuine QE 7.5 run (commit 770a0b2d12928a67048e2f3da8d10d057e52179e-dirty,
// native .gth reader + analytic Fourier operators) of
// tools/qe_oracle/inputs/nc-extension-si2/si2.in: its printed final F and
// total-force block (capture.py there reproduces them).
// Mermin F [Ha], full Cartesian forces [Ha/Bohr] (QE output is Ry/Bohr).
inline constexpr double energy_ha = -15.25142886 / 2;
inline constexpr std::array<std::array<double, 3>, 2> forces_ha_bohr = {
    {{{.03584083 / 2, .04163713 / 2, .03671977 / 2}},
     {{-.03584083 / 2, -.04163713 / 2, -.03671977 / 2}}}};
// QE 7.6, regressions/pw/pbe-family/qe-inputs/si2-rks-pbe/qe.out.
// tools/qe_oracle/pin_pbe_family.py converts Ry/Bohr³ to Ha/Bohr³.
// Compression positive, xx, yy, zz, xy, xz, yz.
inline constexpr std::array<double, 6> stress_ha_bohr3 = {
    -8.5415e-05, -7.1535e-05, -6.372e-05, -3.762e-05, -3.133e-05, -2.961e-05};
// Fixed before the first native acceptance run. No native output is a pin.
inline constexpr double energy_tol_ha = 1e-5;
inline constexpr double force_tol_ha_bohr = 1e-4;
inline constexpr double stress_tol_ev_angstrom3 = 2e-3;
} // namespace nc_example
