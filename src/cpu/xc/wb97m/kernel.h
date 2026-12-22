/// @file
/// @brief Private scalar interface to the libxc 7.1.2 omegaB97M kernels.
#pragma once

namespace ATV::cpu::xc::internal::wb97m {

struct Point {
    double energy = 0;
    double vrho[2]{}, vsigma[3]{}, vtau[2]{};
};

Point evaluate(bool restricted, bool first, double ra, double rb, double saa,
               double sab, double sbb, double ta, double tb);

} // namespace ATV::cpu::xc::internal::wb97m
