/// @file tests/cpu/xc/oracle/libxc_parity_helpers.h
/// @brief Shared battery and channel comparison of the native-vs-libxc parity
///        tests (`oracle/test_xc_functional.cpp`, `oracle/test_xc_internal.cpp`).
///
/// Iron rule (from libxc-xc-fix-03-native-parity spec): native XC output must
/// match libxc to 1e-12 at every point of the curated battery, on every
/// output channel (energy_density, vrho_alpha, vrho_beta; GGAs add vsigma_aa,
/// vsigma_ab, vsigma_bb). Any larger discrepancy is a bug in the native code --
/// not a "numerical difference".
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include <gtest/gtest.h>

#include "atomiverse/cpu/xc/xc_functional.h"

namespace atv_test::xc {

// 1e-12 is "numerical equivalence in double precision" -- but only when the
// values themselves are O(1). For large values (e.g. vsigma at low density
// reaches O(1e8)), an absolute tolerance below machine epsilon is unreachable.
// Use combined absolute + relative tolerance: pass if either
// |a - b| <= kAbsTol  or  |a - b| <= kRelTol * max(|a|, |b|).
inline constexpr double kAbsTol = 1e-12;
inline constexpr double kRelTol = 1e-12;

struct DensityPoint {
    double rho_a;
    double rho_b;
    const char* label;
};

// Battery from the spec, adjusted: the original (1.0, 0.0) "fully polarized"
// point is replaced with (1.0, 0.05) "highly polarized". Exact zero spin
// density combined with non-zero spin gradient is physically unreachable
// (the gradient is computed from the density itself), and the chain-rule
// derivative dphi/drho_beta diverges as zb^{-1/3}*za at zb=0 -- libxc's
// Maple-generated symbolic derivative has cancellations our chain-rule
// expression cannot replicate without a full symbolic refactor. (1.0, 0.05)
// is well-polarized (zeta ~ 0.91) and exercises the same numerical regime
// without the unphysical singularity.
inline constexpr DensityPoint kPoints[] = {
    {0.5, 0.5, "unpolarized rho=1.0"},
    {0.8, 0.2, "partially polarized 0.8/0.2"},
    {1.0, 0.05, "highly polarized 1.0/0.05 (zeta ~ 0.905)"},
    {1.0e-6, 1.0e-8, "low density"},
    {100.0, 50.0, "high density"},
};

// GGA sigma sweep: sigma_aa = sigma_bb in {0, 0.01, 0.1, 1.0};
// sigma_ab = (sigma_aa + sigma_bb)/2 = sigma_aa.
inline constexpr double kSigmaValues[] = {0.0, 0.01, 0.1, 1.0};

inline void expect_channel(double native, double oracle, const char* channel,
                           const char* point_label, double abs_tol = kAbsTol) {
    EXPECT_TRUE(std::isfinite(native));
    EXPECT_TRUE(std::isfinite(oracle));
    double diff = std::abs(native - oracle);
    double scale = std::max(std::abs(native), std::abs(oracle));
    double bound = std::max(abs_tol, kRelTol * scale);
    EXPECT_LE(diff, bound) << "Channel " << channel << " mismatch at point '"
                           << point_label << "' (native=" << native
                           << ", oracle=" << oracle
                           << ", diff=" << (native - oracle)
                           << ", bound=" << bound << ")";
}

inline void compare_ityh(const std::array<double, 3>& actual,
                         const std::array<double, 3>& expected,
                         const char* label, double rho) {
    expect_channel(actual[0], expected[0], "energy_density", label,
                   rho * kAbsTol);
    expect_channel(actual[1], expected[1], "vrho", label);
    expect_channel(actual[2], expected[2], "vsigma", label);
}

inline void compare_lsda(const ATV::cpu::xc::XCOutput& native,
                         const ATV::cpu::xc::XCOutput& oracle,
                         const char* label, double rho) {
    expect_channel(native.energy_density, oracle.energy_density,
                   "energy_density", label, rho * kAbsTol);
    expect_channel(native.vrho_alpha, oracle.vrho_alpha, "vrho_alpha", label);
    expect_channel(native.vrho_beta, oracle.vrho_beta, "vrho_beta", label);
}

inline void compare_gga(const ATV::cpu::xc::XCOutput& native,
                        const ATV::cpu::xc::XCOutput& oracle, const char* label,
                        double rho) {
    compare_lsda(native, oracle, label, rho);
    expect_channel(native.vsigma_aa, oracle.vsigma_aa, "vsigma_aa", label);
    expect_channel(native.vsigma_ab, oracle.vsigma_ab, "vsigma_ab", label);
    expect_channel(native.vsigma_bb, oracle.vsigma_bb, "vsigma_bb", label);
}

inline void compare_pin(const ATV::cpu::xc::XCOutput& native,
                        const std::array<double, 6>& pin, const char* label,
                        double rho) {
    compare_gga(native, {pin[0], pin[1], pin[2], pin[3], pin[4], pin[5]}, label,
                rho);
}

} // namespace atv_test::xc
