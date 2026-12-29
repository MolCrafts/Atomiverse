/// @file tests/cpu/scf/stages/scf_stage_test_helpers.h
/// @brief Helpers shared by the tests of the SCF stage components
///        (test_fock_stage.cpp, test_mix_stage.cpp, test_diagonalize_stage.cpp,
///        test_density_stage.cpp, test_scf_converged.cpp): bit-identical
///        comparisons (逐位一致 == same code path, same bits), a minimal
///        LaunchContext for one stage, and small 2x2 sample matrices.
///
/// Harness: a stage's `launch()` is driven directly with a minimal
/// `cpu::LaunchContext{runtime, frame, slot_of(phase), step}`;
/// `ctx.at(scf::Phase::…)` is the phase self-guard. `build()` runs once
/// before `launch()`.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <iomanip>

#include <gtest/gtest.h>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/dense_matrix.h"

namespace atv_test::scf
{

inline bool same_bits(double a, double b) { return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b); }

inline ::testing::AssertionResult ScalarBitEqual(double got, double want)
{
    if (same_bits(got, want))
        return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure() << std::setprecision(17) << "got " << got << " != want " << want;
}

inline ::testing::AssertionResult MatBitEqual(const ATV::cpu::scf::RealMatrix& got,
                                              const ATV::cpu::scf::RealMatrix& want)
{
    if (got.shape()[0] != want.shape()[0] || got.shape()[1] != want.shape()[1])
    {
        return ::testing::AssertionFailure() << "shape mismatch: (" << got.shape()[0] << "," << got.shape()[1]
                                             << ") vs (" << want.shape()[0] << "," << want.shape()[1] << ")";
    }
    for (std::size_t i = 0; i < got.shape()[0]; ++i)
    {
        for (std::size_t j = 0; j < got.shape()[1]; ++j)
        {
            double a = got(i, j);
            double b = want(i, j);
            if (!same_bits(a, b))
            {
                return ::testing::AssertionFailure()
                       << std::setprecision(17) << "element (" << i << "," << j << ") got " << a << " != want " << b;
            }
        }
    }
    return ::testing::AssertionSuccess();
}

inline ::testing::AssertionResult VecBitEqual(const ATV::cpu::scf::RealVector& got,
                                              const ATV::cpu::scf::RealVector& want)
{
    if (got.shape()[0] != want.shape()[0])
        return ::testing::AssertionFailure() << "size mismatch: " << got.shape()[0] << " vs " << want.shape()[0];
    for (std::size_t i = 0; i < got.shape()[0]; ++i)
    {
        double a = got(i);
        double b = want(i);
        if (!same_bits(a, b))
        {
            return ::testing::AssertionFailure()
                   << std::setprecision(17) << "element (" << i << ") got " << a << " != want " << b;
        }
    }
    return ::testing::AssertionSuccess();
}

/// @brief A minimal LaunchContext that reports "this is `phase`" to `ctx.at`.
template <typename PhaseEnum>
ATV::cpu::LaunchContext at_stage(ATV::cpu::Context& rt, ATV::cpu::Frame& fr, PhaseEnum phase, int step = 0)
{
    return ATV::cpu::LaunchContext{rt, fr, ATV::slot_of(phase), step};
}

/// @brief A symmetric positive-ish 2×2 overlap-like matrix.
inline ATV::cpu::scf::RealMatrix sample_S()
{
    ATV::cpu::scf::RealMatrix S = xt::zeros<double>({2, 2});
    S(0, 0) = 1.0;
    S(0, 1) = 0.2;
    S(1, 0) = 0.2;
    S(1, 1) = 1.0;
    return S;
}

/// @brief Any dimensionless transform; identical on both sides of a parity
///        check.
inline ATV::cpu::scf::RealMatrix sample_X()
{
    ATV::cpu::scf::RealMatrix X = xt::zeros<double>({2, 2});
    X(0, 0) = 1.0;
    X(0, 1) = -0.1;
    X(1, 0) = 0.0;
    X(1, 1) = 1.05;
    return X;
}

/// @brief Symmetric 2×2 matrix [[a, b], [b, c]].
inline ATV::cpu::scf::RealMatrix sym2(double a, double b, double c)
{
    ATV::cpu::scf::RealMatrix M = xt::zeros<double>({2, 2});
    M(0, 0) = a;
    M(0, 1) = b;
    M(1, 0) = b;
    M(1, 1) = c;
    return M;
}

} // namespace atv_test::scf
