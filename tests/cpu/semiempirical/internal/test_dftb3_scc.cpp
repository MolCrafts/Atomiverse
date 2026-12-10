/// @file tests/cpu/semiempirical/internal/test_dftb3_scc.cpp
/// @brief Unit tests of `internal::Dftb3Scc`
///        (cpu/semiempirical/internal/dftb3_scc.h): constructor validation of
///        the Hubbard derivatives.

#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/internal/dftb3_scc.h"

using namespace ATV::cpu::semiempirical;

TEST(Dftb3Scc, ConstructorRejectsAllZeroHubbardDerivatives) {
    const std::vector<double> u{10.0, 10.0};
    const std::vector<double> ud{0.0, 0.0};
    const std::vector<double> r{0.0, 1.0, 1.0, 0.0};
    EXPECT_THROW(internal::Dftb3Scc(u, ud, r), std::invalid_argument);
}

TEST(Dftb3Scc, ConstructorRejectsSizeMismatch) {
    const std::vector<double> u{10.0, 10.0};
    const std::vector<double> ud{-1.0};
    const std::vector<double> r{0.0, 1.0, 1.0, 0.0};
    EXPECT_THROW(internal::Dftb3Scc(u, ud, r), std::invalid_argument);
}
