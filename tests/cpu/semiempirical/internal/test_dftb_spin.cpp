/// @file tests/cpu/semiempirical/internal/test_dftb_spin.cpp
/// @brief Unit tests of cpu/semiempirical/internal/dftb_spin.h: the HOAO
///        collapse of the shell-resolved spin constants and the Ha→eV
///        conversion in `collapse_spin_w_ev`.

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_spin.h"

using namespace ATV::cpu::semiempirical;

TEST(DftbSpin, CollapseSpinWEvTakesHoaoValueInEv) {
    using basis_data::kDftbSpinConstantsPbeHa;
    const auto w8 = internal::collapse_spin_w_ev(kDftbSpinConstantsPbeHa, {8});
    const auto w1 = internal::collapse_spin_w_ev(kDftbSpinConstantsPbeHa, {1});
    const auto w6 = internal::collapse_spin_w_ev(kDftbSpinConstantsPbeHa, {6});
    const auto w7 = internal::collapse_spin_w_ev(kDftbSpinConstantsPbeHa, {7});
    ASSERT_EQ(w8.size(), 1u);
    ASSERT_EQ(w1.size(), 1u);
    ASSERT_EQ(w6.size(), 1u);
    ASSERT_EQ(w7.size(), 1u);
    EXPECT_NEAR(w8[0], -0.761918814888, 1e-12);
    EXPECT_NEAR(w1[0], -1.959219809711, 1e-12);
    EXPECT_NEAR(w6[0], -0.625861883658, 1e-12);
    EXPECT_NEAR(w7[0], -0.707496042396, 1e-12);
}
