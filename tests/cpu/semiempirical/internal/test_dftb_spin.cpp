/// @file tests/cpu/semiempirical/internal/test_dftb_spin.cpp
/// @brief Unit tests of cpu/semiempirical/internal/dftb_spin.h: the HOAO
///        collapse of the shell-resolved spin constants and the Ha→eV
///        conversion in `collapse_spin_w_ev`.

#include "atomiverse/core/units.h"
#include <gtest/gtest.h>
#include <limits>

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

TEST(ShellSpin, ContractCouplesShellsAndKeepsHydrogenScalar) {
    internal::ShellSpin shells;
    shells.append(8, 4, basis_data::kDftbSpinConstantsPbeHa);
    shells.append(1, 1, basis_data::kDftbSpinConstantsPbeHa);
    EXPECT_EQ(shells.ao_shell, (std::vector<int>{0, 1, 1, 1, 2}));
    shells.contract({0.25, -0.25, 1.0});
    EXPECT_NEAR(shells.shift[0], -0.005 * 0.25 * ATV::units::kHartreeInEv,
                1e-14);
    EXPECT_NEAR(shells.shift[1], -0.002 * 0.25 * ATV::units::kHartreeInEv,
                1e-14);
    EXPECT_NEAR(shells.shift[2], -0.072 * ATV::units::kHartreeInEv, 1e-14);
}

TEST(ShellSpin, AppendRejectsInvalidActiveBlocks) {
    auto table = basis_data::kDftbSpinConstantsPbeHa;
    internal::ShellSpin shells;
    EXPECT_THROW(shells.append(8, 4, {}), std::invalid_argument);
    EXPECT_THROW(shells.append(8, 1, table), std::invalid_argument);
    table.back().w_ha[0][1] = 0;
    EXPECT_THROW(shells.append(8, 4, table), std::invalid_argument);
    table.back().w_ha[0][1] = table.back().w_ha[1][0];
    table.back().w_ha[0][0] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(shells.append(8, 4, table), std::invalid_argument);
}
