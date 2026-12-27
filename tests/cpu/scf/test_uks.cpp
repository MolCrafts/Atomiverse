/// @file tests/cpu/scf/test_uks.cpp
/// @brief UKS promotion validation before SCF.
#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/uks.h"

using ATV::cpu::scf::BasisSet;
using ATV::cpu::scf::MomStyle;
using ATV::cpu::scf::UKS;

TEST(UKS, DeltaScfRejectsInvalidPromotionAndRestoresStateOnGroundError) {
    ATV::cpu::Frame frame(1);
    UKS method{BasisSet::STO3G, 1, 0};
    method.mom = MomStyle::MOM;
    EXPECT_THROW(method.delta_scf(frame, -1, 1), std::invalid_argument);
    EXPECT_THROW(method.delta_scf(frame, 1, 2), std::invalid_argument);
    EXPECT_THROW(method.delta_scf(frame, 0, 0), std::invalid_argument);
    frame.meta.get(ATV::kEnergy) = 42;
    frame.span(ATV::kAtom_atomic_number)[0] = 2;
    EXPECT_THROW(method.delta_scf(frame, 0, 1), std::invalid_argument);
    EXPECT_EQ(method.mom, MomStyle::MOM);
    EXPECT_FALSE(method.has_result());
    EXPECT_DOUBLE_EQ(frame.meta.get(ATV::kEnergy), 42);
}
