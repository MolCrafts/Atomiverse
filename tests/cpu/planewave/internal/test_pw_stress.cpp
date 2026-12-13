#include <gtest/gtest.h>

#include "atomiverse/cpu/planewave/internal/pw_stress.h"

using ATV::cpu::pw::internal::qualifies_mp_tensor;
using ATV::cpu::xc::XCType;

TEST(PwStress, QualifiesMpTensorForGammaSpinLsdaAndBothPbeChannels) {
    EXPECT_TRUE(qualifies_mp_tensor(XCType::LSDA, true, 1, true));
    EXPECT_TRUE(qualifies_mp_tensor(XCType::PBE, true, 1, true));
    EXPECT_TRUE(qualifies_mp_tensor(XCType::PBE, false, 1, true));
}

TEST(PwStress, QualifiesMpTensorRejectsUnpinnedSettings) {
    EXPECT_FALSE(qualifies_mp_tensor(XCType::LSDA, false, 1, true));
    EXPECT_FALSE(qualifies_mp_tensor(XCType::LSDA, true, 2, true));
    EXPECT_FALSE(qualifies_mp_tensor(XCType::LSDA, true, 1, false));
    EXPECT_FALSE(qualifies_mp_tensor(XCType::PBEsol, true, 1, true));
}
