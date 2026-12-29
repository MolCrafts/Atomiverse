#include <gtest/gtest.h>

#include "atomiverse/cpu/planewave/internal/pw_stress.h"

using ATV::cpu::pw::internal::qualifies_mp_tensor;
using ATV::cpu::xc::XCType;

TEST(PwStress, QualifiesMpTensorForFirstOrderLsdaAndPbeFamily)
{
    for (auto functional : {XCType::LSDA, XCType::PBE, XCType::PBEsol, XCType::RevPBE, XCType::RPBE})
        EXPECT_TRUE(qualifies_mp_tensor(functional, 1, false));
    EXPECT_TRUE(qualifies_mp_tensor(XCType::LSDA, 1, true));
}

TEST(PwStress, QualifiesMpTensorRejectsUnpinnedSettings)
{
    EXPECT_FALSE(qualifies_mp_tensor(XCType::LSDA, 2, true));
    EXPECT_FALSE(qualifies_mp_tensor(XCType::LSDA, 2, false));
    EXPECT_FALSE(qualifies_mp_tensor(XCType::PBE, 0, false));
    EXPECT_FALSE(qualifies_mp_tensor(XCType::PW86PBE, 1, false));
    for (auto functional : {XCType::PBE, XCType::PBEsol, XCType::RevPBE, XCType::RPBE})
        EXPECT_FALSE(qualifies_mp_tensor(functional, 1, true));
}

TEST(PwStress, QualifiesMpTensorForFirstOrderBlyp) { EXPECT_TRUE(qualifies_mp_tensor(XCType::BLYP, 1, false)); }

TEST(PwStress, QualifiesMpTensorForBlypWithEmptyMinoritySeed)
{
    EXPECT_TRUE(qualifies_mp_tensor(XCType::BLYP, 1, true));
}

TEST(PwStress, QualifiesMpTensorRejectsHigherOrderBlyp)
{
    for (bool empty_seed : {false, true})
        EXPECT_FALSE(qualifies_mp_tensor(XCType::BLYP, 2, empty_seed));
}
