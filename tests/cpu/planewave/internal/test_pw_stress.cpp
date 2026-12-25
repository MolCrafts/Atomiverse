#include <gtest/gtest.h>

#include "atomiverse/cpu/planewave/internal/pw_stress.h"

using ATV::cpu::pw::internal::qualifies_mp_tensor;
using ATV::cpu::xc::XCType;

TEST(PwStress, QualifiesMpTensorForFirstOrderLsdaAndPbeFamily) {
    for (auto functional : {XCType::LSDA, XCType::PBE, XCType::PBEsol,
                            XCType::RevPBE, XCType::RPBE})
        EXPECT_TRUE(qualifies_mp_tensor(functional, 1));
}

TEST(PwStress, QualifiesMpTensorRejectsUnpinnedSettings) {
    EXPECT_FALSE(qualifies_mp_tensor(XCType::LSDA, 2));
    EXPECT_FALSE(qualifies_mp_tensor(XCType::PBE, 0));
    EXPECT_FALSE(qualifies_mp_tensor(XCType::PW86PBE, 1));
}
