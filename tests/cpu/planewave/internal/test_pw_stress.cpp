#include <gtest/gtest.h>

#include "atomiverse/cpu/planewave/internal/pw_stress.h"

using ATV::cpu::pw::internal::qualifies_stress_tensor;
using ATV::cpu::xc::XCType;
using ATV::electronic::Smearing;

TEST(PwStress, QualifiesStressTensorForBlyp)
{
    for (bool empty_seed : {false, true})
    {
        for (auto filling : {Smearing::none, Smearing::gaussian, Smearing::fermi_dirac, Smearing::methfessel_paxton})
            EXPECT_TRUE(qualifies_stress_tensor(XCType::BLYP, filling, 1, empty_seed));
    }
}

TEST(PwStress, QualifiesStressTensorRejectsHigherOrderBlyp)
{
    for (bool empty_seed : {false, true})
        EXPECT_FALSE(qualifies_stress_tensor(XCType::BLYP, Smearing::methfessel_paxton, 2, empty_seed));
}

TEST(PwStress, QualifiesStressTensorForFirstOrderLsdaAndPbeFamily)
{
    for (auto functional : {XCType::LSDA, XCType::PBE, XCType::PBEsol, XCType::RevPBE, XCType::RPBE})
        EXPECT_TRUE(qualifies_stress_tensor(functional, Smearing::methfessel_paxton, 1, false));
    EXPECT_TRUE(qualifies_stress_tensor(XCType::LSDA, Smearing::methfessel_paxton, 1, true));
}

TEST(PwStress, QualifiesStressTensorRejectsUnpinnedMpSettings)
{
    constexpr auto mp = Smearing::methfessel_paxton;
    for (bool empty_seed : {false, true})
        EXPECT_FALSE(qualifies_stress_tensor(XCType::LSDA, mp, 2, empty_seed));
    EXPECT_FALSE(qualifies_stress_tensor(XCType::PBE, mp, 0, false));
    EXPECT_FALSE(qualifies_stress_tensor(XCType::PW86PBE, mp, 1, false));
    EXPECT_FALSE(qualifies_stress_tensor(XCType::PZ81, mp, 1, false));
    for (auto functional : {XCType::PBE, XCType::PBEsol, XCType::RevPBE, XCType::RPBE})
        EXPECT_FALSE(qualifies_stress_tensor(functional, mp, 1, true));
}

TEST(PwStress, QualifiesStressTensorForNonMpFillings)
{
    for (auto filling : {Smearing::none, Smearing::fermi_dirac})
    {
        EXPECT_TRUE(qualifies_stress_tensor(XCType::PZ81, filling, 1, false));
        EXPECT_TRUE(qualifies_stress_tensor(XCType::SlaterPW92, filling, 1, false));
    }
    EXPECT_FALSE(qualifies_stress_tensor(XCType::PZ81, Smearing::gaussian, 1, false));
    EXPECT_FALSE(qualifies_stress_tensor(XCType::SlaterPW92, Smearing::gaussian, 1, false));
    for (auto functional : {XCType::LSDA, XCType::PBE, XCType::PW86PBE})
        EXPECT_TRUE(qualifies_stress_tensor(functional, Smearing::gaussian, 2, true));
}
