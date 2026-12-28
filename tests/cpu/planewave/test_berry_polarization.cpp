#include "atomiverse/cpu/planewave/berry_polarization.h"

#include <gtest/gtest.h>

using namespace ATV::cpu::pw;

TEST(BerryPolarization, ComputeRejectsSmearingBeforeSetup)
{
    PW method{{std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")}, 15., 2};
    method.set_smearing(ATV::electronic::Smearing::gaussian);
    try
    {
        (void)BerryPolarization{}.compute(method, ATV::cpu::Frame(0));
        FAIL();
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_NE(std::string(error.what()).find("smearing"), std::string::npos);
    }
}

TEST(BerryPolarization, SetStringsRejectsTooFewPoints)
{
    BerryPolarization berry;
    EXPECT_THROW(berry.set_strings(0, 4), std::invalid_argument);
    EXPECT_THROW(berry.set_strings(2, 1), std::invalid_argument);
    berry.set_strings(3, 5);
    EXPECT_EQ(berry.string_kpoints(0).size(), 45u);
}
