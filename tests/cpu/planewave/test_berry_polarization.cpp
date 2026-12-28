#include "atomiverse/cpu/planewave/berry_polarization.h"

#include <gtest/gtest.h>

using namespace ATV::cpu::pw;

TEST(BerryPolarization, ComputeRejectsSmearingBeforeSetup) {
    PW method{
        {std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")},
        15.,
        2};
    method.smearing = ATV::electronic::Smearing::gaussian;
    try {
        BerryPolarization{}.compute(method, ATV::cpu::Frame(0));
        FAIL();
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("smearing"),
                  std::string::npos);
    }
}
