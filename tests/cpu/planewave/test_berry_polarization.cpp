#include "atomiverse/cpu/planewave/berry_polarization.h"

#include <gtest/gtest.h>
#include <numbers>

using namespace ATV::cpu::pw;

TEST(BerryPolarization, WrapCenteredIncludesPositiveEndpoint) {
    for (int shift : {-3, 0, 2}) {
        EXPECT_DOUBLE_EQ(wrap_centered(shift - 0.5, 1), 0.5);
        EXPECT_DOUBLE_EQ(wrap_centered(shift + 0.5, 1), 0.5);
        EXPECT_DOUBLE_EQ(wrap_centered(2 * shift + 1.25, 2), -0.75);
    }
}

TEST(BerryPolarization, WrapCenteredRejectsNonpositiveQuantum) {
    EXPECT_THROW(wrap_centered(1, 0), std::invalid_argument);
}

TEST(BerryPolarization, PhaseFromLinkDetsCrossesBranchCut) {
    for (double sign : {-1., 1.}) {
        const auto z = std::polar(1e-10, sign * 0.75 * std::numbers::pi);
        EXPECT_NEAR(phase_from_link_dets({z, z}), -sign * std::numbers::pi / 2,
                    1e-14);
    }
}

TEST(BerryPolarization, PhaseFromLinkDetsRejectsBrokenStrings) {
    EXPECT_THROW(phase_from_link_dets({}), std::invalid_argument);
    EXPECT_THROW(phase_from_link_dets({1., 1e-12}), std::invalid_argument);
}

TEST(BerryPolarization, StringKpointsOrdersTransverseBlocks) {
    const auto points = BerryPolarization{}.string_kpoints(2);
    ASSERT_EQ(points.size(), 16u);
    for (int i = 0; i < 16; ++i) {
        EXPECT_EQ(points[i],
                  (std::array<double, 3>{0.5 * (i / 8), 0.5 * ((i / 4) % 2),
                                         0.25 * (i % 4)}));
    }
}

TEST(BerryPolarization, StringKpointsRejectsInvalidMeshOrAxis) {
    BerryPolarization berry;
    EXPECT_THROW(berry.string_kpoints(-1), std::invalid_argument);
    EXPECT_THROW(berry.string_kpoints(3), std::invalid_argument);
    berry.k_string = 1;
    EXPECT_THROW(berry.string_kpoints(0), std::invalid_argument);
    berry.k_string = 2;
    berry.k_perp = 0;
    EXPECT_THROW(berry.string_kpoints(0), std::invalid_argument);
}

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
