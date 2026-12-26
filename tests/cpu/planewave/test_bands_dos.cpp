#include "atomiverse/cpu/planewave/bands_dos.h"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>

namespace ATV::cpu::pw {

TEST(Bands, SetDiamondPathSharesSegmentEndpoints) {
    Bands path;
    path.set_diamond_path(4);
    ASSERT_EQ(path.kfrac.size(), 16u);
    using Point = std::array<double, 3>;
    EXPECT_EQ(path.kfrac[0], (Point{0, 0, 0}));
    EXPECT_EQ(path.kfrac[3], (Point{0.5, 0, 0.5}));
    EXPECT_EQ(path.kfrac[6], (Point{0.5, 0.25, 0.75}));
    EXPECT_EQ(path.kfrac[9], (Point{0.5, 0.5, 0.5}));
    EXPECT_EQ(path.kfrac[12], path.kfrac.front());
    EXPECT_EQ(path.kfrac[15], (Point{0.375, 0.375, 0.75}));
}

TEST(BandsDos, GaussianDosWeightsEachSpinStateOnce) {
    std::vector<double> energy, single, paired;
    gaussian_dos({0, 1}, {0.25, 0.75}, 0, 1, 2, 1, energy, single, 1);
    gaussian_dos({0, 1}, {0.25, 0.75}, 0, 1, 2, 1, energy, paired);
    ASSERT_EQ(single.size(), 2u);
    ASSERT_EQ(paired.size(), 2u);
    const double norm = std::sqrt(2 * std::numbers::pi);
    EXPECT_NEAR(single.front(), (0.25 + 0.75 * std::exp(-0.5)) / norm, 1e-15);
    EXPECT_NEAR(single.back(), (0.75 + 0.25 * std::exp(-0.5)) / norm, 1e-15);
    EXPECT_DOUBLE_EQ(paired.back(), 2 * single.back());
}

TEST(BandsDos, IntegrateDosToInterpolatesPartialInterval) {
    EXPECT_DOUBLE_EQ(integrate_dos_to({0, 1, 2}, {0, 2, 4}, 1.5), 2.25);
}

TEST(BandsDos, GapFromSpectrumSelectsIndirectExtrema) {
    double v, c;
    int vk, ck, vb, cb;
    EXPECT_EQ(gap_from_spectrum({{1, 4}, {0, 3}}, 1, v, c, vk, ck, vb, cb), 2);
    EXPECT_EQ(vk, 0);
    EXPECT_EQ(ck, 1);
}

TEST(BandsDos, GapFromSpectrumAllowsZeroValenceEdge) {
    double v, c;
    int vk, ck, vb, cb;
    EXPECT_EQ(gap_from_spectrum({{0, 1}}, 1, v, c, vk, ck, vb, cb), 1);
    EXPECT_EQ(v, 0);
    EXPECT_EQ(vb, 0);
}

TEST(BandsDos, GapFromSpectrumRejectsMissingEdges) {
    double v, c;
    int vk, ck, vb, cb;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const auto& row :
         std::vector<std::vector<double>>{{}, {0}, {nan, 1}, {0, nan}})
        EXPECT_THROW(gap_from_spectrum({row}, 1, v, c, vk, ck, vb, cb),
                     std::invalid_argument);
    EXPECT_THROW(gap_from_spectrum({{0, 1}}, 0, v, c, vk, ck, vb, cb),
                 std::invalid_argument);
}

TEST(Dos, ComputeRejectsFullyOccupiedRestrictedSpectrum) {
    Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 14;
    PW method{{std::make_shared<GthPseudopotential>(molrs::Element::Si,
                                                    "GTH-PBE-q4")},
              15,
              2};
    Dos dos;
    dos.n_bands = 2;
    try {
        dos.compute(method, frame);
        FAIL() << "A four-electron restricted DOS needs an empty band";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(),
                     "Dos::compute: need at least one empty state");
    }
}

TEST(Dos, ComputeRejectsInsufficientSpinSmearingBands) {
    Frame frame(2);
    frame.span(kAtom_atomic_number)[0] = frame.span(kAtom_atomic_number)[1] = 1;
    PW method{
        {std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")},
        15,
        2};
    method.spin_polarized = true;
    method.smearing = electronic::Smearing::fermi_dirac;
    method.degauss = 0.02;
    method.extra_bands = 4;
    Dos dos;
    dos.n_bands = 4;
    EXPECT_THROW(dos.compute(method, frame), std::invalid_argument);
}

} // namespace ATV::cpu::pw
