#include "atomiverse/cpu/planewave/bands_dos.h"

#include <limits>

#include <gtest/gtest.h>

namespace ATV::cpu::pw
{

TEST(Dos, ComputeRejectsFullyOccupiedRestrictedSpectrum)
{
    Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 14;
    PW method{{std::make_shared<GthPseudopotential>(molrs::Element::Si, "GTH-PBE-q4")}, 15, 2};
    Dos dos;
    dos.set_n_bands(2);
    try
    {
        (void)dos.compute(method, frame);
        FAIL() << "A four-electron restricted DOS needs an empty band";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_STREQ(error.what(), "Dos::compute: need at least one empty state");
    }
}

TEST(Dos, ComputeRejectsInsufficientSpinSmearingBands)
{
    Frame frame(2);
    frame.span(kAtom_atomic_number)[0] = frame.span(kAtom_atomic_number)[1] = 1;
    PW method{{std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")}, 15, 2};
    method.set_spin(true);
    method.set_smearing(electronic::Smearing::fermi_dirac, 0.02);
    method.set_extra_bands(4);
    Dos dos;
    dos.set_n_bands(4);
    EXPECT_THROW((void)dos.compute(method, frame), std::invalid_argument);
}

TEST(Bands, SettersRejectValuesOutsideTheirRange)
{
    Bands bands;
    EXPECT_THROW(bands.set_n_bands(1), std::invalid_argument);
    EXPECT_THROW(bands.set_path({}), std::invalid_argument);
    EXPECT_EQ(bands.n_bands(), 8);
    EXPECT_EQ(bands.kfrac().size(), 16u);
}

TEST(Dos, SettersRejectValuesOutsideTheirRange)
{
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    Dos dos;
    EXPECT_THROW(dos.set_k_points({{4, 0, 4}}), std::invalid_argument);
    EXPECT_THROW(dos.set_n_bands(1), std::invalid_argument);
    for (const double sigma : {0.0, -0.05, nan, std::numeric_limits<double>::infinity()})
        EXPECT_THROW(dos.set_broadening(sigma), std::invalid_argument);
    EXPECT_THROW(dos.set_energy_axis(1), std::invalid_argument);
    EXPECT_THROW(dos.set_energy_axis(10, {{1, 1}}), std::invalid_argument);
    EXPECT_THROW(dos.set_energy_axis(10, {{0, nan}}), std::invalid_argument);
}

} // namespace ATV::cpu::pw
