#include "atomiverse/cpu/planewave/bands_dos.h"

#include <gtest/gtest.h>

namespace ATV::cpu::pw {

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
