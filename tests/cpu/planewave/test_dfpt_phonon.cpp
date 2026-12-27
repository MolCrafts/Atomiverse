/// @file tests/cpu/planewave/test_dfpt_phonon.cpp
/// @brief Unit tests of `cpu::pw::DfptPhonon` (cpu/planewave/dfpt_phonon.h):
///        admission of the response model before any SCF or supercell work.
#include <array>
#include <memory>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include "atomiverse/cpu/planewave/dfpt_phonon.h"
#include "cpu/planewave/internal/pw_test_helpers.h"

using namespace ATV;
using namespace cpu::pw;

TEST(DfptPhonon, ComputeRejectsNonlinearCoreCorrectionBeforeScf) {
    auto provider = std::make_shared<atv_test::planewave::SampledNc>();
    provider->core = {1, .5, .1, 0, 0};
    PW method{{provider}, 6., 1};
    cpu::Frame frame;
    try {
        (void)DfptPhonon{}.compute(method, frame);
        FAIL() << "NLCC response was admitted";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("core correction"),
                  std::string::npos);
    }
}

TEST(DfptPhonon, ComputeRejectsMethfesselPaxtonBeforeScfOrSupercellWork) {
    const std::array<std::array<double, 3>, 3> q{
        {{0., 0., 0.}, {.5, 0., 0.}, {.3141592653589793, 0., 0.}}};
    // Restricted and spin-polarized, at Gamma, a zone-boundary and a general q.
    for (bool spin : {false, true})
        for (std::size_t path = 0; path < q.size(); ++path) {
            SCOPED_TRACE(::testing::Message()
                         << "spin=" << spin << " q path=" << path);
            PW method{{std::make_shared<GthPseudopotential>(molrs::Element::H,
                                                            "GTH-PBE-q1")},
                      6.,
                      1};
            method.spin_polarized = spin;
            method.multiplicity = spin ? 2 : 1;
            method.smearing = ATV::electronic::Smearing::methfessel_paxton;
            method.degauss = .04;
            if (!spin && path == 0)
                method.mp_order = 2;
            DfptPhonon phonon;
            phonon.q_frac = q[path];

            // An empty Frame has no SCF model. The specific admission message
            // proves rejection precedes frame validation and every q-path's
            // work.
            cpu::Frame frame;
            try {
                (void)phonon.compute(method, frame);
                ADD_FAILURE() << "MP response was admitted";
            } catch (const std::invalid_argument& error) {
                EXPECT_NE(std::string(error.what())
                              .find("signed Methfessel-Paxton response is not "
                                    "implemented"),
                          std::string::npos);
            }
        }
}
