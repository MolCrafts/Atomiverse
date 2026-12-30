/// @file tests/cpu/planewave/test_dfpt_phonon.cpp
/// @brief Unit tests of `cpu::pw::DfptPhonon` (cpu/planewave/dfpt_phonon.h):
///        admission of the response model before any SCF or supercell work.
#include <array>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include "atomiverse/cpu/planewave/dfpt_phonon.h"
#include "cpu/planewave/internal/pw_test_helpers.h"

using namespace ATV;
using namespace cpu::pw;

TEST(DfptPhonon, ComputeRejectsNonlinearCoreCorrectionBeforeScf)
{
    auto provider = std::make_shared<atv_test::planewave::SampledNc>();
    provider->core = {1, .5, .1, 0, 0};
    PW method{{provider}, 6.};
    cpu::Frame frame;
    try
    {
        (void)DfptPhonon{}.compute(method, frame);
        FAIL() << "NLCC response was admitted";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_NE(std::string(error.what()).find("core correction"), std::string::npos);
    }
}

TEST(DfptPhonon, ComputeRejectsMethfesselPaxtonBeforeScfOrSupercellWork)
{
    const std::array<std::array<double, 3>, 3> q{{{0., 0., 0.}, {.5, 0., 0.}, {.3141592653589793, 0., 0.}}};
    // Restricted and spin-polarized, at Gamma, a zone-boundary and a general q.
    for (int order : {1, 2, 3, 4})
    {
        for (bool spin : {false, true})
        {
            for (std::size_t path = 0; path < q.size(); ++path)
            {
                if (!spin && path == 0 && order <= 3)
                    continue;
                SCOPED_TRACE(::testing::Message() << "order=" << order << " spin=" << spin << " q path=" << path);
                PW method{{std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")}, 6.};
                method.set_spin(spin, spin ? 2 : 1);
                method.set_smearing(ATV::electronic::Smearing::methfessel_paxton, .04, order);
                DfptPhonon phonon;
                phonon.set_q(q[path]);

                // An empty Frame has no SCF model. The specific admission message
                // proves rejection precedes frame validation and every q-path's
                // work.
                cpu::Frame frame;
                try
                {
                    (void)phonon.compute(method, frame);
                    ADD_FAILURE() << "MP response was admitted";
                }
                catch (const std::invalid_argument& error)
                {
                    EXPECT_NE(std::string(error.what())
                                  .find("signed Methfessel-Paxton response is not "
                                        "implemented"),
                              std::string::npos);
                }
            }
        }
    }
}

TEST(DfptPhonon, SettersRejectValuesOutsideTheirRange)
{
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    DfptPhonon phonon;
    EXPECT_THROW(phonon.set_q({0, nan, 0}), std::invalid_argument);
    EXPECT_THROW(phonon.set_convergence(0), std::invalid_argument);
    EXPECT_THROW(phonon.set_convergence(nan), std::invalid_argument);
    EXPECT_THROW(phonon.set_max_iter(0), std::invalid_argument);
    EXPECT_THROW(phonon.set_cg(0), std::invalid_argument);
    EXPECT_THROW(phonon.set_cg(10, 0.0), std::invalid_argument);
    for (const double fraction : {0.0, 1.01, nan})
        EXPECT_THROW(phonon.set_mixing(fraction), std::invalid_argument);
}

TEST(DfptPhonon, SetCgToleranceFollowsTheResponseUnlessGiven)
{
    DfptPhonon phonon;
    EXPECT_EQ(phonon.cg_tol(), 1e-10);
    phonon.set_convergence(1e-5);
    EXPECT_DOUBLE_EQ(phonon.cg_tol(), 1e-7);
    phonon.set_cg(50, 1e-9);
    EXPECT_EQ(phonon.cg_tol(), 1e-9);
    EXPECT_EQ(phonon.cg_max_iter(), 50);
}
