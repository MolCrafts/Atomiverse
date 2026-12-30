/// @file tests/cpu/scf/test_rhf.cpp
/// @brief Independent cold-start densities in the working AO basis.
#include <cmath>
#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/rhf.h"
#include "cpu/scf/mean_field_helpers.h"
#include "support/reference.h"

using namespace ATV;
using namespace ATV::cpu::scf;

TEST(RHF, InitialDensityMatchesBothSphericalWaterGuesses)
{
    // PySCF 2.15.1, RHF/def2-SVP, Angstrom, neutral singlet, symmetry off.
    // get_ovlp, get_init_guess(key="minao"), get_init_guess(key="hcore")
    // in atom order, p = x,y,z and d = xy,yz,z²,xz,x²-y², unit AO norms.
    auto frame = atv_test::scf::make_h2o();
    frame.span(kAtom_z)[0] = 0.117;
    frame.span(kAtom_y)[1] = 0.757;
    frame.span(kAtom_y)[2] = -0.757;
    frame.span(kAtom_z)[1] = frame.span(kAtom_z)[2] = -0.468;
    atv_test::Reference pins("water_guess");
    RealMatrix metric;
    pins(metric);
    RHF method{BasisSet::Def2SVP};
    EXPECT_EQ(method.init_guess(), InitGuess::MINAO);
    for (const auto guess : {InitGuess::MINAO, InitGuess::Hcore})
    {
        method.set_init_guess(guess);
        RealMatrix expected;
        pins(expected);
        RealMatrix overlap;
        const auto density = method.initial_density(frame, &overlap);
        ASSERT_EQ(density.shape(), expected.shape());
        ASSERT_EQ(overlap.shape(), metric.shape());
        ASSERT_EQ(overlap.shape(), density.shape());
        double trace = 0;
        for (std::size_t i = 0; i < density.shape(0); ++i)
        {
            for (std::size_t j = 0; j < density.shape(1); ++j)
            {
                const double scale = std::sqrt(overlap(i, i) * overlap(j, j));
                EXPECT_NEAR(overlap(i, j) / scale, metric(i, j), 1e-9);
                EXPECT_NEAR(density(i, j) * scale, expected(i, j), 1e-9);
                EXPECT_NEAR(density(i, j), density(j, i), 1e-14);
                trace += density(i, j) * overlap(j, i);
            }
        }
        EXPECT_NEAR(trace, guess == InitGuess::MINAO ? 9.986265399988271 : 10., 1e-9);
        EXPECT_FALSE(method.has_result());
    }
}

TEST(RHF, InitialDensityRejectsInvalidOccupationAndAnEmptyMetric)
{
    auto frame = atv_test::scf::make_h2_frame();
    const RHF ion{BasisSet::Def2SVP, 1};
    EXPECT_THROW((void)ion.initial_density(frame), std::invalid_argument);
    RHF method{BasisSet::Def2SVP};
    method.set_linear_dependency_threshold(20.);
    EXPECT_THROW((void)method.initial_density(frame), std::runtime_error);
    method.set_periodic(true);
    EXPECT_THROW((void)method.initial_density(frame), std::invalid_argument);
}

TEST(RHF, SetSymmetryKeepsPredictorEnabled)
{
    RHF method{BasisSet::STO3G};
    method.set_predictor();
    method.set_symmetry("C2v");
    EXPECT_FALSE(method.trial_invariant());
}

TEST(RHF, ClearSymmetryKeepsPredictorEnabled)
{
    RHF method{BasisSet::STO3G};
    method.set_symmetry("C2v");
    method.set_predictor();
    method.clear_symmetry();
    EXPECT_FALSE(method.trial_invariant());
}
