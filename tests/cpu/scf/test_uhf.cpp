/// @file tests/cpu/scf/test_uhf.cpp
/// @brief Unit tests of `cpu::scf::UHF` (cpu/scf/uhf.h): what the
///        basis/occupation constructor stores and defaults (no SCF), and
///        the method name.

#ifdef ATV_HAS_HF

#include <gtest/gtest.h>
#include <xtensor-blas/xlinalg.hpp>

#include "cpu/scf/mean_field_helpers.h"

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "atomiverse/cpu/units/frame.h"

using ATV::cpu::scf::BasisSet;
using ATV::cpu::scf::UHF;

TEST(UHF, ConstructorStoresBasisOccupationChargeToleranceAndIterationCap)
{
    const UHF uhf{BasisSet::STO3G, /*n_alpha=*/5, /*n_beta=*/4,
                  /*charge=*/1,    /*tol=*/1e-12, /*max_iter=*/50};
    EXPECT_EQ(uhf.basis(), BasisSet::STO3G);
    EXPECT_EQ(uhf.n_alpha(), 5);
    EXPECT_EQ(uhf.n_beta(), 4);
    EXPECT_EQ(uhf.charge(), 1);
    EXPECT_DOUBLE_EQ(uhf.tol(), 1e-12);
    EXPECT_EQ(uhf.max_iter(), 50);
}

TEST(UHF, ConstructorDefaultsChargeToleranceAndIterationCap)
{
    const UHF uhf{BasisSet::STO3G, /*n_alpha=*/1, /*n_beta=*/0};
    EXPECT_EQ(uhf.n_alpha(), 1);
    EXPECT_EQ(uhf.n_beta(), 0);
    EXPECT_EQ(uhf.charge(), 0);
    EXPECT_DOUBLE_EQ(uhf.tol(), 1e-8);
    EXPECT_EQ(uhf.max_iter(), 100);
}

TEST(UHF, InitialDensityUsesProjectedSpinSeedsAndClearsEmptyChannels)
{
    ATV::cpu::Frame frame(1);
    frame.span(ATV::kAtom_atomic_number)[0] = 11;
    UHF sodium{BasisSet::Pople631G, 6, 5};
    sodium.set_init_guess(ATV::cpu::scf::InitGuess::MINAO);
    ATV::cpu::scf::RealMatrix overlap;
    const auto seed = sodium.initial_density(frame, &overlap);
    ASSERT_TRUE(seed.has_alpha && seed.has_beta);
    // PySCF 2.15.1, minao-second-row line 2, normalized 1s.
    EXPECT_NEAR(seed.P_alpha(0, 0) * overlap(0, 0), 1.0568334711605107, 1e-9);
    EXPECT_DOUBLE_EQ(seed.P_alpha(0, 0), seed.P_beta(0, 0));
    ATV::cpu::Frame oh(2);
    ATV::units::annotate(oh, "electronic");
    oh.span(ATV::kAtom_atomic_number)[0] = 8;
    oh.span(ATV::kAtom_atomic_number)[1] = 1;
    for (auto key : {ATV::kAtom_x, ATV::kAtom_y, ATV::kAtom_z})
        oh.span(key)[0] = oh.span(key)[1] = 0;
    oh.span(ATV::kAtom_z)[1] = 0.96966;
    UHF radical{BasisSet::Def2SVP, 5, 4};
    radical.set_init_guess(sodium.init_guess());
    const auto spherical = radical.initial_density(oh, &overlap);
    ASSERT_EQ(overlap.shape()[0], 19u);
    // PySCF 2.15.1 UHF.get_init_guess, OH, def2-SVP, breaksym=0.
    EXPECT_NEAR(spherical.P_alpha(0, 0) * overlap(0, 0), 1.0819260541158786, 1e-9);
    EXPECT_DOUBLE_EQ(spherical.P_alpha(0, 0), spherical.P_beta(0, 0));

    frame.span(ATV::kAtom_atomic_number)[0] = 1;
    UHF hydrogen{BasisSet::STO3G, 1, 0};
    hydrogen.set_init_guess(sodium.init_guess());
    EXPECT_DOUBLE_EQ(hydrogen.initial_density(frame).P_beta(0, 0), 0.);
}

TEST(UHF, InitialDensityRejectsInvalidOccupationOrEmptyMetricSpace)
{
    ATV::cpu::Frame frame(1);
    frame.span(ATV::kAtom_atomic_number)[0] = 1;
    const UHF wrong{BasisSet::STO3G, 1, 1};
    EXPECT_THROW(wrong.initial_density(frame), std::invalid_argument);
    UHF hydrogen{BasisSet::STO3G, 1, 0};
    hydrogen.set_init_guess(ATV::cpu::scf::InitGuess::MINAO);
    hydrogen.set_linear_dependency_threshold(2.0);
    EXPECT_THROW(hydrogen.initial_density(frame), std::runtime_error);
}

TEST(UHF, InitialDensityPreservesTheEqualSpinFrontierRotation)
{
    // With one occupied orbital per spin, the squared occupied overlap
    // after the alpha rotation is cos²(20 degrees).
    auto frame = atv_test::scf::make_h2_frame();
    UHF method{BasisSet::STO3G, 1, 1};
    ATV::cpu::scf::RealMatrix overlap;
    const auto seed = method.initial_density(frame, &overlap);
    const auto a = xt::linalg::dot(seed.P_alpha, overlap);
    const auto b = xt::linalg::dot(seed.P_beta, overlap);
    EXPECT_NEAR(xt::sum(a * xt::transpose(b))(), 0.883022221559489, 1e-12);
}

TEST(UHF, NameIsUhf)
{
    const UHF uhf{BasisSet::STO3G, /*n_alpha=*/5, /*n_beta=*/4,
                  /*charge=*/1,    /*tol=*/1e-12, /*max_iter=*/50};
    EXPECT_EQ(uhf.name(), "uhf");
}

TEST(UHF, DeltaScfRejectsInvalidPolicyAndRestoresPolicyOnGroundError)
{
    using ATV::cpu::scf::MomStyle;
    ATV::cpu::Frame frame(1);
    UHF uhf{BasisSet::STO3G, 1, 0};
    const ATV::cpu::linalg::RealMatrix c = {{1., 0.}, {0., 1.}};
    const ATV::cpu::linalg::RealVector eps = {-0.5, 0.5};
    const ATV::cpu::linalg::RealVector full = {1., 0.};
    const ATV::cpu::linalg::RealVector none = {0., 0.};
    uhf.set_mom(MomStyle::MOM, {c, eps, full, 1, c, eps, none, 0});
    EXPECT_THROW(uhf.delta_scf(frame, 0, 1, MomStyle::Off), std::invalid_argument);
    EXPECT_THROW(uhf.delta_scf(frame, 0, 1, static_cast<MomStyle>(99)), std::invalid_argument);
    frame.span(ATV::kAtom_atomic_number)[0] = 2; // He requires two electrons.
    EXPECT_THROW(uhf.delta_scf(frame, 0, 1), std::invalid_argument);
    EXPECT_EQ(uhf.mom(), MomStyle::MOM);
}

#endif
