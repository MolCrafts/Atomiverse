/// @file tests/cpu/scf/test_mean_field_guess.cpp
/// @brief Unit tests of `MeanFieldMethod`: the starting densities (src/cpu/scf/mean_field_guess.cpp).

#include <gtest/gtest.h>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/scf/internal/density_builder.h"
#include "atomiverse/cpu/scf/internal/eigen_solver.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cpu/scf/scf_guess.h"
#include "atomiverse/cpu/scf/slater_determinant.h"

#include "cpu/scf/mean_field_helpers.h"

using namespace ATV;
using namespace ATV::cpu::scf;
using atv_test::scf::make_h2o;

// One iteration from the automatic Hcore guess of an open-shell UHF equals
// one iteration from the explicit Aufbau density of the Hcore orbitals.
TEST(MeanFieldMethod, RunHcoreGuessOfSpinPolarizedUhfMatchesExplicitAufbau)
{
    auto frame = make_h2o();
    constexpr auto basis = BasisSet::STO3G;
    constexpr int charge = 1;
    constexpr int n_alpha = 5;
    constexpr int n_beta = 4;
    // The explicit AO density must use the same unit-norm contractions as UHF.
    const internal::IntegralWorkspace ints{frame, basis, charge, false, {}, {}, false, /*normalize_sto3g=*/true};
    const auto orbitals = internal::EigenSolver{}.step(ints.Hcore, ints.S);
    const internal::DensityBuilder density;
    SCFInitialGuess guess;
    guess.P_alpha = density.step(orbitals.second, n_alpha, ints.n_basis);
    guess.P_beta = density.step(orbitals.second, n_beta, ints.n_basis);
    guess.has_alpha = guess.has_beta = true;

    UHF explicit_aufbau{basis, n_alpha, n_beta, charge};
    UHF automatic{basis, n_alpha, n_beta, charge};
    for (auto* method : {&explicit_aufbau, &automatic})
    {
        method->set_max_iter(1);
        method->set_init_guess(InitGuess::Hcore);
        method->set_threads(1);
    }
    explicit_aufbau.calc_energy(frame, &guess);
    automatic.calc_energy(frame);

    EXPECT_NEAR(automatic.energy(), explicit_aufbau.energy(), 1e-11);
    for (auto spin : {SlaterDeterminant::Spin::alpha, SlaterDeterminant::Spin::beta})
    {
        EXPECT_LT(
            xt::amax(xt::abs(automatic.determinant().density(spin) - explicit_aufbau.determinant().density(spin)))(),
            1e-11);
    }
}

TEST(MeanFieldMethod, RunFallsBackToHcoreWhenMinaoLacksArgon)
{
    cpu::Frame frame(1);
    frame.span(ATV::kAtom_atomic_number)[0] = 18;
    UHF hcore{BasisSet::Pople631G, 9, 9};
    UHF fallback{BasisSet::Pople631G, 9, 9};
    fallback.set_init_guess(InitGuess::MINAO);
    ::testing::internal::CaptureStdout();
    for (auto* method : {&hcore, &fallback})
    {
        method->set_max_iter(1);
        method->set_threads(1);
        method->calc_energy(frame);
    }
    EXPECT_NE(::testing::internal::GetCapturedStdout().find("MINAO unavailable for Z=18, using Hcore"),
              std::string::npos);
    EXPECT_NEAR(fallback.energy(), hcore.energy(), 1e-11);
}

TEST(MeanFieldMethod, SphericalRankLossUsesTheInspectedHcoreSeedForTheFirstFockBuild)
{
    auto frame = atv_test::scf::make_h2_frame();
    RHF projected{BasisSet::Def2SVP};
    RHF core{BasisSet::Def2SVP};
    core.set_init_guess(InitGuess::Hcore);
    for (auto* method : {&projected, &core})
    {
        method->set_linear_dependency_threshold(0.2);
        method->set_max_iter(1);
    }
    const auto seed = projected.initial_density(frame);
    EXPECT_LT(xt::amax(xt::abs(seed - core.initial_density(frame)))(), 1e-12);
    SCFInitialGuess explicit_seed;
    explicit_seed.P_alpha = seed;
    explicit_seed.has_alpha = true;
    projected.calc_energy(frame);
    core.calc_energy(frame, &explicit_seed);
    EXPECT_NEAR(projected.energy(), core.energy(), 1e-12);
}
