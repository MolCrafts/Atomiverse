/// @file tests/cpu/scf/test_mean_field_guess.cpp
/// @brief Unit tests of `MeanFieldMethod`: the starting densities (src/cpu/scf/mean_field_guess.cpp).

#include <array>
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
#include "support/reference.h"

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

TEST(MeanFieldMethod, MinaoGuessRefusesArgonAndAutoStartsItFromHcore)
{
    cpu::Frame frame(1);
    frame.span(ATV::kAtom_atomic_number)[0] = 18;
    const auto first_energy = [&](InitGuess guess) {
        UHF method{BasisSet::Pople631G, 9, 9};
        method.set_init_guess(guess);
        method.set_max_iter(1);
        method.set_threads(1);
        return method.calc_energy(frame).energy_ha;
    };
    EXPECT_THROW(first_energy(InitGuess::MINAO), std::invalid_argument);
    EXPECT_NEAR(first_energy(InitGuess::Auto), first_energy(InitGuess::Hcore), 1e-11);
}

TEST(MeanFieldMethod, RunRefusesADensityThatDoesNotFit)
{
    auto frame = atv_test::scf::make_h2_frame();
    SCFInitialGuess guess;
    guess.P_alpha = xt::eye<double>(3);
    guess.has_alpha = true;
    RHF rhf{BasisSet::STO3G};
    EXPECT_THROW(rhf.calc_energy(frame, &guess), std::invalid_argument);
    GHF ghf{BasisSet::STO3G, 2};
    EXPECT_THROW(ghf.calc_energy(frame, &guess), std::invalid_argument);
    // An unrestricted calculation needs both spins.
    UHF uhf{BasisSet::STO3G, 1, 1};
    guess.P_alpha = xt::eye<double>(2);
    EXPECT_NO_THROW(rhf.calc_energy(frame, &guess));
    EXPECT_THROW(uhf.calc_energy(frame, &guess), std::invalid_argument);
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

// PySCF 2.15.1, make_h2o (Å × 1.8897261245650618), Cartesian 6-31G,
// NORMALIZE_GTO=False. Each block after S contains F, Q = RHF.make_rdm1/2
// and QS for full-AO Hoffmann (Kgwh updated_rule=False) or sapgrasplarge.
// See test_hueckel_guess.cpp and test_sap_guess.cpp for the Fock inputs.
TEST(MeanFieldMethod, SeedDensityPreservesTheOccupiedProjectorAndRotatesOnlyAlpha)
{
    auto frame = make_h2o();
    const auto pins = atv_test::Reference::load<std::array<RealMatrix, 7>>("hf_guess_631g");
    for (const auto guess : {InitGuess::Hueckel, InitGuess::SAP})
    {
        SCOPED_TRACE(guess == InitGuess::Hueckel ? "Hückel" : "SAP");
        const auto index = guess == InitGuess::Hueckel ? 2U : 5U;
        const double tol = guess == InitGuess::Hueckel ? 1e-8 : 1e-6;
        RHF rhf{BasisSet::Pople631G};
        UHF uhf{BasisSet::Pople631G, 5, 5};
        rhf.set_init_guess(guess);
        uhf.set_init_guess(guess);
        RealMatrix metric;
        const RealMatrix q = 0.5 * rhf.initial_density(frame, &metric);
        ASSERT_LE(xt::amax(xt::abs(metric - pins[0]))(), 1e-12);
        EXPECT_LE(xt::amax(xt::abs(q - pins[index]))(), tol);
        EXPECT_LE(xt::amax(xt::abs(xt::linalg::dot(q, metric) - pins[index + 1]))(), tol);

        const auto seed = uhf.initial_density(frame, &metric);
        ASSERT_LE(xt::amax(xt::abs(metric - pins[0]))(), 1e-12);
        const auto alpha = xt::linalg::dot(seed.P_alpha, metric);
        const auto beta = xt::linalg::dot(seed.P_beta, metric);
        EXPECT_LE(xt::amax(xt::abs(seed.P_beta - pins[index]))(), tol);
        EXPECT_LE(xt::amax(xt::abs(beta - pins[index + 1]))(), tol);
        // Four shared occupied orbitals and a 20-degree HOMO–LUMO rotation.
        EXPECT_NEAR(xt::sum(seed.P_alpha * xt::transpose(metric))(), 5.0, 1e-12);
        EXPECT_NEAR(xt::sum(alpha * xt::transpose(beta))(), 4.0 + 0.883022221559489, 1e-12);
    }
}

// PySCF 2.15.1 RHF.energy_tot(dm=2*Q) [Ha] for the water densities above.
// The SAP target uses analytic Coulomb integrals for both quadrature grids.
TEST(MeanFieldMethod, CalcEnergyUsesTheSelectedGuessAndGridForTheFirstFockBuild)
{
    auto frame = make_h2o();
    const auto first_energy = [&](InitGuess guess, bool explicit_grid) {
        RHF method{BasisSet::Pople631G};
        method.set_max_iter(1);
        method.set_init_guess(guess);
        method.set_damping(0.0);
        if (explicit_grid)
            method.set_grid(150, 770);
        method.calc_energy(frame);
        EXPECT_EQ(method.iterations(), 1);
        return method.energy();
    };
    constexpr double sap = -75.74767500812746;
    EXPECT_NEAR(first_energy(InitGuess::Hueckel, false), -74.9555466595855, 1e-8);
    EXPECT_NEAR(first_energy(InitGuess::SAP, false), sap, 1e-6);
    EXPECT_NEAR(first_energy(InitGuess::SAP, true), sap, 1e-8);
}
