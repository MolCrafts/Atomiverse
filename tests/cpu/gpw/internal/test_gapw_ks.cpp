/// @file Analytic geometry assembly, without a self-consistency loop.
#include "atomiverse/cpu/gpw/internal/gapw_ks.h"
#include "atomiverse/cpu/linalg/density.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "support/reference.h"
#include <algorithm>
#include <array>
#include <gtest/gtest.h>
#include <numeric>

TEST(GapwKs, ConstructorAssemblesOxygenCore)
{
    // CP2K 2026.2, GAPW, DZVP-ALL/ALL O in a periodic 10 Angstrom
    // cube. AO_MATRICES overlap S12 and core Hamiltonian H11, H12 (Ha).
    ATV::cpu::Frame frame(1);
    frame.box = ATV::cpu::Box::cubic(10);
    frame.span(ATV::kAtom_atomic_number)[0] = 8;
    for (auto key : {ATV::kAtom_x, ATV::kAtom_y, ATV::kAtom_z})
        frame.span(key)[0] = 5;
    const ATV::cpu::gpw::internal::GapwKs problem(frame, 600);
    EXPECT_EQ(problem.electrons(), 8);
    EXPECT_NEAR(problem.overlap_matrix()(0, 1), 0.27587113791075, 1e-12);
    EXPECT_NEAR(problem.core()(0, 0), -9.01924810370832, 1e-9);
    EXPECT_NEAR(problem.core()(0, 1), -3.27546487923890, 1e-9);
}

TEST(GapwKs, EvaluateDifferentiatesTheChargeConservingDensity)
{
    // A doubly occupied, normalized bonding orbital has two electrons.
    // Vary both orientations of a bond, so dE/dp = 2 F_05 for a real
    // symmetric density. All grid and local moment derivatives contribute.
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(3.5);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = 1.25 + 0.75 * i;
        frame.span(kAtom_y)[i] = 1.7;
        frame.span(kAtom_z)[i] = 1.75;
    }
    cpu::gpw::internal::GapwKs problem(frame, 600);
    const auto& s = problem.overlap_matrix();
    cpu::linalg::RealMatrix p = xt::zeros<double>(s.shape());
    const double value = 2. / (s(0, 0) + s(5, 5) + 2 * s(0, 5));
    p(0, 0) = p(5, 5) = p(0, 5) = p(5, 0) = value;
    cpu::linalg::RealMatrix f;
    problem.evaluate(p, f);
    EXPECT_NEAR(problem.population(), 2., 1e-9);
    const double derivative = 2 * f(0, 5);
    constexpr double step = 1e-5;
    p(0, 5) = p(5, 0) = value + step;
    const double plus = problem.evaluate(p, f);
    p(0, 5) = p(5, 0) = value - step;
    const double minus = problem.evaluate(p, f);
    EXPECT_NEAR((plus - minus) / (2 * step), derivative, 1e-7);
}

TEST(GapwKs, EvaluateFrozenWaterEnergyAndOccupiedSplittings)
{
    // CP2K 2026.2, neutral singlet Gamma GAPW PBE DZVP-ALL/ALL, FORCE_PAW,
    // ORB, GC_SIMPLE 160 x Lebedev 302, LMAXN0 2, four grids 600/60 Ry,
    // PW XC gradient, EPS_DEFAULT/FIT/ISO/RHO0 1e-12/1e-6/1e-12/1e-10.
    // Atomic guess, standard diagonalization, Broyden 0.3, all states,
    // EPS_SCF and EPS_EIGVAL 1e-8. Final MO| coefficients (12 decimals),
    // rows reordered within each shell from -l..l to 0,+1,-1,... .
    using namespace ATV;
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(4.);
    constexpr double xyz[][3] = {{2., 2., 2.}, {1.98, 2.78, 1.42}, {1.89, 1.26, 1.38}};
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i == 0 ? 8 : 1;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }

    cpu::gpw::internal::GapwKs problem(frame, 600);
    const auto occupied = atv_test::Reference::load<cpu::linalg::RealMatrix>("gapw_water_4a");
    const auto density = cpu::linalg::build_density_matrix(occupied, 5, 24, 2.);
    const auto& overlap = problem.overlap_matrix();
    ASSERT_EQ(density.shape(), overlap.shape());
    cpu::linalg::RealMatrix fock;
    // ENERGY| Total FORCE_EVAL (Ha) and the two independent electron counts.
    EXPECT_NEAR(problem.evaluate(density, fock), -76.33651430127036, 1e-5);
    EXPECT_NEAR(std::inner_product(density.begin(), density.end(), overlap.begin(), 0.), 10., 1e-6);
    EXPECT_NEAR(problem.population(), 10., 1e-6);

    // MO| Eigenvalue [a.u.]. The error range bounds every pairwise splitting
    // independently of the periodic potential zero.
    constexpr std::array levels = {-18.673253849585, -0.841890373896, -0.390048928532, -0.251893503669,
                                   -0.170107773621};
    ASSERT_EQ(problem.electrons(), 2 * static_cast<int>(levels.size()));
    const auto [energies, orbitals] = cpu::linalg::diagonalize_fock_generalized(fock, overlap);
    std::array<double, levels.size()> errors{};
    for (std::size_t i = 0; i < levels.size(); ++i)
        errors[i] = energies(i) - levels[i];
    const auto [low, high] = std::ranges::minmax(errors);
    EXPECT_LE(high - low, 1e-5);
}
