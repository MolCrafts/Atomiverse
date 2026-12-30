/// @file Analytic geometry assembly, without a self-consistency loop.
#include "atomiverse/cpu/gpw/internal/gapw_ks.h"
#include <gtest/gtest.h>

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
