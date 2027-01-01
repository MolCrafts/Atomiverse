// Test the example's constrained steps without running a converged solve.
#include <gtest/gtest.h>

#include "rhf.h"

namespace curves
{
TEST(HydrogenDiazene, PhysicalFockReproducesZeroCoreAndTrialDensities)
{
    // PySCF 2.15.1 neutral singlet STO-3G, S10 row 5 (angstrom), no symmetry.
    // RHF.get_fock(dm=P) and energy_tot(dm=P) after two unmixed MINAO cycles.
    // Allow 1e-8 Ha for integral and complete-basis diagonalization error.
    const auto frame = examples::molecule(molecule_atoms(diazene[4]), 60);
    RHF seed{BasisSet::STO3G, 0, energy_tol, 2};
    seed.set_threads(1);
    seed.set_diis(0);
    RealMatrix s;
    const auto initial = seed.initial_density(frame, &s);
    ASSERT_EQ(initial.shape(0), 12U);
    seed.calc_energy(frame);
    ASSERT_EQ(seed.iterations(), 2);
    const auto& det = seed.determinant();
    const auto& levels = det.orbital_energies(alpha);
    EXPECT_NEAR(levels(0), -15.329887866096032, 1e-8);
    EXPECT_NEAR(levels(1), -15.328898235856514, 1e-8);
    RHF step{BasisSet::STO3G, 0, energy_tol, 1};
    step.set_threads(1);
    step.set_diis(0);
    const auto check = [&](const RealMatrix& p, double energy, double diagonal, double coupling) {
        const auto f = physical_fock(step, frame, s, p);
        EXPECT_NEAR(step.energy(), energy, 1e-8);
        EXPECT_NEAR(f(1, 1) / s(1, 1), diagonal, 1e-8);
        EXPECT_NEAR(f(0, 5) / std::sqrt(s(0, 0) * s(5, 5)), coupling, 1e-8);
        const auto& c = step.determinant().coefficients(alpha);
        const auto& eps = step.determinant().orbital_energies(alpha);
        const RealMatrix sc = dot(s, c);
        EXPECT_LT(xt::norm_l2(dot(f, c) - sc * eps)(), 1e-10);
    };
    check(xt::zeros<double>({12, 12}), 31.049789696474505, -27.826214447375193, 3.069903960926352);
    check(linalg::build_density_matrix(det.coefficients(alpha), 2, 12, 2), -70.30160347189948, -22.861407164923833,
          2.2817532136550396);
    check(det.density_total(), -108.4178436943402, -15.358077547101015, 0.47889086840450856);
}

TEST(HydrogenDiazene, CoulombExchangeMatchesUnmixedFockDifference)
{
    const auto frame = examples::molecule(molecule_atoms(diazene[13]), 60);
    RHF step{BasisSet::STO3G, 0, energy_tol, 1};
    step.set_threads(1);
    step.set_diis(0);
    RealMatrix s;
    const auto p = step.initial_density(frame, &s);
    const auto h = physical_fock(step, frame, s, xt::zeros<double>(p.shape()));
    const auto f = physical_fock(step, frame, s, p);
    const auto response = coulomb_exchange(*step.result_handle().shells);
    const linalg::RealVector flat = xt::flatten(p);
    const auto g = dot(response, flat);
    EXPECT_LT(xt::norm_l2(f - h - xt::reshape_view(g, p.shape()))(), 1e-9);
}

TEST(HydrogenDiazene, ExtrapolateRemovesDependentHistory)
{
    const RealMatrix identity = xt::eye<double>(2);
    const RealMatrix error = {{0, 1}, {-1, 0}};
    std::deque<Iteration> pairs{{identity, error}, {2 * identity, error}};
    const auto result = extrapolate(pairs);
    EXPECT_EQ(pairs.size(), 1U);
    EXPECT_EQ(xt::norm_l2(result - 2 * identity)(), 0);
}
} // namespace curves
