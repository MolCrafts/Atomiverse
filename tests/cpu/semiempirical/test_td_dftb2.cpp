/// @file tests/cpu/semiempirical/test_td_dftb2.cpp
/// @brief Unit tests of `DFTB2::td_casida()` (cpu/semiempirical/td_dftb2.h).

#include "../../../src/cpu/semiempirical/td_dftb.h"

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2.h"
#include "atomiverse/cpu/semiempirical/td_dftb2.h"

#include "cpu/semiempirical/dftb2_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/wrapped_molecule.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(DFTB2, TdCasidaUsesRestrictedFullResponse)
{
    auto f = qm::make_h2();
    DFTB2 d = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster});
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    const auto t = d.td_casida(f, 1, TdDftbChannel::triplet);
    ASSERT_EQ(t.n_pair, 1);
    const double gap = t.ks_gap_ev.at(0);
    const double q = t.transition_charge.at(0);
    EXPECT_NEAR(t.transition_charge.at(1), -q, 1e-10);
    EXPECT_GT(std::abs(q), 0.5);
    // Two equal on-site contributions, W_ss(H) = -0.072 Ha.
    const double k = -0.072 * units::kHartreeInEv * 2 * q * q;
    EXPECT_NEAR(t.casida_ev2.at(0), gap * (gap + 4 * k), 1e-12);
}

TEST(DFTB2, TdCasidaNormalizesLengthDipoleAndStrength)
{
    auto f = qm::make_h2(0.74);
    DFTB2 d = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster});
    const auto s = d.td_casida(f, 1);
    const double dipole =
        0.74 * std::abs(s.transition_charge.at(0)) * std::sqrt(2 * s.ks_gap_ev.at(0) / s.energy_ev.at(0));
    const auto& mu = s.transition_dipole;
    EXPECT_NEAR(std::hypot(mu.at(0), mu.at(1), mu.at(2)), dipole, 1e-12);
    const double au = dipole * units::kAngstromInBohr;
    EXPECT_NEAR(s.oscillator_strength.at(0), (2.0 / 3.0) * s.energy_ev.at(0) * units::kEvInHartree * au * au, 1e-12);
}

TEST(DFTB2, TdCasidaOfAWrappedMoleculeEqualsTheWholeOne)
{
    const cpu::Frame whole = atv_test::at_cell_corner(qm::make_h2());
    cpu::Frame wrapped = whole;
    cpu::md::wrap_owned(wrapped, wrapped.nlocal());
    for (const auto boundary : {DftbBoundary::cluster, DftbBoundary::lattice})
    {
        const DFTB2 d = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, boundary});
        const auto expected = d.td_casida(whole, 1);
        const auto got = d.td_casida(wrapped, 1);
        EXPECT_GT(expected.oscillator_strength.at(0), 0.1);
        EXPECT_NEAR(got.energy_ev.at(0), expected.energy_ev.at(0), 1e-9);
        EXPECT_NEAR(got.oscillator_strength.at(0), expected.oscillator_strength.at(0), 1e-9);
    }
}

TEST(RealCasida, SolveRealCasidaProjectsOnlyTheFrontierPair)
{
    // Two spectator orbitals flank an S-orthonormal pair (1,1)/√3 and
    // (1,-1) at overlap 1/2. Mulliken charges are ±1/√3. For F = I eV
    // and D = 3 eV the sole squared root is 3² + 4 × 3 × 2/3 = 17 eV².
    constexpr double c = std::numbers::inv_sqrt3;
    const cpu::linalg::RealMatrix overlap = {{1., 0., 0., 0.}, {0., 1., .5, 0.}, {0., .5, 1., 0.}, {0., 0., 0., 1.}};
    const cpu::linalg::RealMatrix coefficients = {
        {1., 0., 0., 0.}, {0., c, 1., 0.}, {0., c, -1., 0.}, {0., 0., 0., 1.}};
    const cpu::linalg::RealVector eps = {-1., 0., 3., 5.};
    const std::vector<double> kernel{1., 0., 0., 1.};
    TdDftbResult result;
    result.n_atoms = 2;
    cpu::semiempirical::internal::select_casida_pairs(result, 1, 2, 4, 1, 1);
    cpu::semiempirical::internal::solve_real_casida(result, 1, qm::make_h2(), {0, 2, 4}, overlap, coefficients, eps,
                                                    kernel);
    EXPECT_NEAR(result.transition_charge.at(0), c, 1e-12);
    EXPECT_NEAR(result.transition_charge.at(1), -c, 1e-12);
    EXPECT_NEAR(result.energy_ev.at(0), std::sqrt(17.), 1e-12);
}

TEST(RealCasida, SolveRealCasidaRejectsZeroMode)
{
    // S = 2I makes the two columns S-orthonormal. With Q = (1/2, -1/2),
    // D = 1 eV and F = -I/2 eV, D² + 4 D Q F Qᵀ is exactly zero.
    const cpu::linalg::RealMatrix overlap = {{2., 0.}, {0., 2.}};
    const cpu::linalg::RealMatrix coefficients = {{0.5, 0.5}, {0.5, -0.5}};
    const cpu::linalg::RealVector eps = {0., 1.};
    const std::vector<double> kernel{-0.5, 0., 0., -0.5};
    TdDftbResult result;
    result.n_atoms = 2;
    result.n_pair = 1;
    result.pair_occ = {0};
    result.pair_virt = {1};
    qm::expect_throw_has<std::runtime_error>(
        [&] {
            cpu::semiempirical::internal::solve_real_casida(result, 1, qm::make_h2(), {0, 1, 2}, overlap, coefficients,
                                                            eps, kernel);
        },
        {"non-positive Casida root"});
}

TEST(CasidaRoots, ConstructorSelectsLowestEigenpairsByChannel)
{
    using cpu::semiempirical::internal::CasidaRoots;
    TdDftbResult response;
    response.n_pair = 3;
    // The coupled block has eigenvalues 1 and 9. The isolated mode lies between them.
    const std::vector<double> matrix{5, 0, 4, 0, 4, 0, 4, 0, 5};
    response.casida_ev2 = matrix;
    for (auto channel : {TdDftbChannel::singlet, TdDftbChannel::triplet})
    {
        response.channel = channel;
        const CasidaRoots first(response, 1);
        ASSERT_EQ(first.lambda.size(), 1u);
        EXPECT_NEAR(first.lambda.front(), 1, 1e-11);
        EXPECT_EQ(first.vectors.size(), channel == TdDftbChannel::singlet ? 3u : 0u);
        const CasidaRoots low(response, 2);
        EXPECT_EQ(response.casida_ev2, matrix);
        ASSERT_EQ(low.lambda.size(), 2u);
        EXPECT_NEAR(low.lambda[0], 1, 1e-11);
        EXPECT_NEAR(low.lambda[1], 4, 1e-11);
        if (channel == TdDftbChannel::triplet)
        {
            EXPECT_TRUE(low.vectors.empty());
            continue;
        }
        ASSERT_EQ(low.vectors.size(), 6u);
        // Eigenvector signs are arbitrary.
        const auto& v = low.vectors;
        EXPECT_NEAR(std::abs(v[0]), std::sqrt(0.5), 1e-11);
        EXPECT_NEAR(v[1], 0, 1e-11);
        EXPECT_NEAR(v[2], -v[0], 1e-11);
        EXPECT_NEAR(v[3], 0, 1e-11);
        EXPECT_NEAR(std::abs(v[4]), 1, 1e-11);
        EXPECT_NEAR(v[5], 0, 1e-11);
    }
}

TEST(DFTB2, TdCasidaRejectsTripletWithoutSpinConstants)
{
    auto f = qm::make_h2();
    DFTB2 d{DftbSkSet::MioSketch, DftbBoundary::cluster};
    qm::expect_throw_has<std::invalid_argument>([&] { d.td_casida(f, 1, TdDftbChannel::triplet); },
                                                {"spin constants", "set_spin(basis_data::kDftbSpinConstantsPbeHa)"});
}

TEST(DFTB2, TdCasidaRejectsShellResolvedSpin)
{
    auto f = qm::make_h2();
    DFTB2 d{DftbSkSet::MioSketch, DftbBoundary::cluster};
    d.set_spin(basis_data::kDftbSpinConstantsPbeHa, /*shell_resolved=*/true);
    qm::expect_throw_has<std::runtime_error>([&] { d.td_casida(f, 1, TdDftbChannel::triplet); }, {"shell-resolved"});
}
