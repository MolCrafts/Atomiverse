/// @file tests/cpu/semiempirical/test_td_dftb2_kmesh.cpp
/// @brief Bloch transition charges and the full vertical excitation space.
#include "../../../src/cpu/semiempirical/td_dftb2_kmesh.h"

#include <cmath>
#include <complex>

#include <gtest/gtest.h>

#include "cpu/semiempirical/dftb2_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;
namespace qm = atv_test::semiempirical;
namespace mesh = ATV::cpu::semiempirical::internal::dftb2;

TEST(DFTB2, TdCasidaIncludesBothMembersOfFoldedPair)
{
    // DFTB+ 26.1 mio-1-1 C2, x=(0,1.20) Å, box 2.70 x 18 x 18 Å, 3x1x1,
    // 0 K, SCC and Ewald 1e-12. From eigenvec.bin, results.tag and WriteHS
    // neutral charge probes: eig(D²+4 X†γX), X=sqrt(wD)Q (Niehaus PRB 63, 085108).
    auto frame = qm::make_h2(1.20);
    frame.span(kAtom_atomic_number)[0] = frame.span(kAtom_atomic_number)[1] = 6;
    frame.box = cpu::Box::orthorhombic(2.70, 18, 18);
    auto method = qm::one_cycle(DFTB2{DftbSkSet::MioSketch});
    method.set_convergence(1e-12);
    method.set_ewald(10, 1e-12);
    method.set_k_points({.mesh = {3, 1, 1}});
    const auto result = method.td_casida(frame, 8);
    EXPECT_EQ(result.n_pair, 48);
    for (int i = 0; i < 7; ++i)
        EXPECT_NEAR(result.energy_ev.at(i), 7.32925073394, 1e-4);
    EXPECT_NEAR(result.energy_ev.at(7), 7.82223233623, 1e-4);
}

TEST(DFTB2, TdCasidaCapsUnfoldedPairsBeforeSampling)
{
    auto frame = qm::make_h2();
    DFTB2 method{DftbSkSet::MioSketch};
    method.set_k_points({.mesh = {513, 1, 1}});
    qm::expect_throw_has<std::runtime_error>([&] { method.td_casida(frame, 1); }, {"dense cap"});
}

struct TwoBands
{
    mesh::SccResult gs;
    mesh::BlochOrbitals orbitals;
    TdDftbResult result;
    ATV::cpu::semiempirical::internal::GammaLattice gamma{2, 10., 1e-10};

    TwoBands()
    {
        gs.n_occ = 1;
        gs.kpts = {{{-0.25, 0, 0}, 0.5}, {{0.25, 0, 0}, 0.5}};
        const double c = std::sqrt(0.5);
        const mesh::CplxMatrix C = {{c, c}, {c, -c}};
        const mesh::CplxMatrix S = {{1., 0.}, {0., 1.}};
        orbitals = {{C, C}, {S, S}, {{0, 2}, {0, 2}}};
        result.n_pair = 2;
        result.n_atoms = 2;
        result.channel = TdDftbChannel::triplet;
        result.pair_occ = {0, 0};
        result.pair_virt = {1, 1};
    }
};

TEST(BlochCasida, OrbitalPhaseTransformsOnlyOffDiagonalCoupling)
{
    auto [gs, orbitals, result, gamma] = TwoBands{};
    // Q=(1,-1)/2, D=2, w=1/2, W=-1/4. One dark root, one shifted by -1 eV².
    const mesh::Cplx phase{0, 1};
    for (int mu = 0; mu < 2; ++mu)
        orbitals.coefficients[1](mu, 1) *= phase;
    mesh::solve_bloch_casida(result, 2, 1, gs, orbitals, {0, 1, 2}, gamma, {-0.25, -0.25});
    const auto& q = result.bloch_transition_charge;
    EXPECT_NEAR(std::abs(q.at(2) - 0.5 * phase), 0., 1e-14);
    EXPECT_NEAR(std::abs(q.at(2) + q.at(3)), 0., 1e-14);
    const auto& matrix = result.bloch_casida_ev2;
    EXPECT_NEAR(std::abs(matrix.at(1) + 0.5 * phase), 0., 1e-14);
    EXPECT_EQ(matrix.at(2), std::conj(matrix.at(1)));
    EXPECT_NEAR(result.energy_ev.at(0), std::sqrt(3.), 1e-14);
    EXPECT_NEAR(result.energy_ev.at(1), 2., 1e-14);
}

TEST(BlochCasida, RejectsOverlappingBandsEvenWithPositiveVerticalGaps)
{
    auto [gs, orbitals, result, gamma] = TwoBands{};
    orbitals.energies_ev[1] = {-3, -1};
    qm::expect_throw_has<std::runtime_error>(
        [&] { mesh::solve_bloch_casida(result, 1, 1, gs, orbitals, {0, 1, 2}, gamma, {-0.25, -0.25}); },
        {"indirect gap"});
}

TEST(BlochCasida, RejectsUnstableTriplet)
{
    auto [gs, orbitals, result, gamma] = TwoBands{};
    qm::expect_throw_has<std::runtime_error>(
        [&] { mesh::solve_bloch_casida(result, 1, 1, gs, orbitals, {0, 1, 2}, gamma, {-2., -2.}); }, {"non-positive"});
}
} // namespace
