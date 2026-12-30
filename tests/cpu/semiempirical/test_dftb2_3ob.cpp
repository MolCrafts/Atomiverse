/// @file tests/cpu/semiempirical/test_dftb2_3ob.cpp
/// @brief Unit tests of DFTB2 on the 3ob set (src/cpu/semiempirical/dftb2_3ob.cpp).

#include <gtest/gtest.h>
#include <limits>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"

#include "cpu/semiempirical/dftb2_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(DFTB2, CalcEnergyOfThreeObH2IsTheTwoOrbitalSolution)
{
    // Two equal s orbitals: ε = (e_s + h) / (1 + s), doubly occupied, no charge transfer.
    auto f = qm::make_h2(0.74);
    const double r = 0.74 * units::kAngstromInBohr;
    const auto& h = internal::element_3ob(1);
    cpu::linalg::RealMatrix hop = xt::zeros<double>({1, 1});
    cpu::linalg::RealMatrix overlap = xt::zeros<double>({1, 1});
    internal::fill_sk_block_3ob(h, h, 1, 1, r, 0, 0, r, hop, overlap, 0, 0);
    const double band = 2 * (h.e_s + hop(0, 0)) / (1 + overlap(0, 0));
    const double repulsion = internal::rep_3ob(internal::pair_3ob(1, 1), r);
    DFTB2 d = qm::one_cycle(DFTB2{DftbSkSet::ThreeOb, DftbBoundary::cluster});
    d.calc_energy(f);
    EXPECT_NEAR(d.last_e_band(), band * units::kHartreeInEv, 1e-10);
    EXPECT_NEAR(d.last_e_scc(), 0, 1e-12);
    EXPECT_NEAR(d.last_energy(), (band + repulsion) * units::kHartreeInEv, 1e-10);
}

TEST(DFTB2, CalcEnergyRejectsInvalidThreeObElectronCounts)
{
    // H2 has two valence electrons and room for four electrons in the singlet basis.
    auto f = qm::make_h2(0.74);
    for (int charge : {1, 4, -4, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()})
    {
        DFTB2 d{DftbSkSet::ThreeOb, DftbBoundary::cluster, charge};
        EXPECT_THROW(d.calc_energy(f), std::runtime_error);
    }
}
