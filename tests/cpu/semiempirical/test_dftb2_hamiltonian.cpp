/// @file tests/cpu/semiempirical/test_dftb2_hamiltonian.cpp
/// @brief Unit tests of the pair sums of DFTB2 (src/cpu/semiempirical/dftb2_hamiltonian.cpp).

#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include "cpu/semiempirical/dftb2_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(DFTB2, ForcesRejectsUnsupportedElement)
{
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 26; // Fe
    f.box = cpu::Box::cubic(10.0);
    f.meta.get(kEnergy) = 0;
    DFTB2 dftb{DftbSkSet::MioSketch};
    EXPECT_THROW(dftb.calc_forces(f), std::runtime_error);
}

TEST(DFTB2, RunIncludesRepulsiveImagesForLattices)
{
    auto f = qm::make_h2(0.74);
    f.box = cpu::Box::cubic(1.48);
    DFTB2 cluster = qm::one_cycle(DFTB2{DftbSkSet::MioSketch, DftbBoundary::cluster});
    cluster.calc_energy(f);
    const double isolated = cluster.last_e_rep();
    DFTB2 lattice = qm::one_cycle(DFTB2{DftbSkSet::MioSketch});
    lattice.calc_energy(f);
    // Only the central bond and its equal-length image lie within 2.08 bohr.
    ASSERT_GT(std::abs(isolated), 1e-6);
    EXPECT_NEAR(lattice.last_e_rep(), 2 * isolated, 1e-12);
}
