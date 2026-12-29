/// @file tests/cuda/potentials/test_pair_coul_cut.cu
#include "atomiverse/cpu/potentials/pair_coul_cut.h"
#include "atomiverse/cuda/potentials/pair_coul_cut.cuh"
#include "cuda/potentials/pair_energy_term_helpers.h"
#include <gtest/gtest.h>

using namespace ATV;
using namespace atv_test::potentials;

TEST(PairCoulCut, ConstructorRejectsNonpositiveCutoff) { EXPECT_THROW(cuda::PairCoulCut{0}, std::invalid_argument); }

TEST(PairCoulCut, SetCoulombConstantRejectsNonpositiveOverride)
{
    EXPECT_THROW(cuda::PairCoulCut{kCut}.set_coulomb_constant(0), std::invalid_argument);
}

TEST(PairCoulCut, BuildRejectsUnresolvedBonds)
{
    auto f = lattice_frame();
    f.reserve_topology(1, 0, 0, 3);
    f.add_bond(0, 1, 0);
    auto scaled = cuda::PairCoulCut{kCut};
    scaled.set_special_bonds(0, 1, 1);
    EXPECT_THROW(run_cuda(std::move(f), std::move(scaled)), std::invalid_argument);
}

TEST(PairCoulCut, LaunchScalesChainWithExplicitConstant)
{
    auto f = lattice_frame();
    // Bend the chain around one lattice face so both 1-3 diagonals
    // and the 1-4 edge fall inside the cutoff along with the bonds.
    f.add_bond(0, 1, 0);
    f.add_bond(1, 5, 0);
    f.add_bond(5, 4, 0);
    f.build_special_list();
    auto pair = cpu::PairCoulCut{kCut};
    pair.set_special_bonds(0, .5, .75);
    pair.set_coulomb_constant(2);
    const auto c = run_cpu(f, std::move(pair));
    auto pair2 = cuda::PairCoulCut{kCut};
    pair2.set_special_bonds(0, .5, .75);
    pair2.set_coulomb_constant(2);
    const auto g = run_cuda(std::move(f), std::move(pair2));
    expect_only_term(g, c, kEnergyPair, kParity);
}
