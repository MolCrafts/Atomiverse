#include "atomiverse/cpu/potentials/pair_damped_coulomb.h"
#include "atomiverse/cuda/potentials/pair_damped_coulomb.cuh"
#include "radial_helpers.h"

using namespace ATV;

namespace
{
void bond(cpu::Frame& f)
{
    f.rebuild_tag_index(0, 2);
    f.add_bond(0, 1, 0);
    f.build_special_list();
}
} // namespace

TEST(PairCoulDSF, LaunchMatchesCpuWithExcludedBondAndIsolatedCharges)
{
    auto scaled = cpu::PairCoulDSF{.32, 3};
    scaled.set_special_bonds(0, 1, 1);
    auto scaled2 = cuda::PairCoulDSF{.32, 3};
    scaled2.set_special_bonds(0, 1, 1);
    radial::compare(std::move(scaled), std::move(scaled2), bond);
}

TEST(PairCoulWolf, LaunchMatchesCpuWithFractionalBondAndIsolatedCharges)
{
    auto scaled = cpu::PairCoulWolf{.32, 3};
    scaled.set_special_bonds(.25, 1, 1);
    auto scaled2 = cuda::PairCoulWolf{.32, 3};
    scaled2.set_special_bonds(.25, 1, 1);
    radial::compare(std::move(scaled), std::move(scaled2), bond);
}
