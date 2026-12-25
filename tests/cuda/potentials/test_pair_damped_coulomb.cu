#include "atomiverse/cpu/potentials/pair_damped_coulomb.h"
#include "atomiverse/cuda/potentials/pair_damped_coulomb.cuh"
#include "radial_helpers.h"

using namespace ATV;

namespace {
void bond(cpu::Frame& f) {
    f.rebuild_tag_index(0, 2);
    f.add_bond(0, 1, 0);
    f.build_special_list();
}
} // namespace

TEST(PairCoulDSF, LaunchMatchesCpuWithExcludedBondAndIsolatedCharges) {
    radial::compare(cpu::PairCoulDSF{.32, 3}.set_special_bonds(0, 1, 1),
                    cuda::PairCoulDSF{.32, 3}.set_special_bonds(0, 1, 1), bond);
}

TEST(PairCoulWolf, LaunchMatchesCpuWithFractionalBondAndIsolatedCharges) {
    radial::compare(cpu::PairCoulWolf{.32, 3}.set_special_bonds(.25, 1, 1),
                    cuda::PairCoulWolf{.32, 3}.set_special_bonds(.25, 1, 1),
                    bond);
}
