#include "atomiverse/cpu/planewave/internal/paw_augmentation.h"
#include "atomiverse/cpu/planewave/internal/upf_reader.h"
#include "atomiverse/cpu/planewave/pw.h"
#include "support/data_path.h"
#include <gtest/gtest.h>
using namespace ATV::cpu::pw::internal;

TEST(PawAugmentation, ConstructorRecoversIntegratedOverlapAtZeroMomentum)
{
    // QE 7.6 ld1.x, embedded input of He.paw.UPF. PP_Q is the integrated
    // charge difference for each pair of s partial waves.
    PWSetup setup;
    setup.ions.species.push_back(
        std::make_shared<NcPotentialData>(read_paw_upf(atv_test::data_path("pw/He.paw.UPF").string())));
    setup.ions.positions.emplace_back(0, 0, 0);
    setup.ions.atom_species = {0};
    setup.gv0.g.emplace_back(0, 0, 0);
    ATV::cpu::pw::PWResult result;
    PawAugmentation aug(setup, result, true);
    const auto& q = aug.blocks()[0].q;
    EXPECT_NEAR(q[0], 0.1181215972977073, 1e-8);
    EXPECT_NEAR(q[1], 0.08444404059765369, 1e-8);
    EXPECT_NEAR(q[3], 0.060343404040968225, 1e-8);
    EXPECT_EQ(result.paw_density[0], (std::vector<double>{2., 0., 0.}));
}
