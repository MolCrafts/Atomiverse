#include "atomiverse/cpu/potentials/ewald_2d.h"
#include "atomiverse/cuda/potentials/ewald_2d.cuh"
#include "cuda/potentials/pair_energy_term_helpers.h"

using namespace ATV;
using namespace atv_test::potentials;

TEST(Ewald2D, LaunchMatchesCpuAcrossPlanarAndOpenBoundaries) {
    const auto c = run_cpu(lattice_frame(), cpu::Ewald2D{kAlpha, kCut});
    const auto g = run_cuda(lattice_frame(), ATV::cuda::Ewald2D{kAlpha, kCut});
    expect_only_term(g, c, kEnergyPair, kParity);
    auto compare = [](double actual, double expected) {
        EXPECT_NEAR(actual, expected,
                    atv_test::tolerance<ATV::cuda::force_t>(
                        1e-9 * std::abs(expected), 64));
    };
    compare(g.meta.get(kEnergy), c.meta.get(kEnergy));
    compare(g.meta.get(kEnergyPair), c.meta.get(kEnergyPair));
    for (int d = 0; d < 6; ++d)
        compare(g.meta.get(kStress)[d], c.meta.get(kStress)[d]);
    for (int i = 0; i < c.nlocal(); ++i) {
        int j = 0;
        while (j < g.nlocal() && g.span(kAtom_tag)[j] != c.span(kAtom_tag)[i])
            ++j;
        ASSERT_LT(j, g.nlocal());
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            compare(g.span(key)[j], c.span(key)[i]);
    }
}
