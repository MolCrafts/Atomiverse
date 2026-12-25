/// @file tests/cuda/potentials/test_pair_lj_cut_tip4p_cut.cu
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_tip4p_cut.h"
#include "atomiverse/cuda/potentials/pair_lj_cut_tip4p_cut.cuh"
#include "cuda/potentials/pair_energy_term_helpers.h"
#include "cuda/potentials/radial_helpers.h"

using namespace ATV;
using namespace atv_test::potentials;

TEST(PairLJCutTip4pCut, BuildRejectsWrongHydrogenType) {
    auto f = lattice_frame();
    f.span(kAtom_type)[0] = 3;
    EXPECT_THROW(
        run_cuda(std::move(f),
                 cuda::PairLJCutTip4pCut{3, 2, .15, .9572, 1.8, .155, 3.15, 4}),
        std::invalid_argument);
}

TEST(PairLJCutTip4pCut,
     LaunchRedistributesPeriodicSiteForcesAndTalliesBothVirials) {
    cpu::Frame f(6);
    f.box = cpu::Box::cubic(12);
    constexpr double xyz[][3] = {{11.625, 5, 5},    {.25, 5.75, 5.125},
                                 {.25, 4.25, 4.75}, {2.75, 5.5, 5.25},
                                 {2.125, 5.25, 6},  {2.25, 5.625, 4.5}};
    constexpr int order[] = {4, 0, 2, 5, 3, 1};
    for (int i = 0; i < 6; ++i) {
        int t = order[i];
        f.span(kAtom_tag)[i] = t;
        f.span(kAtom_type)[i] = t % 3 ? 2 : 1;
        f.span(kAtom_mass)[i] = t % 3 ? 1 : 16;
        f.span(kAtom_charge)[i] = t % 3 ? .5 : -1;
        f.span(kAtom_x)[i] = xyz[t][0];
        f.span(kAtom_y)[i] = xyz[t][1];
        f.span(kAtom_z)[i] = xyz[t][2];
    }
    f.rebuild_tag_index(0, 6);
    for (int t : {0, 3}) {
        f.add_bond(t, t + 1, 0);
        f.add_bond(t, t + 2, 0);
    }
    f.build_special_list();
    constexpr double theta = 104.52 * units::kDegreeInRad;
    auto a = run_cpu(f, cpu::PairLJCutTip4pCut{1, 2, .15, .9572, theta, .155,
                                               3.15365, 4.5, 3}
                            .set_special_bonds(.25, .5, 0));
    auto b =
        run_cuda(std::move(f), cuda::PairLJCutTip4pCut{1, 2, .15, .9572, theta,
                                                       .155, 3.15365, 4.5, 3}
                                   .set_special_bonds(.25, .5, 0));
    expect_only_term(b, a, kEnergyPair, kParity);
    radial::check(a.meta.get(kEnergy), b.meta.get(kEnergy));
    for (int i = 0; i < 6; ++i)
        radial::check(a.meta.get(kStress)[i], b.meta.get(kStress)[i]);
    const int n = a.nlocal();
    ASSERT_EQ(n, b.nlocal());
    b.clear_tag_index();
    b.rebuild_tag_index(0, n);
    const auto& index = b.meta.get(cpu::kTagIndex);
    for (int i = 0; i < n; ++i) {
        const int j = index.at(a.span(kAtom_tag)[i]);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            radial::check(a.span(key)[i], b.span(key)[j]);
    }
}
