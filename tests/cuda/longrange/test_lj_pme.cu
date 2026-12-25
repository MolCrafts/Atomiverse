#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/longrange/lj_pme.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/longrange/lj_pme.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "cuda/precision_helpers.h"
#include <gtest/gtest.h>

namespace ATV {
TEST(PairLJPME, RespaTermMatchesCpuForEachSplit) {
    using namespace longrange;
    for (auto part : {LJPart::real, LJPart::full, LJPart::reciprocal}) {
        const std::vector<LJTypeCoeff> rows = {{0, 0, 1., 1.}};
        cpu::PairLJPME host(rows, 3., .5, {8, 8, 8}, 5, LJMix::geometric, part);
        cuda::PairLJPME gpu(rows, 3., .5, {8, 8, 8}, 5, LJMix::geometric, part);
        EXPECT_EQ(gpu.respa_term(), host.respa_term());
    }
}

TEST(PairLJPME, LaunchMatchesCpuWithExcludedAndScaledPairs) {
    using namespace longrange;
    const std::vector<LJTypeCoeff> rows = {
        {0, 0, .7, 1.1}, {1, 1, 1.3, .95}, {0, 1, 1.6, 1.05}};
    const std::array<int, 3> mesh = {15, 16, 17};
    const std::array<double, 3> special = {0, 0, .5};
    for (auto part : {LJPart::real, LJPart::reciprocal, LJPart::full}) {
        cpu::Frame host(5), gpu(5);
        for (auto* f : {&host, &gpu}) {
            f->box = cpu::Box::orthorhombic(12, 13, 14);
            for (int i = 0; i < 5; ++i) {
                f->span(kAtom_tag)[i] = i + 1;
                f->span(kAtom_mass)[i] = 1;
                f->span(kAtom_type)[i] = i % 2;
                f->span(kAtom_x)[i] = i == 4 ? 11.1 : .4 + 1.2 * i;
                f->span(kAtom_y)[i] = 1.2 + .3 * i;
                f->span(kAtom_z)[i] = 3.1 + .4 * (i % 3);
            }
            f->clear_tag_index();
            f->rebuild_tag_index(0, 5);
            for (int i = 1; i <= 3; ++i)
                f->add_bond(i, i + 1, 0);
            f->build_special_list();
        }
        cpu::Evaluate ref;
        ref.set_neighbor(cpu::md::NeighborList<>{5., .3});
        ref.set_evaluator(cpu::PairLJPME{rows, 5., .67, mesh, 5,
                                         LJMix::geometric, part, special});
        ref.build();
        ref.run(host);
        cuda::Evaluate eval;
        eval.set_neighbor(cuda::NeighborList{5., .3});
        eval.set_evaluator(cuda::PairLJPME{rows, 5., .67, mesh, 5,
                                           LJMix::geometric, part, special});
        eval.build();
        eval.run(gpu);
        auto check = [](double actual, double expected) {
            // FP32 coordinate rounding is amplified by the r^-12 term
            // and subtraction of the bare attraction in the exceptions.
            const double tol = atv_test::tolerance<cuda::force_t>(
                expected == 0 ? 1e-12 : 1e-9 * std::abs(expected),
                160 * std::max(1., std::abs(expected)));
            EXPECT_NEAR(actual, expected, tol);
        };
        check(gpu.meta.get(kEnergy), host.meta.get(kEnergy));
        check(gpu.meta.get(kEnergyPair), host.meta.get(kEnergyPair));
        for (int d = 0; d < 6; ++d)
            check(gpu.meta.get(kStress)[d], host.meta.get(kStress)[d]);
        for (int i = 0; i < 5; ++i) {
            const int j =
                host.meta.get(cpu::kTagIndex).at(gpu.span(kAtom_tag)[i]);
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                check(gpu.span(key)[i], host.span(key)[j]);
        }
    }
}
} // namespace ATV
