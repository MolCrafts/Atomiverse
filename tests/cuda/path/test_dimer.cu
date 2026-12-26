#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/dimer.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/path/dimer.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include <gtest/gtest.h>

namespace {
using namespace ATV;
constexpr bool fp64 = cuda::kPrecisionMode == cuda::PrecisionMode::Double;

TEST(Dimer, ConstructorRejectsInvalidSearchParameters) {
    EXPECT_THROW(cuda::path::Dimer(.01, .03, 0), std::invalid_argument);
    EXPECT_THROW(cuda::path::Dimer(.01, .03, 1, NAN), std::invalid_argument);
}

TEST(Dimer, RunRejectsNonfinitePosition) {
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_mass)[0] = 1;
    cuda::path::Dimer d;
    d.use_inverted_harmonic();
    f.span(kAtom_x)[0] = NAN;
    EXPECT_THROW(d.run(f, 1), std::domain_error);
}

TEST(Dimer, RunRestoresPhysicalPlanarSaddle) {
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_x)[0] = .15;
    f.span(kAtom_y)[0] = .20;
    cuda::path::Dimer d(.01, .03);
    d.use_inverted_harmonic(2, 2);
    ASSERT_EQ(d.run(f, 1), 1);
    EXPECT_FALSE(d.converged());
    double tol = fp64 ? 1e-12 : 1e-6;
    EXPECT_NEAR(f.span(kAtom_x)[0], .132, tol);
    EXPECT_NEAR(f.span(kAtom_y)[0], .176, tol);
    EXPECT_NEAR(f.span(kAtom_fx)[0], -.264, tol);
    EXPECT_NEAR(f.span(kAtom_fy)[0], .352, tol);
    EXPECT_NEAR(f.meta.get(kEnergy), -.013552, tol);
    EXPECT_NEAR(d.max_force(), .44, tol);
    d.f_tol = .45;
    EXPECT_EQ(d.run(f, INT_MAX), 1);
    EXPECT_TRUE(d.converged());
    EXPECT_NEAR(f.meta.get(kEnergy), -.013552, tol);
}

TEST(Dimer, RunMatchesCpuAfterRotationsAndNeighborRebuilds) {
    cpu::Frame ref(2);
    ref.box = cpu::Box::cubic(20);
    for (int i = 0; i < 2; ++i) {
        ref.span(kAtom_tag)[i] = 2 - i;
        ref.span(kAtom_mass)[i] = 1;
        ref.span(kAtom_type)[i] = 0;
        ref.span(kAtom_x)[i] = 4 + i * 1.2;
        ref.span(kAtom_y)[i] = 4 + i * .5;
        ref.span(kAtom_z)[i] = 4 + i * .3;
    }
    cpu::Frame gpu = ref;
    cpu::Evaluate eval;
    eval.set_neighbor(cpu::md::NeighborList<>{2.5, .01, 1, 0, true});
    eval.set_evaluator(cpu::PairLJCut{1, 1, 2.5});
    eval.build();
    cpu::path::Dimer cpu_search(.04, .03, 1, 1e-4, .01, 42);
    cpu_search.set_force_fn([&](cpu::Frame& f) { eval.run(f); });
    cuda::path::Dimer search(.04, .03, 1, 1e-4, .01, 42);
    search.set_neighbor(cuda::NeighborList{2.5, .01});
    search.set_evaluator(cuda::PairLJCut{1, 1, 2.5});
    ASSERT_EQ(cpu_search.run(ref, 2), 2);
    ASSERT_EQ(search.run(gpu, 2), 2);
    EXPECT_EQ(search.converged(), cpu_search.converged());
    auto compare = [](double actual, double expected) {
        EXPECT_NEAR(actual, expected,
                    (fp64 ? 1e-9 : 2e-4) * std::abs(expected));
    };
    compare(search.max_force(), cpu_search.max_force());
    compare(gpu.meta.get(kEnergy), ref.meta.get(kEnergy));
    for (int k = 0; k < 6; ++k)
        compare(gpu.meta.get(kStress)[k], ref.meta.get(kStress)[k]);
    for (int i = 0; i < 2; ++i) {
        EXPECT_EQ(gpu.span(kAtom_tag)[i], ref.span(kAtom_tag)[i]);
        for (auto key :
             {kAtom_x, kAtom_y, kAtom_z, kAtom_fx, kAtom_fy, kAtom_fz})
            compare(gpu.span(key)[i], ref.span(key)[i]);
    }
}
} // namespace
