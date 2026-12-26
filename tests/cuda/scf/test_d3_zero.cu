#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/scf/d3_zero.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/scf/d3_zero.cuh"
#include "cuda/precision_helpers.h"
#include <cmath>
#include <gtest/gtest.h>

namespace {
using namespace ATV;

TEST(D3Zero, LaunchMatchesCpuAcrossDirectedTiles) {
    cpu::Evaluate host;
    cuda::Evaluate device(true, false);
    host.set_units("metal");
    device.set_units("metal");
    host.set_evaluator(cpu::scf::D3Zero{1, 0.722, 1.217, 1, 8, 12});
    device.set_neighbor(cuda::NeighborList{7, 0.5});
    device.set_evaluator(cuda::scf::D3Zero{1, 0.722, 1.217, 1, 8, 12});
    host.build();
    device.build();
    constexpr int n = 37;
    cpu::Frame a(n), b(n);
    for (auto* f : {&a, &b}) {
        f->box = cpu::Box::cubic(100);
        for (int i = 0; i < n; ++i) {
            f->span(kAtom_tag)[i] = i + 1;
            f->span(kAtom_atomic_number)[i] = i % 3 == 0 ? 8 : 1;
            f->span(kAtom_x)[i] = 1.125 * (i % 7);
            f->span(kAtom_y)[i] = 1.25 * (i / 7);
            f->span(kAtom_z)[i] = 0.25 * ((i * i) % 11);
        }
    }
    host.run(a);
    device.run(b);
    // Binary-exact inputs. Reduced precision includes fixed-point encoding.
    auto check = [](double ref, double actual) {
        EXPECT_NEAR(actual, ref,
                    atv_test::tolerance<cuda::force_t>(
                        ref == 0 ? 1e-14 : std::abs(ref) * 1e-9, 0.00001));
    };
    ASSERT_LT(a.meta.get(kEnergy), 0);
    check(a.meta.get(kEnergy), b.meta.get(kEnergy));
    for (int i = 0; i < n; ++i)
        for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
            check(a.span(k)[i], b.span(k)[i]);
}

TEST(D3Zero, LaunchRejectsCoincidentAtomsEvenWithoutForces) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(100);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_atomic_number)[i] = 6;
        for (auto k : {kAtom_x, kAtom_y, kAtom_z})
            f.span(k)[i] = 0;
    }
    cuda::Evaluate eval(false, false);
    eval.set_units("metal");
    eval.set_neighbor(cuda::NeighborList{32, 0.5});
    eval.set_evaluator(cuda::scf::D3Zero{});
    eval.build();
    EXPECT_THROW(eval.run(f), std::runtime_error);
}

TEST(D3Zero, BuildRejectsInsufficientCoverage) {
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(100);
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_atomic_number)[0] = 6;
    for (auto k : {kAtom_x, kAtom_y, kAtom_z})
        f.span(k)[0] = 0;
    cuda::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cuda::NeighborList{20, 0.5});
    eval.set_evaluator(cuda::scf::D3Zero{});
    eval.build();
    EXPECT_THROW(eval.run(f), std::invalid_argument);
}
} // namespace
