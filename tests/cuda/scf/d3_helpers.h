#pragma once
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cuda/driver/backend.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "cuda/precision_helpers.h"
#include <cmath>
#include <gtest/gtest.h>

namespace atv_test
{
template <class Host, class Device>
void check_d3_tiles(double s6, double s8, double radius1, double radius2, double cn_cutoff, double pair_cutoff)
{
    using namespace ATV;
    cpu::Evaluate host;
    cuda::Evaluate device(true, false);
    host.set_units("metal");
    device.set_units("metal");
    host.set_evaluator(Host{s6, s8, radius1, radius2, cn_cutoff, pair_cutoff});
    device.set_neighbor(cuda::NeighborList{7, 0.5});
    device.set_evaluator(Device{s6, s8, radius1, radius2, cn_cutoff, pair_cutoff});
    host.build();
    device.build();
    // Five copies span a full energy block and a partial block. The
    // minimum gap (7.5 Å) exceeds both cutoffs, so each copy retains
    // the original 37-atom forces and contributes the same energy.
    constexpr int group = 37;
    constexpr int n = 5 * group;
    cpu::Frame a(n);
    cpu::Frame b(n);
    for (auto* f : {&a, &b})
    {
        f->box = cpu::Box::cubic(100);
        for (int i = 0; i < n; ++i)
        {
            const int j = i % group;
            const int row = j / 7;
            const int copy = i / group;
            f->span(kAtom_tag)[i] = i + 1;
            f->span(kAtom_atomic_number)[i] = j % 3 == 0 ? 8 : 1;
            f->span(kAtom_x)[i] = 1.125 * (j % 7);
            f->span(kAtom_y)[i] = 1.25 * row;
            f->span(kAtom_z)[i] = 10.0 * copy + 0.25 * ((j * j) % 11);
        }
    }
    host.run(a);
    device.run(b);
    // Binary-exact inputs. Reduced precision includes fixed-point encoding.
    auto check = [](double ref, double actual) {
        EXPECT_NEAR(actual, ref, atv_test::tolerance<cuda::force_t>(ref == 0 ? 1e-14 : std::abs(ref) * 1e-9, 0.00001));
    };
    ASSERT_LT(a.meta.get(kEnergy), 0);
    check(a.meta.get(kEnergy), b.meta.get(kEnergy));
    for (int i = 0; i < n; ++i)
    {
        for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
            check(a.span(k)[i], b.span(k)[i]);
    }
}

template <class Method>
void check_d3_energy_requests()
{
    using namespace ATV;
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(100);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_atomic_number)[i] = 6;
        f.span(kAtom_x)[i] = 3.0 * i;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
    }
    constexpr double seed = 1.0;
    f.meta.get(kEnergy) = seed;
    cuda::Backend backend;
    backend.init();
    backend.materialize(f);
    auto& runtime = backend.context();
    runtime.units = units::from_style("metal");
    auto& frame = backend.frame();
    Method method;
    cuda::NeighborList list{32, 0.5};
    list.build({runtime, frame});
    method.build({runtime, frame});
    cuda::LaunchContext ctx{runtime, frame, 0, 0};
    list.launch(ctx);
    ctx.forces_requested = false;
    ctx.energy_requested = true;
    method.launch(ctx);
    backend.retrieve(f);
    const double first = f.meta.get(kEnergy);
    EXPECT_LT(first, seed);
    ctx.energy_requested = false;
    method.launch(ctx);
    backend.retrieve(f);
    EXPECT_EQ(f.meta.get(kEnergy), first);
    ctx.energy_requested = true;
    method.launch(ctx);
    backend.retrieve(f);
    EXPECT_NEAR(f.meta.get(kEnergy), 2 * first - seed, 1e-14);
    method.destroy({runtime, frame});
    list.destroy({runtime, frame});
    backend.shutdown();
}

} // namespace atv_test
