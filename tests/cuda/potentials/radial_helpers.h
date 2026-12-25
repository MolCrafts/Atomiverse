#pragma once

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "cuda/precision_helpers.h"
#include <cmath>
#include <gtest/gtest.h>

namespace radial {
using namespace ATV;

template <class HostPair, class DevicePair>
void compare(HostPair host, DevicePair device,
             void (*prepare)(cpu::Frame&) = nullptr) {
    cpu::Evaluate cpu_eval;
    cuda::Evaluate gpu_eval;
    cpu_eval.set_units("metal");
    gpu_eval.set_units("metal");
    cpu_eval.set_neighbor(cpu::md::NeighborList<>{3, 0.3});
    gpu_eval.set_neighbor(cuda::NeighborList{3, 0.3});
    cpu_eval.set_evaluator_ref(host);
    gpu_eval.set_evaluator_ref(device);
    cpu_eval.build();
    gpu_eval.build();
    // Oblique image pair exercises all six virials. The last pass must
    // clear the derivative even with no interactions.
    for (double coupling : {0.25, 1., 0.5}) {
        if constexpr (requires { host.lambda; })
            host.lambda = device.lambda = coupling;
        cpu::Frame a(2), b(2);
        for (auto* f : {&a, &b}) {
            f->box = cpu::Box::cubic(12);
            for (int i = 0; i < 2; ++i) {
                f->span(kAtom_tag)[i] = i;
                f->span(kAtom_type)[i] = 0;
                f->span(kAtom_mass)[i] = 1;
                f->span(kAtom_charge)[i] = i ? -coupling : 1;
                f->span(kAtom_x)[i] = i ? (coupling == 0.5 ? 4 : 0.5) : 11.75;
                f->span(kAtom_y)[i] = 4 + i * 0.5;
                f->span(kAtom_z)[i] = 4 + i * 0.25;
            }
            if (prepare)
                prepare(*f);
        }
        cpu_eval.run(a);
        gpu_eval.run(b);
        auto check = [](double expected, double actual) {
            // FP32 force math includes high powers and cutoff subtraction.
            EXPECT_NEAR(actual, expected,
                        std::abs(expected)
                            * atv_test::tolerance<cuda::force_t>(1e-9, 128));
        };
        check(a.meta.get(kEnergy), b.meta.get(kEnergy));
        check(a.meta.get(kEnergyPair), b.meta.get(kEnergyPair));
        for (int i = 0; i < 2; ++i) {
            const int j =
                a.span(kAtom_tag)[i] == b.span(kAtom_tag)[i] ? i : 1 - i;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                check(a.span(key)[i], b.span(key)[j]);
        }
        for (int i = 0; i < 6; ++i)
            check(a.meta.get(kStress)[i], b.meta.get(kStress)[i]);
        if constexpr (requires { host.dU_dlambda(); })
            check(host.dU_dlambda(), device.dU_dlambda());
    }
}
} // namespace radial
