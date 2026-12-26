#pragma once
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "cuda/precision_helpers.h"
#include <cmath>
#include <gtest/gtest.h>

namespace atv_test {
template <class Host, class Device>
void check_d3_tiles(Host& host, Device& device) {
    using namespace ATV;
    host.build();
    device.build();
    constexpr int n = 165; // One full energy block and a partial block.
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

} // namespace atv_test
