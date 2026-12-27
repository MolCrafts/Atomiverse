#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/path/internal/neb.h"
#include <gtest/gtest.h>

namespace {
using namespace ATV;

TEST(EvaluatedBand, RunPreservesTransverseGradientBeforeMove) {
    cpu::Frame initial(2);
    units::annotate(initial, "metal");
    initial.box = cpu::Box::cubic(20);
    for (int i = 0; i < 2; ++i) {
        initial.span(kAtom_tag)[i] = i + 1;
        initial.span(kAtom_mass)[i] = 1;
        initial.span(kAtom_x)[i] = initial.span(kAtom_y)[i] =
            initial.span(kAtom_z)[i] = 0;
    }
    initial.rebuild_tag_index(0, 2);
    initial.add_bond(1, 2, 0);
    // Only atom 2 moves along the path. Atom 1 retains the entire
    // transverse gradient -4q(q²-1), q = r-2, including the low bit.
    constexpr double r = 2.5999999999999974;
    initial.span(kAtom_x)[1] = r - 0.25;
    auto end = initial;
    end.span(kAtom_x)[1] = r + 0.25;
    cpu::LinearInterpolation expansion(end, 3);
    cuda::internal::EvaluatedBand band;
    band.run(initial, expansion, {{0, 2, -2, 0, 1}}, false, 2, false, 0, 1e-8,
             0.05, 2, 1);
    if constexpr (cuda::kPrecisionMode == cuda::PrecisionMode::Double) {
        EXPECT_EQ(band.x[9], r);
        EXPECT_EQ(band.g[6], 1.536000000000001);
    } else {
        EXPECT_NEAR(band.x[9], r, 2e-7);
        EXPECT_NEAR(band.g[6], 1.536, 2e-6);
    }
    EXPECT_EQ(band.g[9], 0.);
}
} // namespace
