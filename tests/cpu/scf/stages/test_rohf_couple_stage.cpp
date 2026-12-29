#include "atomiverse/cpu/scf/stages/rohf_couple_stage.h"
#include "cpu/driver/driver_test_helpers.h"
#include "cpu/scf/stages/scf_stage_test_helpers.h"
#include <gtest/gtest.h>
#include <xtensor-blas/xlinalg.hpp>

using namespace ATV;
using namespace ATV::cpu::scf;

TEST(RohfCoupleStage, LaunchMatchesSixProjectorTermsForFractionalGuess)
{
    const RealMatrix s = {{1., .2}, {.2, 1.}};
    const RealMatrix a = {{.8, .1}, {.1, .4}};
    const RealMatrix b = {{.6, -.1}, {-.1, .2}};
    RealMatrix fa = {{-2., .3}, {.3, .1}};
    RealMatrix fb = {{-1., .4}, {.4, .5}};
    RealMatrix raw_a;
    RealMatrix raw_b;
    RealMatrix total;
    using xt::linalg::dot;
    const RealMatrix c = dot(b, s);
    const RealMatrix o = dot(RealMatrix(a - b), s);
    const RealMatrix v = xt::eye<double>(2) - dot(a, s);
    const RealMatrix f = .5 * (fa + fb);
    auto block = [](const RealMatrix& l, const RealMatrix& m, const RealMatrix& r) {
        return dot(xt::transpose(l), dot(m, r));
    };
    const RealMatrix half =
        .5 * (block(c, f, c) + block(o, f, o) + block(v, f, v)) + block(o, fb, c) + block(o, fa, v) + block(v, f, c);
    RohfCoupleStage stage(s, a, b, fa, fb, raw_a, raw_b, total);
    cpu::Context rt;
    cpu::Frame fr = atv_test::make_trivial_frame();
    stage.build(cpu::BuildContext{rt, fr});
    stage.launch(atv_test::scf::at_stage(rt, fr, ATV::scf::Phase::mix));
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            EXPECT_NEAR(fa(i, j), half(i, j) + half(j, i), 1e-14);
            EXPECT_EQ(fb(i, j), fa(i, j));
            EXPECT_EQ(total(i, j), a(i, j) + b(i, j));
        }
    }
}
