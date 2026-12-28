#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/path/mecp.h"
#include <cmath>
#include <functional>
#include <gtest/gtest.h>

#include "../../support/model_surfaces.h"

namespace
{
using namespace ATV;

class MECP : public testing::Test
{
  public:
    cpu::Frame frame{2};
    cpu::path::MECP method{1e-8, 1e-8, 2};
    double tangent = 0, normal = 1;
    bool reject = false;
    using Surface = std::function<void(cpu::Frame&)>;
    void mount(const Surface& a = {}, const Surface& b = {})
    {
        auto surface = [this](cpu::Frame& f, double sign) {
            double x = f.span(kAtom_x)[0];
            double y = f.span(kAtom_y)[0];
            f.meta.get(kEnergy) = 2 * x + tangent * y + sign * (normal * x - 1) / 2 + (reject && x != 0 ? 100. : 0.);
            f.span(kAtom_fx)[0] = -2 - sign * normal / 2;
            f.span(kAtom_fy)[0] = -tangent;
            f.span(kAtom_fz)[0] = 0;
            f.span(kAtom_fx)[1] = f.span(kAtom_fy)[1] = f.span(kAtom_fz)[1] = 0;
        };
        method.surface_a().set_evaluator(atv_test::FrameFunction{a ? a : [surface](cpu::Frame& f) { surface(f, 1); }});
        method.surface_b().set_evaluator(atv_test::FrameFunction{b ? b : [surface](cpu::Frame& f) { surface(f, -1); }});
    }
};

TEST_F(MECP, ConstructorRejectsInvalidParameters)
{
    EXPECT_THROW(cpu::path::MECP(NAN), std::invalid_argument);
    EXPECT_THROW(cpu::path::MECP(1., 0), std::invalid_argument);
    EXPECT_THROW(cpu::path::MECP(1., 1., -1), std::invalid_argument);
    EXPECT_THROW(cpu::path::MECP(1., 1., 1., 0), std::invalid_argument);
    EXPECT_THROW(cpu::path::MECP(1., 1., 1., 8, -1), std::invalid_argument);
}

TEST_F(MECP, RunCorrectsGapWithParallelGradientsOnLastUpdate)
{
    mount();
    ASSERT_EQ(method.run(frame, 1), 1);
    EXPECT_TRUE(method.converged());
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], -2);
}
TEST_F(MECP, RunProjectsTangentAndRequiresBothResiduals)
{
    mount();
    frame.span(kAtom_x)[0] = 1;
    tangent = .5;
    EXPECT_EQ(method.run(frame, 1), 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_y)[0], -.5);
    EXPECT_DOUBLE_EQ(method.projected_force_norm(), .5);
    EXPECT_EQ(method.stop_reason(), "max_iter");
}
TEST_F(MECP, RunExcludesFixedReaction)
{
    frame.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    frame.span(minimizer::kAtomFixed)[0] = 1;
    frame.span(minimizer::kAtomFixed)[1] = 0;
    mount({}, [](cpu::Frame& f) {
        f.meta.get(kEnergy) = .5 - f.span(kAtom_x)[1];
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            std::fill_n(f.span(key).data(), 2, 0.);
        f.span(kAtom_fx)[1] = 1;
    });
    EXPECT_EQ(method.run(frame, 1), 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], 0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[1], 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], -1.25);
}
TEST_F(MECP, RunIsolatesTheFrameFromItsSurfaces)
{
    frame.span(kAtom_vx)[0] = 7;
    int calls = 0;
    mount([&](cpu::Frame& f) {
        ++calls;
        EXPECT_EQ(f.meta.get(kEnergyPair), 0);
        f.span(kAtom_vx)[0] = 42;
        f.meta.get(kEnergyPair) = 42;
        f.meta.get(kEnergy) = 2.5 * f.span(kAtom_x)[0] - .5;
        f.span(kAtom_fx)[0] = -2.5;
    });
    ASSERT_EQ(method.run(frame, 1), 1);
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(frame.span(kAtom_vx)[0], 7);
    EXPECT_EQ(frame.meta.get(kEnergyPair), 0);
}
TEST_F(MECP, RunRequiresAnEvaluatorOnBothSurfaces)
{
    method.surface_a().set_evaluator(atv_test::FrameFunction{[](cpu::Frame&) {}});
    EXPECT_THROW(method.run(frame, 0), std::runtime_error);
}
TEST_F(MECP, RunReportsSingularNormal)
{
    mount();
    normal = 0;
    EXPECT_EQ(method.run(frame, 1), 0);
    EXPECT_EQ(method.stop_reason(), "singular");
}
TEST_F(MECP, RunPreservesAcceptedPointWhenBacktrackingFails)
{
    mount();
    reject = true;
    EXPECT_EQ(method.run(frame, 1), 0);
    EXPECT_EQ(method.stop_reason(), "line_search_failed");
    EXPECT_EQ(frame.span(kAtom_x)[0], 0);
    EXPECT_DOUBLE_EQ(method.gap(), -1);
    EXPECT_EQ(method.rejected_trials(), 32);
    EXPECT_DOUBLE_EQ(method.projected_force_norm(), 0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], -2);
}
} // namespace
