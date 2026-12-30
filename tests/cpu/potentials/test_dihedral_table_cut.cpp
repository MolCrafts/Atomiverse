#include "atomiverse/cpu/potentials/dihedral_table_cut.h"
#include <gtest/gtest.h>
#include <limits>
#include <numbers>

using namespace ATV;
namespace
{
constexpr double pi = std::numbers::pi;
struct DihedralTableCut : testing::Test
{
    cpu::Frame frame{4};
    cpu::Context ctx;
    // Unit bonds +x,+y,+z. Both bends and the signed torsion are pi/2.
    void SetUp() override
    {
        frame.box = cpu::Box::cubic(16);
        frame.rebuild_tag_index(0, 4);
        frame.add_dihedral(0, 1, 2, 3, 0);
        for (int i = 0; i < 4; ++i)
        {
            frame.span(kAtom_x)[i] = static_cast<double>(i > 0);
            frame.span(kAtom_y)[i] = static_cast<double>(i > 1);
            frame.span(kAtom_z)[i] = static_cast<double>(i > 2);
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
        }
    }
};

TEST_F(DihedralTableCut, ConstructorRejectsInvalidTapers)
{
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<std::vector<double>> x = {{0, 1}};
    EXPECT_THROW(cpu::DihedralTableCut(x, x, {{}}, 4, {}, {0}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::DihedralTableCut(x, x, {{}}, 4, {1}, {0, 1}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::DihedralTableCut(x, x, {{}}, 4, {1}, {0}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::DihedralTableCut(x, x, {{}}, 4, {nan}, {0}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::DihedralTableCut(x, x, {{}}, 4, {1}, {-1}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::DihedralTableCut(x, x, {{}}, 4, {1}, {1}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::DihedralTableCut(x, x, {{}}, 4, {1}, {0}, {4}), std::invalid_argument);
    EXPECT_THROW(cpu::DihedralTableCut(x, x, {{}}, 4, {1}, {0}, {nan}), std::invalid_argument);
    EXPECT_THROW(cpu::DihedralTableCut(x, x, {{}}, 4, {1}, {0}, {1e-200}), std::invalid_argument);
    EXPECT_THROW(cpu::DihedralTableCut(x, x, {{}}, 4, {1}, {0}, {1}, true), std::invalid_argument);
}

TEST_F(DihedralTableCut, LaunchRejectsMismatchedTableCount)
{
    // The frame uses only type zero. A missing taper must fail before any tuple is evaluated.
    const std::vector<std::vector<double>> rows = {{0, 1, 2}, {0, 1, 2}};
    for (bool spline : {false, true})
    {
        cpu::DihedralTableCut term{{{0, pi}}, {{3, 3}}, {{}}, 4, {1}, {0}, {pi}};
        cpu::DihedralTable& base = term;
        base = cpu::DihedralTable(rows, rows, {{}, {}}, 4, spline);
        term.build({ctx, frame});
        EXPECT_THROW(term.launch({ctx, frame, 0, 0}), std::runtime_error);
        term.destroy({ctx, frame});
    }
}

TEST_F(DihedralTableCut, LaunchRetainsBendSlopeAtSingleZero)
{
    // g(pi/2)=0, g'(pi/2)=-16/pi. The other bend is at onset,
    // so U g' g = -96/pi. The reversed geometry isolates the second bend.
    for (bool reverse : {false, true})
    {
        frame.span(kAtom_y)[0] = reverse ? 1 : 0;
        frame.span(kAtom_y)[3] = reverse ? 1 : 0;
        cpu::DihedralTableCut term{{{0, pi}}, {{3, 3}}, {{}}, 4, {2}, {pi / 4}, {pi / 2}};
        term.build({ctx, frame});
        term.launch({ctx, frame, 0, 0, false, false});
        EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 0);
        EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[reverse ? 5 : 3], 0);
        term.launch({ctx, frame, 0, 0, false, true});
        const double magnitude = 96 / pi;
        const double end_force = reverse ? magnitude : -magnitude;
        EXPECT_NEAR(frame.meta.get(kStress)[reverse ? 5 : 3], magnitude, 1e-13);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[reverse ? 3 : 0], 0);
        term.launch({ctx, frame, 0, 0, true, false});
        EXPECT_NEAR(frame.span(kAtom_fy)[reverse ? 3 : 0], end_force, 1e-13);
        EXPECT_NEAR(frame.meta.get(kStress)[reverse ? 5 : 3], magnitude, 1e-13);
        term.destroy({ctx, frame});
    }
}

TEST_F(DihedralTableCut, LaunchVanishesAtDoubleZero)
{
    cpu::DihedralTableCut term{{{0, pi}}, {{3, 3}}, {{1, 1}}, 4, {2}, {pi / 4}, {pi / 2}};
    term.build({ctx, frame});
    term.launch({ctx, frame, 0, 0});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 0);
    for (const auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < 4; ++i)
            EXPECT_DOUBLE_EQ(frame.span(key)[i], 0);
    }
    term.destroy({ctx, frame});
}

TEST_F(DihedralTableCut, LaunchPreservesSignedTorqueAtOnset)
{
    // phi=pi/2 with orthogonal outer directions. Each bend is at onset, so the
    // two orientations add U K² and T K², with zero bend derivatives.
    frame.add_dihedral(3, 2, 1, 0, 1);
    cpu::DihedralTableCut term{{{0, pi}, {0, pi}}, {{3, 3}, {2, 2}}, {{1, 1}, {-2, -2}}, 4, {2, .5},
                               {pi / 2, pi / 2},   {pi, pi}};
    term.build({ctx, frame});
    term.launch({ctx, frame, 0, 0, false, false});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyDihedral), 12.5);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 0);
    term.launch({ctx, frame, 0, 1});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], -3.5);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[3], 3.5);
    term.destroy({ctx, frame});
}

TEST_F(DihedralTableCut, LaunchRegularizesOnlyTorsionNearPlanarity)
{
    // Both bends are pi/2, so g=3/4 and g'=-1/pi. With sin(phi)=5e-8,
    // the sine floor halves the torsion projection but leaves U g g' unchanged.
    frame.span(kAtom_x)[3] = 0;
    frame.span(kAtom_z)[3] = 5e-8;
    cpu::DihedralTableCut term{{{0, pi}}, {{3, 3}}, {{2, 2}}, 4, {1}, {0}, {pi}};
    term.build({ctx, frame});
    term.launch({ctx, frame, 0, 0});
    EXPECT_NEAR(frame.span(kAtom_fz)[0], -0.5625, 1e-14);
    EXPECT_NEAR(frame.span(kAtom_fy)[0], -2.25 / pi, 1e-14);
    term.destroy({ctx, frame});
}

TEST_F(DihedralTableCut, LaunchOmitsUndefinedTorsion)
{
    frame.span(kAtom_x)[0] = 1;
    frame.span(kAtom_y)[0] = -1;
    cpu::DihedralTableCut term{{{0, pi}}, {{3, 3}}, {{1, 1}}, 4, {2}, {0}, {pi}};
    term.build({ctx, frame});
    term.launch({ctx, frame, 0, 0});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], 0);
    term.destroy({ctx, frame});
}
} // namespace
