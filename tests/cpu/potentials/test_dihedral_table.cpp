#include "atomiverse/cpu/potentials/dihedral_table.h"
#include <gtest/gtest.h>
#include <limits>
#include <numbers>

using namespace ATV;
namespace {
constexpr double pi = std::numbers::pi;

class DihedralTable : public testing::Test {
  protected:
    cpu::Frame frame{4};
    cpu::Context ctx;
    cpu::DihedralTable table{
        {{0, pi}, {0, pi}}, {{2, 0}, {2, 0}}, {{2, 2}, {}}, 4};
    void SetUp() override {
        frame.box = cpu::Box::cubic(16);
        frame.rebuild_tag_index(0, 4);
        frame.add_dihedral(0, 1, 2, 3, 0);
        for (int i = 0; i < 4; ++i) {
            frame.span(kAtom_x)[i] = i > 0;
            frame.span(kAtom_y)[i] = i > 1;
            frame.span(kAtom_z)[i] = i > 2;
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] =
                frame.span(kAtom_fz)[i] = 0;
        }
        table.build({ctx, frame});
    }
    void TearDown() override { table.destroy({ctx, frame}); }
};

TEST_F(DihedralTable, ConstructorRejectsInvalidSamples) {
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    for (auto x :
         {std::vector<double>{0, 0}, {1, 0}, {0, 2 * pi}, {0, nan}, {1}})
        EXPECT_THROW(cpu::DihedralTable({x}, {{1, 2}}, {{}}, 4),
                     std::invalid_argument);
    EXPECT_THROW(cpu::DihedralTable({{0, 1}}, {{1, 2}}, {{}}, 2),
                 std::invalid_argument);
    EXPECT_THROW(cpu::DihedralTable({{0, 1}}, {{1, nan}}, {{}}, 4),
                 std::invalid_argument);
    EXPECT_THROW(cpu::DihedralTable({{0, 1}}, {{1, 2}}, {{nan, 1}}, 4),
                 std::invalid_argument);
    EXPECT_THROW(cpu::DihedralTable({{0, 1}}, {{1, 2}}, {{1}}, 4),
                 std::invalid_argument);
    EXPECT_THROW(cpu::DihedralTable({{0, 1, 2, 3}}, {{0, 1, 2, 3}},
                                    {{10, 10, 10, 10}}, 4),
                 std::invalid_argument);
}

TEST_F(DihedralTable, ConstructorPreservesKnotsStraddlingZero) {
    frame.span(kAtom_x)[3] = 0;
    frame.span(kAtom_z)[3] = 0;
    for (double h : {1e-6, 1e-9, 1e-12, 1e-16}) {
        cpu::DihedralTable narrow({{-h, h, pi}}, {{0, 2, 1}}, {{}}, 360);
        narrow.build({ctx, frame});
        frame.meta.get(kEnergyDihedral) = 0;
        narrow.launch({ctx, frame, 0, 0});
        EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyDihedral), 1) << h;
        narrow.destroy({ctx, frame});
    }
}

TEST_F(DihedralTable,
       LaunchAccumulatesIndependentTorqueAndCenteredDifferences) {
    // At pi/2 the second type has torque (2-0)/pi. Reversal preserves phi.
    frame.add_dihedral(3, 2, 1, 0, 1);
    table.launch({ctx, frame, 0, 0});
    const double torque = 2 + 2 / pi;
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 2);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyDihedral), 2);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], -torque);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[1], torque);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[2], -torque);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[3], torque);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[4], torque);
}

TEST_F(DihedralTable, LaunchInterpolatesClosingCellAndHonorsOutputRequests) {
    // -pi/4, halfway between the last grid point and zero.
    frame.span(kAtom_x)[3] = 0;
    frame.span(kAtom_z)[3] = 15;
    table.launch({ctx, frame, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 1.5);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 0);
    EXPECT_NEAR(frame.meta.get(kStress)[0], 1, 1e-14);
    table.launch({ctx, frame, 0, 1, true, false});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], -2);
    EXPECT_NEAR(frame.meta.get(kStress)[0], 1, 1e-14);
}

TEST_F(DihedralTable, LaunchDifferentiatesPeriodicEnergySpline) {
    cpu::DihedralTable spline({{0, pi / 2, pi, 3 * pi / 2}}, {{2, 1, 0, 1}},
                              {{}}, 4, true);
    spline.build({ctx, frame});
    spline.launch({ctx, frame, 0, 0});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyDihedral), 1);
    EXPECT_NEAR(frame.span(kAtom_fz)[0], -3 / pi, 1e-14);
    spline.destroy({ctx, frame});
}

TEST_F(DihedralTable, LaunchRejectsNonfiniteAngleBeforeIndexing) {
    frame.span(kAtom_z)[3] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(table.launch({ctx, frame, 0, 0}), std::runtime_error);
}

TEST_F(DihedralTable, LaunchRejectsInvalidTopology) {
    frame.span(kAtom_num_dihedral)[1] = -1;
    EXPECT_THROW(table.launch({ctx, frame, 0, 0}), std::runtime_error);
    frame.span(kAtom_num_dihedral)[1] = 1;
    frame.span(kAtom_dihedral_type)(1, 0) = 2;
    EXPECT_THROW(table.launch({ctx, frame, 0, 0}), std::runtime_error);
    frame.span(kAtom_dihedral_type)(1, 0) = 0;
    frame.span(kAtom_dihedral_atom)(1, 0) = 77;
    EXPECT_THROW(table.launch({ctx, frame, 0, 0}), std::runtime_error);
}
} // namespace
