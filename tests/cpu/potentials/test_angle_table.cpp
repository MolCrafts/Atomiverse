#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/angle_table.h"
#include <cmath>
#include <gtest/gtest.h>

namespace {
using namespace ATV;
class AngleTable : public ::testing::Test {
  protected:
    cpu::Frame f{3};
    cpu::Context ctx;
    void SetUp() override {
        f.box = cpu::Box::cubic(10);
        for (int i = 0; i < 3; ++i) {
            f.span(kAtom_tag)[i] = i;
            f.span(kAtom_x)[i] = i == 0 ? 3 : 0;
            f.span(kAtom_y)[i] = i == 2 ? 4 : 0;
            f.span(kAtom_z)[i] = 0;
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        f.rebuild_tag_index(0, 3);
        f.add_angle(0, 1, 2, 0);
        f.meta.get(kStress).fill(0);
    }
};

TEST_F(AngleTable, ConstructorRejectsMalformedTables) {
    using Rows = std::vector<std::vector<double>>;
    Rows x{{0, 180}}, e{{1, 2}}, q{{0, 0}};
    EXPECT_THROW(cpu::AngleTable({}, {}, {}, 2), std::invalid_argument);
    EXPECT_THROW(cpu::AngleTable(x, e, {}, 2), std::invalid_argument);
    EXPECT_THROW(cpu::AngleTable(x, e, q, 1), std::invalid_argument);
    EXPECT_THROW(cpu::AngleTable(x, e, q, 2, "nearest"), std::invalid_argument);
    EXPECT_THROW(cpu::AngleTable(x, {{1}}, q, 2), std::invalid_argument);
    EXPECT_THROW(cpu::AngleTable({{0, 179}}, e, q, 2), std::invalid_argument);
    EXPECT_THROW(cpu::AngleTable({{1, 180}}, e, q, 2), std::invalid_argument);
    EXPECT_THROW(cpu::AngleTable({{0, 0, 180}}, {{1, 2, 3}}, {{0, 0, 0}}, 2),
                 std::invalid_argument);
    EXPECT_THROW(cpu::AngleTable({{NAN, 180}}, e, q, 2), std::invalid_argument);
    for (const Rows& knots :
         {Rows{{-5e-11, 0, 180}}, Rows{{0, 180, 180 + 5e-11}}})
        EXPECT_THROW(cpu::AngleTable(knots, {{1, 2, 3}}, {{0, 0, 0}}, 2),
                     std::invalid_argument);
    EXPECT_THROW(cpu::AngleTable(x, e, {{NAN, 0}}, 2), std::invalid_argument);
    EXPECT_THROW(cpu::AngleTable(x, e, {{1e308, 0}}, 2), std::invalid_argument);
    EXPECT_THROW(cpu::AngleTable(x, e, q, 3, "spline",
                                 {std::array<double, 2>{INFINITY, 0}}),
                 std::invalid_argument);
    EXPECT_THROW(
        cpu::AngleTable(x, e, q, 3, "linear", {std::nullopt, std::nullopt}),
        std::invalid_argument);
}

TEST_F(AngleTable, LaunchUsesSignedForceIndependentOfEnergy) {
    const double q = units::pi / 180 * 12;
    cpu::AngleTable angle({{0, 180}}, {{7, 7}}, {{q, q}}, 2);
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, true, false});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyAngle), 7);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], -4);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], -3);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 3);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[1], 4);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], 0);
}

TEST_F(AngleTable, LaunchAccumulatesVirialWithoutWritingForces) {
    const double q = -units::pi / 180 * 12;
    cpu::AngleTable angle({{0, 90, 180}}, {{1, 2, 3}}, {{0, q, 0}}, 3,
                          "spline");
    angle.build({ctx, f});
    angle.launch({ctx, f, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 2);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[3], 12);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[0], 0);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 0);
}

TEST_F(AngleTable, LaunchCoversBothEndsOfTwoPointSpline) {
    cpu::AngleTable angle({{0, 180}}, {{1, 5}}, {{0, 0}}, 2, "spline");
    angle.build({ctx, f});
    f.span(kAtom_y)[2] = 0;
    f.span(kAtom_x)[2] = 1;
    angle.launch({ctx, f, 0, 0, false, false});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 1);
    f.span(kAtom_x)[2] = -1;
    angle.launch({ctx, f, 1, 0, true, true});
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), 6);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 0);
}

TEST_F(AngleTable, LaunchPreservesExactZeroAtInteriorKnot) {
    for (int points : {5, 9, 13, 51, 83, 101}) {
        SCOPED_TRACE(points);
        for (const auto* mode : {"linear", "spline"}) {
            SCOPED_TRACE(mode);
            cpu::AngleTable angle({{0, 90, 180}}, {{1.1, 0, 2.1}},
                                  {{0.02, 0, -0.02}}, points, mode);
            angle.build({ctx, f});
            angle.launch({ctx, f, 0, 0, true, true});
            EXPECT_EQ(f.meta.get(kEnergyAngle), 0);
            EXPECT_EQ(f.meta.get(kEnergy), 0);
            for (int i = 0; i < 3; ++i) {
                EXPECT_EQ(f.span(kAtom_fx)[i], 0);
                EXPECT_EQ(f.span(kAtom_fy)[i], 0);
                EXPECT_EQ(f.span(kAtom_fz)[i], 0);
            }
            angle.destroy({ctx, f});
        }
    }
}

TEST_F(AngleTable, LaunchPreservesExactZeroAtFoldedAngle) {
    f.span(kAtom_y)[2] = 0;
    f.span(kAtom_x)[2] = 1;
    for (const auto* mode : {"linear", "spline"}) {
        SCOPED_TRACE(mode);
        cpu::AngleTable angle({{5e-11, 90, 180}}, {{0, 0.2, 1.1}},
                              {{0.02, 0, -0.02}}, 181, mode);
        angle.build({ctx, f});
        angle.launch({ctx, f, 0, 0, true, true});
        EXPECT_EQ(f.meta.get(kEnergyAngle), 0);
        EXPECT_EQ(f.meta.get(kEnergy), 0);
        angle.destroy({ctx, f});
    }
}

TEST_F(AngleTable, LaunchPreservesExactZeroAtStraightAngle) {
    cpu::AngleTable angle({{0, 90, 180}}, {{1.1, 0.2, 0}}, {{0.02, 0.005, 0}},
                          13, "spline");
    angle.build({ctx, f});
    f.span(kAtom_y)[2] = 0;
    f.span(kAtom_x)[2] = -4;
    angle.launch({ctx, f, 0, 0, true, true});
    EXPECT_EQ(f.meta.get(kEnergyAngle), 0);
    EXPECT_EQ(f.meta.get(kEnergy), 0);
}

TEST_F(AngleTable, LaunchRejectsInvalidTopologyAndZeroLegs) {
    cpu::AngleTable angle({{0, 180}}, {{1, 2}}, {{0, 0}}, 2);
    angle.build({ctx, f});
    f.span(kAtom_num_angle)[1] = f.meta.get(kAnglePerAtom) + 1;
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
    f.span(kAtom_num_angle)[1] = 1;
    f.span(kAtom_angle_type)(1, 0) = 1;
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
    f.span(kAtom_angle_type)(1, 0) = 0;
    f.span(kAtom_angle_atom)(1, 0) = 42;
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
    angle.destroy({ctx, f});
    f.span(kAtom_angle_atom)(1, 0) = 0;
    f.span(kAtom_x)[0] = 10;
    angle.build({ctx, f});
    EXPECT_THROW(angle.launch({ctx, f, 0, 0}), std::runtime_error);
}
} // namespace
