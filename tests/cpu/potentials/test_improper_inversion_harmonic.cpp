#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/potentials/improper_inversion_harmonic.h"
#include "support/reference.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace
{
using namespace ATV;

constexpr double legs[4][3] = {{0, 0, 0}, {1.25, 0.375, -0.25}, {-0.5, 1.125, 0.5}, {0.25, -0.875, 0.75}};

void set_positions(cpu::Frame& sample, int mirror)
{
    sample.box = cpu::Box::cubic(12);
    for (int i = 0; i < 4; ++i)
    {
        sample.span(kAtom_x)[i] = sample.box.wrap_axis(11.75 + legs[i][0], 0);
        sample.span(kAtom_y)[i] = sample.box.wrap_axis(0.25 + legs[i][1], 1);
        sample.span(kAtom_z)[i] = sample.box.wrap_axis(11.625 + mirror * legs[i][2], 2);
    }
}

class ImproperInversionHarmonic : public ::testing::Test
{
    cpu::Frame frame{4};
    cpu::Context runtime;
    cpu::ImproperInversionHarmonic term{{3.75}, {17 * std::numbers::pi / 180}};

  protected:
    cpu::Frame& state() { return frame; }
    void launch(cpu::Frame& sample, bool forces = true, bool stress = true)
    {
        term.launch({runtime, sample, 0, 0, forces, stress});
    }

    void restart()
    {
        term.destroy({runtime, frame});
        term.build({runtime, frame});
    }

    void SetUp() override
    {
        // Unreflected 17-degree case in the reference sweep below.
        set_positions(frame, 1);
        frame.rebuild_tag_index(0, 4);
        frame.add_improper(0, 1, 2, 3, 0);
        term.build({runtime, frame});
    }
    void TearDown() override { term.destroy({runtime, frame}); }
};

TEST_F(ImproperInversionHarmonic, ConstructorRejectsInvalidTables)
{
    using Term = cpu::ImproperInversionHarmonic;
    EXPECT_THROW(Term({}, {}), std::invalid_argument);
    EXPECT_THROW(Term({1}, {0, 1}), std::invalid_argument);
    EXPECT_THROW(Term({std::numeric_limits<double>::infinity()}, {0}), std::invalid_argument);
    EXPECT_THROW(Term({1}, {std::numeric_limits<double>::quiet_NaN()}), std::invalid_argument);
}

using Pin = std::array<double, 20>;
constexpr TagInt tags[]{11, 23, 37, 41};

void check_inversion(const Pin& pin, int mirror, const std::array<TagInt, 3>& outer, int target, bool mixed,
                     int copies = 1)
{
    SCOPED_TRACE(::testing::Message() << mirror << ", " << ::testing::PrintToString(outer) << ", " << target << ", "
                                      << mixed << ", " << copies);
    cpu::Context ctx;
    cpu::Frame sample(4);
    set_positions(sample, mirror);
    for (int i = 0; i < 4; ++i)
        sample.span(kAtom_tag)[i] = tags[i];
    sample.rebuild_tag_index(0, 4);
    for (int i = 0; i < copies; ++i)
    {
        sample.add_improper(tags[0], outer[0], outer[1], outer[2], 0);
        if (mixed)
            sample.add_improper(tags[1], tags[0], tags[2], tags[3], 1);
    }
    constexpr TagInt order[]{tags[2], tags[0], tags[3], tags[1]};
    ASSERT_TRUE(sample.restore_import_order(order, 4));
    constexpr double degree = std::numbers::pi / 180;
    cpu::ImproperInversionHarmonic potential({3.75, 1.625}, {target * degree, 41 * degree});
    potential.build({ctx, sample});
    potential.launch({ctx, sample, 0, 0, true, true});
    potential.destroy({ctx, sample});

    Pin actual{sample.meta.get(kEnergy), sample.meta.get(kEnergyImproper)};
    auto net = Vec3::zeros();
    auto torque = Vec3::zeros();
    for (int i = 0; i < 4; ++i)
    {
        const int row = sample.meta.get(cpu::kTagIndex).at(tags[i]);
        const Vec3 force{sample.span(kAtom_fx)[row], sample.span(kAtom_fy)[row], sample.span(kAtom_fz)[row]};
        const Vec3 leg{legs[i][0], legs[i][1], mirror * legs[i][2]};
        net = net + force;
        torque = torque + leg.cross(force);
        for (int d = 0; d < 3; ++d)
            actual[2 + 3 * i + d] = force[d];
    }
    const auto& stress = sample.meta.get(kStress);
    for (int d = 0; d < 6; ++d)
        actual[14 + d] = stress[d];
    for (std::size_t col = 0; col < pin.size(); ++col)
    {
        const double expected = copies * pin[col];
        EXPECT_NEAR(actual[col], expected, std::min(1e-12, 1e-8 * std::abs(expected))) << "column " << col;
    }
    EXPECT_NEAR(net.norm(), 0, 1e-12);
    EXPECT_NEAR(torque.norm(), 0, 1e-12);
    EXPECT_NEAR(stress[0] + stress[1] + stress[2], 0, 1e-12);
}

// LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, atom_style molecular,
// pair_style zero 4, improper_style inversion/harmonic, periodic 12-cube.
// Rows follow mirror, lexicographic outer permutation, then target 0°, target
// 17°, or 17° plus the second type at 41°. IDs and types start at one there.
// run 0, thermo_modify norm no. Columns are pe, eimp, gather_atoms("f") by ID,
// then compute pressure NULL improper times volume (xx yy zz xy xz yz).
TEST_F(ImproperInversionHarmonic, LaunchMatchesAsymmetricInversion)
{
    const auto pins = atv_test::Reference::load<std::array<Pin, 36>>("improper_inversion_harmonic");
    std::size_t index = 0;
    for (int mirror : {1, -1})
    {
        std::array<TagInt, 3> outer{tags[1], tags[2], tags[3]};
        do
        {
            check_inversion(pins.at(index++), mirror, outer, 0, false);
            check_inversion(pins.at(index++), mirror, outer, 17, false);
            const auto& mixed = pins.at(index++);
            check_inversion(mixed, mirror, outer, 17, true);
            // Repeat the mixed pair to exercise shared atoms in a vector batch and its tail.
            check_inversion(mixed, mirror, outer, 17, true, 5);
        } while (std::ranges::next_permutation(outer).found);
    }
    EXPECT_EQ(index, pins.size());
}

TEST_F(ImproperInversionHarmonic, LaunchStressOnlyPreservesForces)
{
    state().span(kAtom_fx)[0] = 7;
    launch(state(), false, true);
    EXPECT_EQ(state().span(kAtom_fx)[0], 7);
    EXPECT_NEAR(state().meta.get(kStress)[3], -1.5865201290255326, 1e-12);
}

TEST_F(ImproperInversionHarmonic, LaunchEnergyOnlyResolvesReorderedRows)
{
    launch(state(), false, false);
    const TagInt order[]{2, 0, 3, 1};
    ASSERT_TRUE(state().restore_import_order(order, 4));
    launch(state(), false, false);
    EXPECT_NEAR(state().meta.get(kEnergy), 2 * 2.459084800959136, 1e-12);
    EXPECT_EQ(state().meta.get(kStress)[0], 0);
    EXPECT_EQ(state().span(kAtom_fx)[1], 0);
}

void expect_planar(const cpu::Frame& sample, double expected)
{
    // Use K omega0² because acos of a rounded cosine can give a spurious elevation at exact planarity.
    EXPECT_NEAR(sample.meta.get(kEnergy), expected, 1e-12 * expected);
    EXPECT_NEAR(sample.meta.get(kEnergyImproper), expected, 1e-12 * expected);
    for (const auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < 4; ++i)
            EXPECT_EQ(sample.span(key)[i], 0);
    }
    for (int i = 0; i < 6; ++i)
        EXPECT_EQ(sample.meta.get(kStress)[i], 0);
}

TEST_F(ImproperInversionHarmonic, LaunchAtPlaneUsesZeroSlope)
{
    for (int i = 0; i < 4; ++i)
        state().span(kAtom_z)[i] = 0;
    launch(state());
    constexpr double angle = 17 * std::numbers::pi / 180;
    expect_planar(state(), 3.75 * angle * angle);

    constexpr double target = 23 * std::numbers::pi / 180;
    constexpr double expected = 4.125 * target * target;
    constexpr double offsets[][2] = {{1, 1},       {0.75, 1},      {1, 0.75},  {0.5, 1},
                                     {0.375, 0.5}, {1.125, 1.125}, {0.5, 1.5}, {0.875, 0.875},
                                     {0.75, 1.25}, {0.25, 0.625},  {1, 1.5},   {0.75, 0.875}};
    cpu::Context ctx;
    cpu::ImproperInversionHarmonic planar({4.125}, {target});
    std::array<TagInt, 3> outer{1, 2, 3};
    do
    {
        for (const auto& [dx, dy] : offsets)
        {
            SCOPED_TRACE(::testing::Message() << dx << ", " << dy << ", " << ::testing::PrintToString(outer));
            cpu::Frame sample(4);
            sample.box = cpu::Box::cubic(12);
            const double x[]{11.875, 0.875, 11.875, 11.875 - dx};
            const double y[]{0.125, 0.125, 1.125, 12.125 - dy};
            for (int i = 0; i < 4; ++i)
            {
                sample.span(kAtom_x)[i] = x[i];
                sample.span(kAtom_y)[i] = y[i];
                sample.span(kAtom_z)[i] = 11.5;
            }
            sample.rebuild_tag_index(0, 4);
            sample.add_improper(0, outer[0], outer[1], outer[2], 0);
            planar.build({ctx, sample});
            planar.launch({ctx, sample, 0, 0, true, true});
            planar.destroy({ctx, sample});
            expect_planar(sample, expected);
        }
    } while (std::ranges::next_permutation(outer).found);
}

TEST_F(ImproperInversionHarmonic, LaunchRejectsMissingType)
{
    state().span(kAtom_improper_type)(1, 0) = 1;
    EXPECT_THROW(launch(state()), std::runtime_error);
}

TEST_F(ImproperInversionHarmonic, LaunchRebuildsAfterFailedRebind)
{
    cpu::Frame other = state();
    other.span(kAtom_improper_type)(1, 0) = 1;
    launch(state());
    EXPECT_THROW(launch(other), std::runtime_error);
    launch(state());
    EXPECT_NEAR(state().meta.get(kEnergyImproper), 2 * 2.459084800959136, 1e-12);
}

TEST_F(ImproperInversionHarmonic, LaunchRetriesMissingPartner)
{
    auto partner = state().span(kAtom_improper_atom);
    partner(1, 0) = 5;
    EXPECT_THROW(launch(state()), std::runtime_error);
    partner(1, 0) = 0;
    launch(state());
    EXPECT_NEAR(state().meta.get(kEnergy), 2.459084800959136, 1e-12);
}

TEST_F(ImproperInversionHarmonic, LaunchRechecksPartnersAfterTopologyEdit)
{
    launch(state());
    restart();
    launch(state());
    EXPECT_NEAR(state().meta.get(kEnergy), 2 * 2.459084800959136, 1e-12);

    restart();
    state().span(kAtom_improper_atom)(1, 2) = 5;
    EXPECT_THROW(launch(state()), std::runtime_error);
}

TEST_F(ImproperInversionHarmonic, LaunchRejectsInvalidCount)
{
    state().span(kAtom_num_improper)[1] = static_cast<int>(state().meta.get(kImproperPerAtom)) + 1;
    EXPECT_THROW(launch(state()), std::runtime_error);
}

TEST_F(ImproperInversionHarmonic, LaunchRejectsTruncatedTopologyRows)
{
    state().add_improper(0, 1, 2, 3, 0);
    cpu::Frame short_types = state();
    short_types.block("atoms").restride("improper_type", 1);
    EXPECT_THROW(launch(short_types), std::runtime_error);

    // An unchecked second tuple would read a valid partner triple from the next row.
    state().block("atoms").restride("improper_atom", 3);
    auto partner = state().span(kAtom_improper_atom);
    for (int col = 0; col < 3; ++col)
        partner(2, col) = partner(1, col);
    EXPECT_THROW(launch(state()), std::runtime_error);
}

TEST_F(ImproperInversionHarmonic, LaunchRejectsUndefinedPlane)
{
    for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
        state().span(key)[2] = state().span(key)[1];
    EXPECT_THROW(launch(state()), std::runtime_error);
}

TEST_F(ImproperInversionHarmonic, LaunchResolvesSmallElevations)
{
    // Three unit-radius spokes 120 degrees apart, each at height h above
    // the centre. The plane through two spokes tilts by atan(2h) away
    // from the third, so each elevation is atan(h) + atan(2h).
    constexpr double h = 0x1p-17;
    constexpr double y = std::numbers::sqrt3 / 2;
    const double xyz[4][3] = {{0, 0, 0}, {1, 0, h}, {-0.5, y, h}, {-0.5, -y, h}};
    for (int i = 0; i < 4; ++i)
    {
        state().span(kAtom_x)[i] = xyz[i][0];
        state().span(kAtom_y)[i] = xyz[i][1];
        state().span(kAtom_z)[i] = xyz[i][2];
    }
    launch(state(), true, false);
    const double delta = std::atan(h) + std::atan(2 * h) - 17 * std::numbers::pi / 180;
    const double slope = 1 / (1 + h * h) + 2 / (1 + 4 * h * h);
    EXPECT_NEAR(state().meta.get(kEnergy), 3.75 * delta * delta, 1e-12);
    EXPECT_NEAR(state().span(kAtom_fz)[0], 7.5 * delta * slope, 1e-12);
    EXPECT_EQ(state().meta.get(kStress)[2], 0);
}
} // namespace
