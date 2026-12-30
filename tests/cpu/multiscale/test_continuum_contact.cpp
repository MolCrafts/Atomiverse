/// @file tests/cpu/multiscale/test_continuum_contact.cpp
/// @brief Analytic point-to-boundary distances in a unit cube.
#include <gtest/gtest.h>

#include <limits>
#include <numeric>
#include <stdexcept>

#include "atomiverse/cpu/multiscale/continuum_contact.h"
#include "solid_helpers.h"

using namespace ATV;
using namespace solid_test;
using cpu::ContinuumContact;

namespace
{
cpu::Frame contact_cube(const std::vector<Vec3>& atoms, int cells = 1)
{
    const cpu::fem::LinearTetrahedron element;
    auto frame = fem_test::cube(element, cpu::fem::Elasticity::kUnknowns, cells);
    add_tied_atoms(frame, element, atoms);
    return frame;
}
} // namespace

TEST(ContinuumContact, ConstructorRejectsInvalidStiffness)
{
    EXPECT_THROW(ContinuumContact(0), std::invalid_argument);
    EXPECT_THROW(ContinuumContact{std::numeric_limits<double>::infinity()}, std::invalid_argument);
    EXPECT_THROW(ContinuumContact{std::numeric_limits<double>::quiet_NaN()}, std::invalid_argument);
}

TEST(ContinuumContact, StiffnessReturnsConstructorValue)
{
    const ContinuumContact contact(3.75);
    EXPECT_DOUBLE_EQ(contact.stiffness(), 3.75);
}

TEST(ContinuumContact, BuildRejectsInvalidSolids)
{
    ContinuumContact contact(8);
    expect_rejects<std::invalid_argument>("nodes per element", contact, cube_with_atoms());
    expect_rejects<std::invalid_argument>("ux, uy and uz", contact, bar_with_atom());
    auto frame = contact_cube({{0.5, 0.5, 0.5}});
    const auto rows = frame.span(cpu::fem::kElementNodes);
    rows(0, 0) = -1;
    expect_rejects<std::invalid_argument>("names node", contact, frame);
    rows(0, 0) = rows(0, 1);
    expect_rejects<std::invalid_argument>("reference volumes", contact, frame);
    for (int j = 0; j < 4; ++j)
        rows(0, j) = rows(1, j);
    expect_rejects<std::invalid_argument>("opposite incidence", contact, frame);
    frame.block("elements").set_rows(0);
    expect_rejects<std::invalid_argument>("nonempty", contact, frame);
}

TEST(ContinuumContact, BuildRejectsMultipleTimeSteps)
{
    auto frame = contact_cube({{0.5, 0.5, 0.5}});
    ContinuumContact contact(8);
    cpu::Context context;
    const md::Respa schedule({2});
    context.md.respa = &schedule;
    EXPECT_THROW(contact.build({context, frame}), std::invalid_argument);
}

TEST(ContinuumContact, LaunchRejectsInvalidMotion)
{
    auto frame = contact_cube({{0.5, 0.5, 0.5}});
    ContinuumContact contact(8);
    cpu::Context context;
    contact.build({context, frame});
    const auto u = frame.span(cpu::fem::Elasticity::kUnknowns[0].value);
    u[0] = 2;
    EXPECT_THROW(launch(contact, context, frame, Phase::force), std::invalid_argument);
    u[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(launch(contact, context, frame, Phase::force), std::invalid_argument);
}

TEST(ContinuumContact, LaunchExcludesInternalFacesAndResolvesTiesByNode)
{
    // Center lies on the internal body diagonal. All six sides tie at
    // distance 1/2. The x=0 triangle (0,1,3) wins, on its diagonal.
    for (bool reverse : {false, true})
    {
        auto frame = contact_cube({{0.5, 0.5, 0.5}});
        if (reverse)
        {
            const auto rows = frame.span(cpu::fem::kElementNodes);
            for (int i = 0; i < 3; ++i)
            {
                for (int j = 0; j < 4; ++j)
                    std::swap(rows(i, j), rows(5 - i, j));
            }
        }
        ContinuumContact contact(8);
        cpu::Context context;
        contact.build({context, frame});
        launch(contact, context, frame, Phase::force);
        EXPECT_DOUBLE_EQ(contact.last_energy(), 1);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], -4);
        for (int n = 0; n < 8; ++n)
            EXPECT_DOUBLE_EQ(frame.span(cpu::kNodeTieForce[0])[n], n == 0 || n == 3 ? 2 : 0);
    }
}

TEST(ContinuumContact, LaunchFindsConcaveEdgeAndVertex)
{
    auto frame = contact_cube({{0.375, 0.375, 0.375}, {0.375, 0.375, 0.5}}, 2);
    // Remove the two cells at x,y > 1/2. The nearest boundary is the
    // reentrant edge x=y=1/2, with one projection at its middle vertex.
    frame.block("elements").set_rows(36);
    ContinuumContact contact(8);
    cpu::Context context;
    contact.build({context, frame});
    launch(contact, context, frame, Phase::force);
    EXPECT_DOUBLE_EQ(contact.last_energy(), 0.25);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 0.25);
    Vec3 torque = Vec3::zeros();
    for (int i = 0; i < 2; ++i)
    {
        const Vec3 f(frame.span(kAtom_fx)[i], frame.span(kAtom_fy)[i], frame.span(kAtom_fz)[i]);
        EXPECT_DOUBLE_EQ((f - Vec3(1, 1, 0)).norm_squared(), 0);
        torque = torque + Vec3(0.375, 0.375, frame.span(kAtom_z)[i]).cross(f);
    }
    for (int n = 0; n < 27; ++n)
    {
        Vec3 at;
        Vec3 f;
        for (int d = 0; d < 3; ++d)
        {
            at[d] = frame.span(cpu::fem::kNodePosition[d])[n];
            f[d] = frame.span(cpu::kNodeTieForce[d])[n];
        }
        const double share = n == 12 ? 0.25 : (n == 13 ? 1.75 : 0);
        EXPECT_DOUBLE_EQ((f + Vec3(share, share, 0)).norm_squared(), 0);
        torque = torque + at.cross(f);
    }
    EXPECT_DOUBLE_EQ(torque.norm_squared(), 0);
    const std::array<double, 6> expected{-0.25, -0.25, 0, -0.25, 0, 0};
    for (int v = 0; v < 6; ++v)
        EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[v], expected[v]);
}

TEST(ContinuumContact, LaunchRefitsTiltedPlaneAndAccumulatesVirial)
{
    // The projection on z = 1 - (x+y)/8 is (1/2,1/2,7/8).
    // With k=8 the extensive virial is -N (x) N / 512, N=(1,1,8).
    auto frame = contact_cube({{31.0 / 64, 31.0 / 64, 0.75}});
    ContinuumContact contact(8);
    cpu::Context context;
    contact.build({context, frame});
    const auto u = frame.span(cpu::fem::Elasticity::kUnknowns[2].value);
    const auto x = frame.span(cpu::fem::kNodePosition[0]);
    const auto y = frame.span(cpu::fem::kNodePosition[1]);
    for (int n = 0; n < 8; ++n)
        u[n] = -(x[n] + y[n]) / 8;
    frame.meta.get(kStress)[0] = 1;
    contact.launch({context, frame, slot_of(Phase::force), 0, false, true});
    EXPECT_DOUBLE_EQ(contact.last_energy(), 33.0 / 512);
    const std::array<double, 6> expected{511, -1, -64, -1, -8, -8};
    for (int v = 0; v < 6; ++v)
        EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[v], expected[v] / 512);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 0);
}

TEST(ContinuumContact, LaunchAddsToTiesAndClearsOnRelease)
{
    auto frame = contact_cube({{0.5, 0.5, 0.75}});
    frame.span(kAtom_z)[0] = 0.875;
    cpu::Context context;
    ContinuumContact contact(8);
    cpu::ContinuumTie tie(4);
    contact.build({context, frame});
    tie.build({context, frame});
    launch(contact, context, frame, Phase::pre_force);
    launch(tie, context, frame, Phase::force);
    launch(contact, context, frame, Phase::force);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 0.5);
    const auto f = frame.span(cpu::kNodeTieForce[2]);
    EXPECT_DOUBLE_EQ(std::accumulate(f.data(), f.data() + 8, 0.0), -0.5);
    frame.span(kAtom_z)[0] = 1.125;
    contact.initialize_forces({context, frame, slot_of(Phase::pre_force), 0});
    launch(contact, context, frame, Phase::force);
    EXPECT_DOUBLE_EQ(contact.last_energy(), 0);
    for (int n = 0; n < 8; ++n)
        EXPECT_DOUBLE_EQ(f[n], 0);
}

TEST(ContinuumContact, LaunchHonorsEnergyOnlyRequest)
{
    auto frame = contact_cube({{0.5, 0.5, 0.75}});
    ContinuumContact contact(8);
    cpu::Context context;
    contact.build({context, frame});
    contact.launch({context, frame, slot_of(Phase::force), 0, false, false});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 0.25);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 0);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[2], 0);
    EXPECT_DOUBLE_EQ(frame.span(cpu::kNodeTieForce[2])[7], 0);
}
