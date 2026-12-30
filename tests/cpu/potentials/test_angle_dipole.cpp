#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/potentials/angle_dipole.h"
#include "atomiverse/cpu/potentials/pair_lj_dipole_cut.h"
#include "cpu/neighbor/all_pairs_list.h"
#include "support/reference.h"
#include <gtest/gtest.h>
#include <limits>
#include <numbers>

namespace
{
using namespace ATV;

struct AngleDipole : testing::Test
{
    cpu::Frame frame{3};
    cpu::Context context;
    cpu::AngleDipole angle{{2.1}, {63 * std::numbers::pi / 180}};

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(12);
        for (auto key : cpu::kPointMoments)
            frame.block("atoms").insert(key.key, cpu::kMomentColumn);
        for (int i = 0; i < 3; ++i)
        {
            frame.span(kAtom_tag)[i] = 7 * i + 1;
            frame.span(kAtom_x)[i] = i == 0 ? 0.31 : 10.97;
            frame.span(kAtom_y)[i] = i == 0 ? 1.18 : 2.04;
            frame.span(kAtom_z)[i] = i == 0 ? 3.2 : 2.43;
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
            for (auto key : cpu::kPointMoments)
                frame.span(key)[i] = 0;
        }
        frame.span(cpu::kPointMoments[0])[0] = 0.37;
        frame.span(cpu::kPointMoments[1])[0] = -0.23;
        frame.span(cpu::kPointMoments[2])[0] = 0.51;
        frame.rebuild_tag_index(0, 3);
        frame.add_angle(1, 8, 15, 0);
        angle.build({context, frame});
        for (auto key : cpu::kPointTorques)
            frame.span(key)[0] = 0;
    }
};

TEST_F(AngleDipole, LaunchUsesOnlyTheFirstArmForEnergy)
{
    // LAMMPS 22 Jul 2025 Update 4, run 0, lj cube 12, dipole 2.1 63,
    // first row of angle_dipole.npy. The dummy may even coincide with R.
    double pe = 0;
    atv_test::Reference pin("angle_dipole");
    pin(pe);
    angle.launch({context, frame, 0, 0, false, true});
    EXPECT_NEAR(frame.meta.get(kEnergyAngle), pe, 1e-8 * pe);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 0);
    EXPECT_DOUBLE_EQ(frame.span(cpu::kPointTorques[2])[0], 0);
}

TEST_F(AngleDipole, LaunchMatchesOrderedDipoleForcesAndTorques)
{
    // LAMMPS 22 Jul 2025 Update 4, lj, hybrid angle sphere dipole, periodic cube 12, newton on.
    // run 0, norm no: pe, eangle, epair, volume * pressure NULL pair angle, then f and torque by id.
    // pair zero 3.4 except mixed: lj/cut/dipole/cut 2.5 3.4, epsilon .36 sigma 1.05, shift no.
    // The final row is run 1 from rest with fix nve, dt .001 and unit masses.
    enum class Case
    {
        one,
        two,
        shared,
        mixed,
        parallel,
        equilibrium,
        rotated,
        step
    };
    using enum Case;
    const auto pins = atv_test::Reference::load<std::array<std::array<double, 33>, 8>>("angle_dipole");
    constexpr double xyz[4][3] = {{.31, 1.18, 3.2}, {10.97, 2.04, 2.43}, {1.07, 3.24, 4.33}, {.72, 2.37, 2.86}};
    constexpr double mu[4][3] = {{.37, -.23, .51}, {-.41, .62, .17}, {.13, .29, -.54}, {-.19, .12, .27}};
    constexpr double charge[] = {.7, -.4, -.3, 0};
    constexpr std::array position{kAtom_x, kAtom_y, kAtom_z};
    constexpr std::array force{kAtom_fx, kAtom_fy, kAtom_fz};
    for (auto row : {one, two, shared, mixed, parallel, equilibrium, rotated, step})
    {
        SCOPED_TRACE(static_cast<int>(row));
        cpu::Frame sites(4);
        sites.box = cpu::Box::cubic(12);
        for (auto key : cpu::kPointMoments)
            sites.block("atoms").insert(key.key, cpu::kMomentColumn);
        for (int i = 0; i < 4; ++i)
        {
            sites.span(kAtom_tag)[i] = i + 1;
            sites.span(kAtom_type)[i] = 0;
            sites.span(kAtom_charge)[i] = charge[i];
            for (int k = 0; k < 3; ++k)
            {
                // First Verlet drift from the independently pinned shared-site forces.
                const double drift = row == step ? 0.5e-6 * pins[static_cast<int>(shared)][9 + 3 * i + k] : 0;
                sites.span(position[k])[i] = xyz[i][k] + drift;
                sites.span(cpu::kPointMoments[k])[i] = mu[i][k];
            }
        }
        if (row == parallel || row == equilibrium)
        {
            for (int k = 0; k < 3; ++k)
            {
                sites.span(position[k])[0] = 1;
                sites.span(position[k])[1] = k == 0 ? 2 : 1;
                sites.span(cpu::kPointMoments[k])[0] = k == 0 ? 1 : 0;
            }
        }
        if (row == rotated)
        {
            sites.span(cpu::kPointMoments[0])[0] = .23;
            sites.span(cpu::kPointMoments[1])[0] = .37;
        }
        sites.rebuild_tag_index(0, 4);
        if (row != two)
            sites.add_angle(1, 2, 3, 0);
        if (row == two || row == shared || row == mixed || row == step)
            sites.add_angle(1, 4, 2, 1);
        cpu::Context ctx;
        cpu::AngleDipole restraint(
            {2.1, 1.3}, {row == equilibrium ? 0 : 63 * std::numbers::pi / 180, 117 * std::numbers::pi / 180});
        restraint.build({ctx, sites});
        if (row == mixed)
        {
            // A half-list without halo rows needs the nearest image of atom 2.
            sites.span(kAtom_x)[1] -= 12;
            auto list = atv_test::all_pairs_half(4);
            ctx.md.pair_list = &list;
            cpu::PairLJDipoleCut pair({{0, 0, .36, 1.05}}, 2.5, 3.4);
            pair.build({ctx, sites});
            pair.launch({ctx, sites, 0, 0, true, true});
            ctx.md.pair_list = nullptr;
        }
        restraint.launch({ctx, sites, 0, 0, true, true});
        const auto check = [&](double actual, int column) {
            const double expected = pins[static_cast<int>(row)][column];
            EXPECT_NEAR(actual, expected, expected == 0 ? 1e-14 : 1e-8 * std::abs(expected)) << column;
        };
        check(sites.meta.get(kEnergy), 0);
        check(sites.meta.get(kEnergyAngle), 1);
        check(sites.meta.get(kEnergyPair), 2);
        for (int k = 0; k < 6; ++k)
            check(sites.meta.get(kStress)[k], 3 + k);
        Vec3 net_force = Vec3::zeros();
        Vec3 net_torque = Vec3::zeros();
        for (int i = 0; i < 4; ++i)
        {
            Vec3 arm;
            Vec3 df;
            Vec3 tau;
            for (int k = 0; k < 3; ++k)
            {
                arm[k] = sites.span(position[k])[i] - sites.span(position[k])[0];
                df[k] = sites.span(force[k])[i];
                tau[k] = sites.span(cpu::kPointTorques[k])[i];
                check(df[k], 9 + 3 * i + k);
                check(tau[k], 21 + 3 * i + k);
            }
            sites.box.min_image(arm.x(), arm.y(), arm.z());
            net_force = net_force + df;
            net_torque = net_torque + (arm.cross(df) + tau);
        }
        for (int k = 0; k < 3; ++k)
        {
            EXPECT_NEAR(net_force[k], 0, 1e-14);
            EXPECT_NEAR(net_torque[k], 0, 1e-14);
        }
    }
}

TEST_F(AngleDipole, ConstructorRejectsInvalidTables)
{
    constexpr auto inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(cpu::AngleDipole({}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleDipole({1}, {0, 1}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleDipole({inf}, {0}), std::invalid_argument);
    EXPECT_THROW(cpu::AngleDipole({1}, {inf}), std::invalid_argument);
}

TEST_F(AngleDipole, LaunchRejectsMissingPartners)
{
    for (int k = 0; k < 2; ++k)
    {
        auto& partner = frame.span(kAtom_angle_atom)(1, k);
        const auto saved = partner;
        partner = 42;
        EXPECT_THROW(angle.launch({context, frame, 0, 0, true, true}), std::runtime_error);
        partner = saved;
        frame.rebuild_tag_index(0, 3);
    }
}

TEST_F(AngleDipole, LaunchRequiresDistinctSites)
{
    frame.span(kAtom_angle_atom)(1, 1) = 1;
    EXPECT_THROW(angle.launch({context, frame, 0, 0, true, true}), std::runtime_error);
}

TEST_F(AngleDipole, LaunchRejectsBadType)
{
    for (int type : {-1, 1})
    {
        frame.span(kAtom_angle_type)(1, 0) = type;
        EXPECT_THROW(angle.launch({context, frame, 0, 0, true, true}), std::runtime_error);
    }
}

TEST_F(AngleDipole, LaunchRejectsMalformedCount)
{
    frame.span(kAtom_num_angle)[1] = -1;
    EXPECT_THROW(angle.launch({context, frame, 0, 0, true, true}), std::runtime_error);
}

TEST_F(AngleDipole, LaunchRechecksActiveMoment)
{
    angle.launch({context, frame, 0, 0, false, false});
    for (auto key : cpu::kPointMoments)
        frame.span(key)[0] = 0;
    EXPECT_THROW(angle.launch({context, frame, 0, 0, false, false}), std::runtime_error);
    frame.span(cpu::kPointMoments[1])[0] = std::numeric_limits<StorageReal>::quiet_NaN();
    EXPECT_THROW(angle.launch({context, frame, 0, 0, false, false}), std::runtime_error);
}

TEST_F(AngleDipole, LaunchSkipsVanishingArmsAndCouples)
{
    frame.span(kAtom_y)[1] = frame.span(kAtom_y)[0];
    frame.span(kAtom_z)[1] = frame.span(kAtom_z)[0];
    frame.span(cpu::kPointMoments[1])[0] = frame.span(cpu::kPointMoments[2])[0] = 0;
    for (double dx : {0., 1.})
    {
        frame.span(kAtom_x)[1] = frame.span(kAtom_x)[0] + dx;
        angle.launch({context, frame, 0, 0, false, false});
        EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyAngle), 0.);
    }
}

TEST_F(AngleDipole, BuildRequiresStorageRealMoments)
{
    auto& atoms = frame.block("atoms");
    atoms.erase("mux");
    atoms.insert("mux", {ColDType::Int, 1, ColGroup::Core, 0, kColState, kDynamicFieldId});
    EXPECT_THROW(angle.build({context, frame}), cpu::column_error);
}

#ifdef _OPENMP
TEST_F(AngleDipole, LaunchReducesSharedMomentsAcrossChunks)
{
    // For d = x and mu = y, K=1, gamma0=0, each term gives U=1, F_R=2y, tau=-2z.
    constexpr int terms = 2 * cpu::md::ForcePass::kMinTermsPerThread;
    frame.grow_angle_per_atom(terms + 1);
    for (int i = 1; i < terms; ++i)
    {
        // The high dipole row is inside the second chunk, away from its endpoints.
        if (i == 3 * terms / 4)
            frame.add_angle(15, 8, 1, 0);
        frame.add_angle(1, 8, 15, 0);
    }
    frame.span(kAtom_x)[2] = 0;
    frame.span(kAtom_y)[2] = frame.span(kAtom_y)[0];
    frame.span(kAtom_z)[2] = frame.span(kAtom_z)[0];
    frame.span(cpu::kPointMoments[1])[2] = 1;
    frame.span(cpu::kPointTorques[2])[2] = 0;
    frame.span(kAtom_x)[0] = 0;
    frame.span(kAtom_x)[1] = 1;
    frame.span(kAtom_y)[1] = frame.span(kAtom_y)[0];
    frame.span(kAtom_z)[1] = frame.span(kAtom_z)[0];
    frame.span(cpu::kPointMoments[0])[0] = 0;
    frame.span(cpu::kPointMoments[1])[0] = 1;
    frame.span(cpu::kPointMoments[2])[0] = 0;
    cpu::md::ChunkForces arena;
    context.md.chunk_forces = &arena;
    const int previous = omp_get_max_threads();
    omp_set_num_threads(2);
    cpu::AngleDipole right({1}, {0});
    right.build({context, frame});
    right.launch({context, frame, 0, 0, true, true});
    EXPECT_TRUE(arena.pending());
    arena.flush();
    omp_set_num_threads(previous);
    context.md.chunk_forces = nullptr;
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyAngle), terms + 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], -2 * terms);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[1], 2 * (terms + 1));
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[2], -2);
    EXPECT_DOUBLE_EQ(frame.span(cpu::kPointTorques[2])[2], -2);
    EXPECT_DOUBLE_EQ(frame.span(cpu::kPointTorques[2])[0], -2 * terms);
}
#endif
} // namespace
