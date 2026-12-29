/// @file tests/cpu/dynamics/test_virtual_sites.cpp
/// @brief Unit tests of `cpu::md::VirtualSites` (cpu/dynamics/virtual_sites.h):
///        the TIP4P α and TIP5P coefficients, `place()` geometry and the
///        `redistribute()` force partition of Weighted3 and OutOfPlane3
///        sites. No full MD/SCF e2e.

#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/dynamics/fix_addforce.h"
#include "atomiverse/cpu/dynamics/fix_dfield.h"
#include "atomiverse/cpu/dynamics/fix_efield.h"
#include "atomiverse/cpu/dynamics/fix_langevin.h"
#include "atomiverse/cpu/dynamics/fix_oscillating_efield.h"
#include "atomiverse/cpu/dynamics/fix_rattle.h"
#include "atomiverse/cpu/dynamics/fix_shake.h"
#include "atomiverse/cpu/dynamics/fix_wall_lj.h"
#include "atomiverse/cpu/dynamics/fix_wall_lj1043.h"
#include "atomiverse/cpu/dynamics/virtual_sites.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

namespace
{

constexpr double kROH = 0.9572;
constexpr double kThetaDeg = 104.52;
constexpr double kQDist = 0.15;
constexpr double kROL = 0.70;
constexpr double kThetaLOLDeg = 109.47;

double theta_hoh() { return kThetaDeg * units::kDegreeInRad; }
double theta_lol() { return kThetaLOLDeg * units::kDegreeInRad; }

/// One rigid water: O,H1,H2 at equilibrium; optional 1–2 virtual rows at origin.
cpu::Frame water_parents(int n_extra = 0)
{
    const double half = 0.5 * theta_hoh();
    const double s = std::sin(half);
    const double c = std::cos(half);
    const int n = 3 + n_extra;
    cpu::Frame f(n);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = kROH * s;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = kROH * c;
    f.span(kAtom_x)[2] = -kROH * s;
    f.span(kAtom_y)[2] = 0;
    f.span(kAtom_z)[2] = kROH * c;
    for (int i = 0; i < n; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = (i == 0) ? 0 : (i <= 2 ? 1 : 2);
        f.span(kAtom_mass)[i] = (i == 0) ? 15.9994 : (i <= 2 ? 1.008 : 0.0);
        f.span(kAtom_fx)[i] = 0;
        f.span(kAtom_fy)[i] = 0;
        f.span(kAtom_fz)[i] = 0;
    }
    f.box = cpu::Box::cubic(20.0);
    f.clear_tag_index();
    f.rebuild_tag_index(0, f.nlocal());
    return f;
}

} // namespace

TEST(VirtualSites, Tip4pAlphaMatchesQdistOverOhProjection)
{
    const double a = cpu::md::VirtualSites::tip4p_alpha(kQDist, kROH, theta_hoh());
    const double ref = kQDist / (std::cos(0.5 * theta_hoh()) * kROH);
    EXPECT_NEAR(a, ref, 1e-15);
}

TEST(VirtualSites, PlaceWeighted3PutsSiteAtQdistFromOxygen)
{
    cpu::Frame f = water_parents(1); // site tag 4
    const double alpha = cpu::md::VirtualSites::tip4p_alpha(kQDist, kROH, theta_hoh());
    cpu::md::VirtualSites vs;
    vs.add_weighted3(/*site_tag=*/4, /*p0=*/1, /*p1=*/2, /*p2=*/3, alpha);
    // Garbage initial M
    f.span(kAtom_x)[3] = 9.0;
    f.span(kAtom_y)[3] = 9.0;
    f.span(kAtom_z)[3] = 9.0;
    vs.place(f);
    const double mx = f.span(kAtom_x)[3];
    const double my = f.span(kAtom_y)[3];
    const double mz = f.span(kAtom_z)[3];
    EXPECT_NEAR(mx, 0.0, 1e-12);
    EXPECT_NEAR(my, 0.0, 1e-12);
    EXPECT_NEAR(mz, kQDist, 1e-10);
    const double om = std::sqrt(mx * mx + my * my + mz * mz);
    EXPECT_NEAR(om, kQDist, 1e-10);
}

TEST(VirtualSites, RedistributeWeighted3PartitionsSiteForceByFeenstraWeights)
{
    cpu::Frame f = water_parents(1);
    const double alpha = cpu::md::VirtualSites::tip4p_alpha(kQDist, kROH, theta_hoh());
    cpu::md::VirtualSites vs;
    vs.add_weighted3(4, 1, 2, 3, alpha);
    vs.place(f);
    // Put a force only on the site
    f.span(kAtom_fx)[3] = 1.2;
    f.span(kAtom_fy)[3] = -0.4;
    f.span(kAtom_fz)[3] = 0.7;
    const double Fs[3] = {1.2, -0.4, 0.7};
    vs.redistribute(f);
    // Site force zeroed
    EXPECT_NEAR(f.span(kAtom_fx)[3], 0.0, 1e-15);
    EXPECT_NEAR(f.span(kAtom_fy)[3], 0.0, 1e-15);
    EXPECT_NEAR(f.span(kAtom_fz)[3], 0.0, 1e-15);
    // Sum of parent forces = original site force
    const double sx = f.span(kAtom_fx)[0] + f.span(kAtom_fx)[1] + f.span(kAtom_fx)[2];
    const double sy = f.span(kAtom_fy)[0] + f.span(kAtom_fy)[1] + f.span(kAtom_fy)[2];
    const double sz = f.span(kAtom_fz)[0] + f.span(kAtom_fz)[1] + f.span(kAtom_fz)[2];
    EXPECT_NEAR(sx, Fs[0], 1e-12);
    EXPECT_NEAR(sy, Fs[1], 1e-12);
    EXPECT_NEAR(sz, Fs[2], 1e-12);
    // Feenstra weights
    const double w0 = 1.0 - alpha;
    const double wh = 0.5 * alpha;
    EXPECT_NEAR(f.span(kAtom_fx)[0], w0 * Fs[0], 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[1], wh * Fs[0], 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[2], wh * Fs[0], 1e-12);
}

TEST(VirtualSites, Tip5pOutOfPlaneCoeffsPlaceLonePairsAtTip5pGeometry)
{
    cpu::Frame f = water_parents(2); // L1 tag4, L2 tag5
    double a1 = 0;
    double b1 = 0;
    double c1 = 0;
    double a2 = 0;
    double b2 = 0;
    double c2 = 0;
    cpu::md::VirtualSites::tip5p_out_of_plane_coeffs(kROL, theta_lol(), kROH, theta_hoh(), +1, a1, b1, c1);
    cpu::md::VirtualSites::tip5p_out_of_plane_coeffs(kROL, theta_lol(), kROH, theta_hoh(), -1, a2, b2, c2);
    cpu::md::VirtualSites vs;
    vs.add_out_of_plane3(4, 1, 2, 3, a1, b1, c1);
    vs.add_out_of_plane3(5, 1, 2, 3, a2, b2, c2);
    vs.place(f);

    const double ox = f.span(kAtom_x)[0];
    const double oy = f.span(kAtom_y)[0];
    const double oz = f.span(kAtom_z)[0];
    auto dist = [&](int i) {
        const double dx = f.span(kAtom_x)[i] - ox;
        const double dy = f.span(kAtom_y)[i] - oy;
        const double dz = f.span(kAtom_z)[i] - oz;
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };
    EXPECT_NEAR(dist(3), kROL, 1e-8);
    EXPECT_NEAR(dist(4), kROL, 1e-8);

    // θ_LOL via cos law
    double v1x = f.span(kAtom_x)[3] - ox;
    double v1y = f.span(kAtom_y)[3] - oy;
    double v1z = f.span(kAtom_z)[3] - oz;
    double v2x = f.span(kAtom_x)[4] - ox;
    double v2y = f.span(kAtom_y)[4] - oy;
    double v2z = f.span(kAtom_z)[4] - oz;
    const double n1 = dist(3);
    const double n2 = dist(4);
    const double cosang = (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2);
    EXPECT_NEAR(std::acos(cosang), theta_lol(), 1e-8);
}

TEST(VirtualSites, RedistributeOutOfPlane3ConservesSiteForce)
{
    cpu::Frame f = water_parents(2); // L1 tag4, L2 tag5
    double a1 = 0;
    double b1 = 0;
    double c1 = 0;
    cpu::md::VirtualSites::tip5p_out_of_plane_coeffs(kROL, theta_lol(), kROH, theta_hoh(), +1, a1, b1, c1);
    // Force partition identity on L1
    for (int i = 0; i < 5; ++i)
    {
        f.span(kAtom_fx)[i] = 0;
        f.span(kAtom_fy)[i] = 0;
        f.span(kAtom_fz)[i] = 0;
    }
    f.span(kAtom_fx)[3] = 0.3;
    f.span(kAtom_fy)[3] = -0.5;
    f.span(kAtom_fz)[3] = 0.8;
    // Only redistribute L1 (remove L2 from table for clean sum) — re-register
    cpu::md::VirtualSites vs1;
    vs1.add_out_of_plane3(4, 1, 2, 3, a1, b1, c1);
    vs1.place(f);
    f.span(kAtom_fx)[3] = 0.3;
    f.span(kAtom_fy)[3] = -0.5;
    f.span(kAtom_fz)[3] = 0.8;
    vs1.redistribute(f);
    EXPECT_NEAR(f.span(kAtom_fx)[3], 0.0, 1e-15);
    const double sx = f.span(kAtom_fx)[0] + f.span(kAtom_fx)[1] + f.span(kAtom_fx)[2];
    const double sy = f.span(kAtom_fy)[0] + f.span(kAtom_fy)[1] + f.span(kAtom_fy)[2];
    const double sz = f.span(kAtom_fz)[0] + f.span(kAtom_fz)[1] + f.span(kAtom_fz)[2];
    EXPECT_NEAR(sx, 0.3, 1e-12);
    EXPECT_NEAR(sy, -0.5, 1e-12);
    EXPECT_NEAR(sz, 0.8, 1e-12);
}

TEST(VirtualSites, RedistributeFollowsTagsAfterRowReorder)
{
    // `atom_modify sort` renumbers rows between place (prepare) and
    // redistribute (finalize) without changing the row count; the site force
    // must still land on the parents named by tag.
    cpu::Frame f = water_parents(1); // rows: O H1 H2 M = tags 1 2 3 4
    const double alpha = cpu::md::VirtualSites::tip4p_alpha(kQDist, kROH, theta_hoh());
    cpu::md::VirtualSites vs;
    vs.add_weighted3(4, 1, 2, 3, alpha);
    vs.place(f);

    // Reverse the rows (a sort), then republish the tag index as the engine
    // does after every reorder (md::notify_sorted).
    cpu::Frame g = f;
    for (int i = 0; i < 4; ++i)
        g.copy_row_from(f, 3 - i, i);
    g.clear_tag_index();
    g.rebuild_tag_index(0, g.nlocal());
    // M (tag 4) now sits in row 0.
    g.span(kAtom_fx)[0] = 1.0;
    vs.redistribute(g);
    EXPECT_NEAR(g.span(kAtom_fx)[0], 0.0, 1e-15);                 // M
    EXPECT_NEAR(g.span(kAtom_fx)[3], (1.0 - alpha) * 1.0, 1e-12); // O
    EXPECT_NEAR(g.span(kAtom_fx)[2], 0.5 * alpha, 1e-12);         // H1
    EXPECT_NEAR(g.span(kAtom_fx)[1], 0.5 * alpha, 1e-12);         // H2
}

TEST(VirtualSites, PlaceRejectsInvalidDefinitionsBeforeWriting)
{
    auto f = water_parents(2);
    for (int parent : {4, 5})
    {
        cpu::md::VirtualSites sites;
        sites.add_weighted3(4, 1, 2, parent, .3);
        sites.add_out_of_plane3(5, 1, 2, 3, 0, 0, 1);
        EXPECT_THROW(sites.place(f), std::invalid_argument);
    }
    cpu::md::VirtualSites missing;
    missing.add_weighted3(4, 1, 2, 3, .3);
    missing.add_weighted3(5, 1, 2, 99, .3);
    f.span(kAtom_z)[3] = 8;
    EXPECT_THROW(missing.place(f), std::runtime_error);
    EXPECT_EQ(f.span(kAtom_z)[3], 8);
    cpu::md::VirtualSites duplicate;
    duplicate.add_weighted3(4, 1, 2, 3, .3);
    duplicate.add_out_of_plane3(4, 1, 2, 3, 0, 0, 1);
    EXPECT_THROW(duplicate.place(f), std::invalid_argument);
}

TEST(Place, BuildUsesParentImageAndValidatesMassRoles)
{
    auto f = water_parents(1);
    cpu::Context context;
    cpu::md::VirtualSites sites;
    sites.add_weighted3(4, 1, 2, 3, .8);
    cpu::md::VirtualSites::Place place(sites);
    const auto* provider = place.as_constraint();
    ASSERT_NE(provider, nullptr);
    EXPECT_EQ(provider->n_constraints(context, f), 3);
    std::vector<BigInt> counts;
    provider->count_constraints_by_type(context, f, counts);
    EXPECT_EQ(counts, (std::vector<BigInt>{0, 0, 3}));
    f.span(kAtom_x)[0] = 19.9;
    f.span(kAtom_x)[1] = .9;
    f.span(kAtom_x)[2] = 19.9;
    f.span(kAtom_image)(0, 0) = 2;
    place.build({context, f});
    EXPECT_NEAR(f.span(kAtom_x)[3], 20.3, 1e-12);
    EXPECT_EQ(f.span(kAtom_image)(3, 0), 2);
    f.span(kAtom_mass)[0] = 0;
    f.span(kAtom_x)[3] = 7;
    f.span(kAtom_image)(3, 0) = -1;
    EXPECT_THROW(place.build({context, f}), std::invalid_argument);
    EXPECT_EQ(f.span(kAtom_x)[3], 7);
    EXPECT_EQ(f.span(kAtom_image)(3, 0), -1);
}

TEST(Place, InvalidateInputsResolvesReplacementRowsBeforeNeighbors)
{
    auto f = water_parents(1);
    cpu::Context context;
    cpu::md::VirtualSites sites;
    sites.add_weighted3(4, 1, 2, 3, .4);
    cpu::md::VirtualSites::Place place(sites);
    place.build({context, f});
    auto replacement = f;
    for (int i = 0; i < 4; ++i)
        replacement.copy_row_from(f, 3 - i, i);
    replacement.span(kAtom_z)[0] = 9;
    replacement.clear_tag_index();
    replacement.rebuild_tag_index(0, 4);
    place.invalidate_inputs(InputChange::Identity, {context, replacement});
    EXPECT_DOUBLE_EQ(replacement.span(kAtom_z)[0], f.span(kAtom_z)[3]);
}

TEST(Place, LaunchKeepsNeighborImageAcrossTiltedFace)
{
    auto f = water_parents(1);
    auto cell = Mat3::diagonal(20, 20, 20);
    cell(0, 1) = 2;
    f.box = cpu::Box(cell);
    cpu::Context context;
    cpu::md::VirtualSites sites;
    sites.add_weighted3(4, 1, 2, 3, .8);
    cpu::md::VirtualSites::Place place(sites);
    f.span(kAtom_x)[0] = f.span(kAtom_x)[2] = 5;
    f.span(kAtom_x)[1] = 3;
    f.span(kAtom_y)[0] = f.span(kAtom_y)[2] = 19.9;
    f.span(kAtom_y)[1] = .9;
    place.build({context, f});
    f.span(kAtom_image)(3, 1) = 1;
    place.launch({context, f, slot_of(md::Phase::pre_force), 0});
    EXPECT_NEAR(f.span(kAtom_x)[3], 3, 1e-12);
    EXPECT_NEAR(f.span(kAtom_y)[3], .3, 1e-12);
    EXPECT_EQ(f.span(kAtom_image)(3, 1), 1);
}

TEST(Redistribute, LaunchAddsOnlyRequestedNonlinearMoment)
{
    cpu::Context context;
    cpu::md::VirtualSites sites;
    sites.add_out_of_plane3(4, 1, 2, 3, .2, .3, 1);
    sites.add_weighted3(5, 1, 2, 3, .4);
    cpu::md::VirtualSites::Redistribute distribute(sites);
    for (bool stress : {false, true})
    {
        auto f = water_parents(2);
        f.span(kAtom_x)[1] = 1;
        f.span(kAtom_x)[2] = 0;
        f.span(kAtom_y)[2] = 1;
        f.span(kAtom_z)[1] = f.span(kAtom_z)[2] = 0;
        sites.place(f);
        f.span(kAtom_fx)[0] = 4;
        f.span(kAtom_fx)[3] = 1;
        f.span(kAtom_fy)[3] = 2;
        f.span(kAtom_fz)[3] = 3;
        f.span(kAtom_fx)[4] = 5;
        auto& vir = f.meta.get(kStress);
        for (int i = 0; i < 6; ++i)
            vir[i] = 7;
        distribute.launch({context, f, slot_of(md::Phase::post_force), 0, true, stress});
        // u=e_x, v=e_y. The two nonlinear contributions are (3,0,-1)
        // and (0,3,-2), replacing the site moment e_z x F (outer product).
        const double delta[] = {3, 3, -3, 0, -1, -2};
        for (int i = 0; i < 6; ++i)
            EXPECT_NEAR(vir[i], 7 + (stress ? delta[i] : 0), 1e-14);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 4.5);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 4.2);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 1.3);
        // Parent torque about the origin equals the sum of the two site torques.
        EXPECT_NEAR(f.span(kAtom_fz)[2], -1.1, 1e-14);
        EXPECT_NEAR(-f.span(kAtom_fz)[1], .4, 1e-14);
        EXPECT_NEAR(f.span(kAtom_fy)[1] - f.span(kAtom_fx)[2], -.9, 1e-14);
        for (int i : {3, 4})
        {
            EXPECT_EQ(f.span(kAtom_fx)[i], 0);
            EXPECT_EQ(f.span(kAtom_fy)[i], 0);
            EXPECT_EQ(f.span(kAtom_fz)[i], 0);
        }
    }
}

TEST(Redistribute, LaunchPreservesZeroPlanarShear)
{
    auto f = water_parents(1);
    f.span(kAtom_x)[1] = f.span(kAtom_x)[2] = .58;
    f.span(kAtom_y)[1] = .76;
    f.span(kAtom_y)[2] = -.76;
    f.span(kAtom_z)[1] = f.span(kAtom_z)[2] = 0;
    cpu::md::VirtualSites sites;
    sites.add_out_of_plane3(4, 1, 2, 3, .1, .1, -.3);
    sites.place(f);
    f.span(kAtom_fz)[3] = -.052;
    cpu::Context context;
    cpu::md::VirtualSites::Redistribute(sites).launch({context, f, slot_of(md::Phase::post_force), 0, true, true});
    EXPECT_EQ(f.meta.get(kStress)[3], 0);
}

TEST(Redistribute, DefaultBindingsFollowLoadsAndPrecedeConstraintsAndLangevin)
{
    using namespace cpu::md;
    VirtualSites sites;
    const auto bindings = VirtualSites::Redistribute(sites).default_bindings();
    ASSERT_EQ(bindings.size(), 1u);
    EXPECT_EQ(bindings.front().phase, slot_of(ATV::md::Phase::post_force));
    const auto check = [&](const cpu::Component& component, bool before) {
        for (const auto& b : component.default_bindings())
        {
            if (b.phase == bindings.front().phase)
            {
                if (before)
                {
                    EXPECT_LT(b.order, bindings.front().order) << component.name();
                }
                else
                {
                    EXPECT_GT(b.order, bindings.front().order) << component.name();
                }
                return;
            }
        }
        FAIL() << component.name();
    };
    check(FixEfield{1, 0, 0}, true);
    check(FixOscillatingEfield{1, 0, 0, 1, .001}, true);
    check(FixDfield{1, 0, 0}, true);
    check(FixAddForce{1, 0, 0, 0}, true);
    check(FixWallLJ93{0, -1, 0, 1, 1, 3}, true);
    check(FixWallLJ126{0, -1, 0, 1, 1, 3}, true);
    check(FixWallLJ1043{0, -1, 0, 1, 1, 3}, true);
    check(FixShake{.001}, false);
    check(FixRattle{.001}, false);
    check(FixLangevin{300, 300, 1, .001, 42}, false);
}

TEST(VirtualSites, RedistributeAddsAccumulatedLoadsToSharedParentsOnce)
{
    auto frame = water_parents(2);
    cpu::md::VirtualSites sites;
    sites.add_weighted3(4, 1, 2, 3, .5);
    sites.add_weighted3(5, 1, 2, 3, .25);
    auto fx = frame.span(kAtom_fx);
    fx[0] = 1;
    fx[1] = -2;
    fx[3] = 5;
    fx[3] += 3;
    fx[4] = -4;
    sites.redistribute(frame);
    EXPECT_DOUBLE_EQ(fx[0], 2);
    EXPECT_DOUBLE_EQ(fx[1], -.5);
    EXPECT_DOUBLE_EQ(fx[2], 1.5);
    EXPECT_DOUBLE_EQ(fx[3], 0);
    EXPECT_DOUBLE_EQ(fx[4], 0);
}
