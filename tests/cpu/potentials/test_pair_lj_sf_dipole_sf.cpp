#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/potentials/pair_lj_sf_dipole_sf.h"
#include "cpu/neighbor/all_pairs_list.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

namespace
{
using namespace ATV;

TEST(PairLJSFDipoleSF, ConstructorDerivesCutoffsAndRejectsNonfiniteScale)
{
    cpu::PairLJSFDipoleSF pair({{0, 0, 1, 1, 4}}, 2);
    EXPECT_EQ(pair.cut_coul(), 2);
    EXPECT_EQ(pair.scale(), 1);
    EXPECT_EQ(pair.neighbor_cutoff(), 4);
    EXPECT_THROW(cpu::PairLJSFDipoleSF({{0, 0, 1, 1}}, 2, 3, std::numeric_limits<double>::infinity()),
                 std::invalid_argument);
}

TEST(PairLJSFDipoleSF, SetElectrostaticsUpdatesReachAndValidatesBeforeChangingIt)
{
    cpu::PairLJSFDipoleSF pair({{0, 0, 1, 1}}, 2);
    pair.set_electrostatics(1, 0, .5, 4);
    EXPECT_EQ(pair.neighbor_cutoff(), 4);
    EXPECT_THROW(pair.set_electrostatics(0, 1, .5, 0), std::invalid_argument);
    EXPECT_EQ(pair.neighbor_cutoff(), 4);
    pair.set_electrostatics(0, 1, .25, 3);
    EXPECT_EQ(pair.neighbor_cutoff(), 3);
}

TEST(PairLJSFDipoleSF, ElectrostaticsResolvesUnorderedOverridesAndMixedRadii)
{
    cpu::PairLJSFDipoleSF pair({{1, 1, 1, 1, 3}, {2, 2, 1, 1, 5}}, 2.5, 3);
    const auto& view = std::as_const(pair);
    EXPECT_EQ(view.electrostatics(1, 2), std::make_pair(1., 4.));
    pair.set_electrostatics(2, 1, .75);
    EXPECT_EQ(view.electrostatics(1, 2), std::make_pair(.75, 4.));
    pair.set_electrostatics(2, 2, 1, 6);
    EXPECT_EQ(view.electrostatics(2, 1), std::make_pair(.75, 4.5));
    pair.set_electrostatics(1, 2, .5, 2);
    EXPECT_EQ(view.electrostatics(2, 1), std::make_pair(.5, 2.));
    pair.set_electrostatics(2, 1, .25);
    EXPECT_EQ(view.electrostatics(1, 2), std::make_pair(.25, 2.));
    EXPECT_EQ(view.electrostatics(2, 1), view.electrostatics(1, 2));
    EXPECT_EQ(view.scale(), 1);
    EXPECT_EQ(view.cut_coul(), 3);
    EXPECT_THROW((void)view.electrostatics(1, -1), std::invalid_argument);
}

struct TwoSites
{
    cpu::Frame frame{2};
    cpu::Context ctx;
    cpu::PairList list = atv_test::all_pairs_half(2);

    TwoSites(const Vec3& d, double qi, double qj, const Vec3& first, const Vec3& second)
    {
        ctx.md.pair_list = &list;
        frame.span(kAtom_tag)[0] = 1;
        frame.span(kAtom_tag)[1] = 2;
        frame.span(kAtom_type)[0] = 0;
        frame.span(kAtom_type)[1] = 1;
        frame.span(kAtom_charge)[0] = qi;
        frame.span(kAtom_charge)[1] = qj;
        frame.span(kAtom_x)[0] = d.x();
        frame.span(kAtom_y)[0] = d.y();
        frame.span(kAtom_z)[0] = d.z();
        for (int k = 0; k < 3; ++k)
        {
            const auto key = cpu::kPointMoments[k];
            frame.block("atoms").insert(key.key, cpu::kMomentColumn);
            frame.span(key)[0] = first[k];
            frame.span(key)[1] = second[k];
        }
    }

    void bond()
    {
        frame.rebuild_tag_index(0, 2);
        frame.add_bond(1, 2, 0);
        frame.build_special_list();
    }
};

TEST(PairLJSFDipoleSF, LaunchMixesCutoffsAndScalesBondedCrossTerms)
{
    TwoSites sites({-2, 0, 0}, 1, -1, Vec3::zeros(), Vec3::unit_y());
    sites.bond();
    auto& frame = sites.frame;
    auto& ctx = sites.ctx;
    cpu::PairLJSFDipoleSF pair({{0, 0, .25, .5, 3}, {1, 1, 4, 1.5, 5}}, 6);
    pair.set_electrostatics(1, 0, .5);
    pair.set_special_bonds(.25, 1, 1, .5, 1, 1);
    pair.build({ctx, frame});
    pair.launch({ctx, frame});
    // Mixed eps=sigma=1, L=C=4. The r² tangent uses g(4)=24(2/4^12-1/4^6)/16.
    constexpr double g = 1.5 * (2. / 16777216 - 1. / 4096);
    constexpr double lj = 1. / 4096 - 1. / 64 - (1. / 16777216 - 1. / 4096) - 1.5 * g;
    EXPECT_DOUBLE_EQ(frame.meta.get(kPointEnergies[0]), lj);
    // At t=1/2 the charge and mixed energy factors are 1/4 and 1/2.
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyPair), lj - 1. / 32);
    EXPECT_DOUBLE_EQ(frame.span(cpu::kPointTorques[2])[1], -1. / 32);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], -1. / 64);
    EXPECT_THROW(pair.set_electrostatics(0, 1, 0), std::logic_error);
}

struct Sample
{
    double lj{}, electrostatic{}, total{};
    Vec3 force_i, torque_i, torque_j;
    MetaF64x6 virial{};
};

Sample sample(double epsilon, double lj_cut, double coul_cut, const Vec3& d, double qi, double qj, const Vec3& first,
              const Vec3& second, double lj_weight = 1, double coul_weight = 1)
{
    TwoSites sites(d, qi, qj, first, second);
    cpu::PairLJSFDipoleSF pair({{0, 1, epsilon, 1}}, lj_cut, coul_cut, .81);
    if (lj_weight != 1 || coul_weight != 1)
    {
        sites.bond();
        pair.set_special_bonds(lj_weight, 1, 1, coul_weight, 1, 1);
    }
    auto& frame = sites.frame;
    pair.build({sites.ctx, frame});
    pair.launch({sites.ctx, frame});
    const auto torque = [&](int i) {
        return Vec3{frame.span(cpu::kPointTorques[0])[i], frame.span(cpu::kPointTorques[1])[i],
                    frame.span(cpu::kPointTorques[2])[i]};
    };
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        EXPECT_EQ(frame.span(key)[0], -frame.span(key)[1]);
    return {frame.meta.get(kPointEnergies[0]),
            frame.meta.get(kPointEnergies[1]) + frame.meta.get(kPointEnergies[2]) + frame.meta.get(kPointEnergies[3]),
            frame.meta.get(kEnergyPair),
            {frame.span(kAtom_fx)[0], frame.span(kAtom_fy)[0], frame.span(kAtom_fz)[0]},
            torque(0),
            torque(1),
            frame.meta.get(kStress)};
}

// LAMMPS 2025-07-22 update 4, units lj, atom_style hybrid sphere dipole,
// periodic 12 x 13 x 14, pair_style lj/sf/dipole/sf L C,
// pair_coeff 1 1 epsilon 1 scale 0.81, run 0, thermo_modify norm no.
// Compare evdwl, ecoul, f[1], torque[1,2] and vol * p{xx,yy,zz,xy,xz,yz}.
const Vec3 u{0.31, -0.27, 0.19};
const Vec3 v{-0.22, 0.43, 0.37};

void expect_vector(const Vec3& actual, const Vec3& reference)
{
    for (int k = 0; k < 3; ++k)
        EXPECT_NEAR(actual[k], reference[k], 1e-8 * std::abs(reference[k])) << k;
}

TEST(PairLJSFDipoleSF, LaunchObliqueImagePair)
{
    // (0.35,3.4,4.1), (11.03,2.87,3.56), charges 0.7,-0.45 and moments u,v.
    const Vec3 d{1.32, 0.53, 0.54};
    const auto pair = sample(0.73, 2.5, 3, d, 0.7, -0.45, u, v);
    EXPECT_NEAR(pair.lj, -0.18209616638319515, 1e-10);
    EXPECT_NEAR(pair.electrostatic, -0.03920016265762186, 1e-10);
    EXPECT_NEAR(pair.total, -0.221296329040817, 1e-10);
    const Vec3& f = pair.force_i;
    expect_vector(f, {-0.7386968119812629, -0.2898305103549278, -0.30566973299794875});
    expect_vector(pair.torque_i, {0.03391654070799955, 0.022441478097694735, -0.0234469922794857});
    expect_vector(pair.torque_j, {-0.028420057810747676, -0.027029247185105486, 0.014513955597921267});
    constexpr std::array reference{-0.9750797918152685,  -0.15361017048811176, -0.16506165581889223,
                                   -0.38257627366850455, -0.4034840475572925,  -0.16200495848891272};
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(pair.virial[k], reference[k], 1e-8 * std::abs(reference[k]));
    // Rotational invariance cancels terms of order one to roundoff.
    EXPECT_LT((d.cross(f) + pair.torque_i + pair.torque_j).norm(), 32 * std::numeric_limits<double>::epsilon());
}

TEST(PairLJSFDipoleSF, LaunchNeutralOrientations)
{
    // Sites (4,4,4) and (5.375,4,4), both neutral. Axial then perpendicular moments.
    const Vec3 d{-1.375, 0, 0};
    const auto axial = sample(0, 2.5, 2.5, d, 0, 0, Vec3::unit_x(), Vec3::unit_x());
    EXPECT_NEAR(axial.electrostatic, -0.3795225484598047, 1e-10);
    expect_vector(axial.force_i, {1.2352288330032106, 0, 0});
    expect_vector(axial.torque_i, Vec3::zeros());
    expect_vector(axial.torque_j, Vec3::zeros());
    const auto transverse = sample(0, 2.5, 2.5, d, 0, 0, Vec3::unit_x(), Vec3::unit_y());
    EXPECT_EQ(transverse.electrostatic, 0);
    expect_vector(transverse.force_i, {0, -0.414024598319787, 0});
    expect_vector(transverse.torque_i, {0, 0, -0.18976127422990233});
    expect_vector(transverse.torque_j, {0, 0, -0.3795225484598046});
}

TEST(PairLJSFDipoleSF, LaunchChargeDipoleSigns)
{
    // Same sites, a single point charge opposite a pure dipole in each order.
    const Vec3 d{-1.375, 0, 0};
    const auto pq = sample(0, 2.5, 2.5, d, 0, -0.45, u, Vec3::zeros());
    EXPECT_NEAR(pq.electrostatic, -0.025415470413223156, 1e-11);
    expect_vector(pq.force_i, {0.07246893151014276, 0.016098949000751324, -0.011328890037565745});
    expect_vector(pq.torque_i, {0, 0.015577223801652898, 0.022136054876033068});
    expect_vector(pq.torque_j, Vec3::zeros());
    const auto qp = sample(0, 2.5, 2.5, d, 0.7, 0, Vec3::zeros(), v);
    EXPECT_NEAR(qp.electrostatic, 0.028057221818181828, 1e-11);
    expect_vector(qp.force_i, {-0.08000154446280991, -0.03988299299774607, -0.0343179242073629});
    expect_vector(qp.torque_i, Vec3::zeros());
    expect_vector(qp.torque_j, {0, 0.047187145785123986, -0.05483911537190084});
}

TEST(PairLJSFDipoleSF, LaunchApproachToCommonCutoff)
{
    // Sites (4,4,4) and (6.49,4,4), charges 0.7,-0.45 and moments u,v.
    const auto near = sample(0.73, 2.5, 2.5, {-2.49, 0, 0}, 0.7, -0.45, u, v);
    EXPECT_NEAR(near.lj, -4.569017120217844e-06, 1e-14);
    EXPECT_NEAR(near.electrostatic, -1.094925368671952e-06, 1e-14);
    expect_vector(near.force_i, {0.0011373411757961633, -1.6140201534003212e-06, -1.3053187136830205e-06});
    expect_vector(near.torque_i, {9.098192299981464e-07, 6.905408897748999e-07, -5.03146952948434e-07});
    expect_vector(near.torque_j, {-9.098192299981464e-07, 2.559702707295821e-06, -3.515763229018366e-06});
    for (double r : {2.5, 2.51})
    {
        const auto pair = sample(0.73, 2.5, 2.5, {-r, 0, 0}, 0.7, -0.45, u, v);
        EXPECT_EQ(pair.lj, 0);
        EXPECT_EQ(pair.electrostatic, 0);
        expect_vector(pair.force_i, Vec3::zeros());
        expect_vector(pair.torque_i, Vec3::zeros());
        expect_vector(pair.torque_j, Vec3::zeros());
    }
}

TEST(PairLJSFDipoleSF, LaunchIndependentWeightsAndCutoffs)
{
    // At the shorter cutoff only the longer interaction survives,
    // so independent weights rescale these two contributions separately.
    const Vec3 d{2.5, 0, 0};
    const auto lj = sample(0.73, 3, 2.5, d, 0.7, -0.45, u, v);
    const auto el = sample(0.73, 2.5, 3, d, 0.7, -0.45, u, v);
    EXPECT_EQ(lj.electrostatic, 0);
    EXPECT_EQ(el.lj, 0);
    expect_vector(lj.torque_i, Vec3::zeros());
    expect_vector(lj.torque_j, Vec3::zeros());
    const auto weighted = sample(0.73, 3, 3, d, 0.7, -0.45, u, v, 0.25, 0.5);
    EXPECT_EQ(weighted.lj, 0.25 * lj.lj);
    EXPECT_EQ(weighted.electrostatic, 0.5 * el.electrostatic);
    expect_vector(weighted.force_i, lj.force_i * 0.25 + el.force_i * 0.5);
    expect_vector(weighted.torque_i, el.torque_i * 0.5);
    expect_vector(weighted.torque_j, el.torque_j * 0.5);
}

TEST(PairLJSFDipoleSF, LaunchRejectsInteractingCoincidentSites)
{
    const auto zero = Vec3::zeros();
    TwoSites dipoles(zero, 0, 0, u, v);
    dipoles.bond();
    cpu::PairLJSFDipoleSF electric({{0, 1, .73, 1}}, 2.5, 3);
    electric.set_special_bonds(0, 1, 1, 1, 1, 1);
    electric.build({dipoles.ctx, dipoles.frame});
    EXPECT_THROW(electric.launch({dipoles.ctx, dipoles.frame}), std::runtime_error);

    TwoSites neutral(zero, 0, 0, zero, zero);
    neutral.bond();
    cpu::PairLJSFDipoleSF lj({{0, 1, .73, 1}}, 2.5, 3);
    lj.set_special_bonds(1, 1, 1, 0, 1, 1);
    lj.build({neutral.ctx, neutral.frame});
    EXPECT_THROW(lj.launch({neutral.ctx, neutral.frame}), std::runtime_error);

    const auto excluded = sample(.73, 2.5, 3, zero, 1, 1, u, v, 0, 0);
    EXPECT_EQ(excluded.lj, 0);
    EXPECT_EQ(excluded.electrostatic, 0);
    expect_vector(excluded.force_i, zero);
    expect_vector(excluded.torque_i, zero);
    expect_vector(excluded.torque_j, zero);
    EXPECT_EQ(sample(.73, 2.5, 3, zero, 0, 1, zero, v, 0, 1).electrostatic, 0);
}
} // namespace
