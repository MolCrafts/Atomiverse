#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/internal/lj_sf_dipole_sf.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

namespace
{
using ATV::Vec3;
using ATV::cpu::internal::LJSFDipoleSFKernel;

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

TEST(LJSFDipoleSFKernel, ConstructorRejectsInvalidCoefficients)
{
    EXPECT_THROW(LJSFDipoleSFKernel(-1, 1, 2, 3), std::invalid_argument);
    EXPECT_THROW(LJSFDipoleSFKernel(1, 0, 2, 3), std::invalid_argument);
    EXPECT_THROW(LJSFDipoleSFKernel(1, 1, std::numeric_limits<double>::infinity(), 3), std::invalid_argument);
    EXPECT_THROW(LJSFDipoleSFKernel(1, 1, 2, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
}

TEST(LJSFDipoleSFKernel, EvaluateObliqueImagePair)
{
    // (0.35,3.4,4.1), (11.03,2.87,3.56), charges 0.7,-0.45 and moments u,v.
    const Vec3 d{1.32, 0.53, 0.54};
    const LJSFDipoleSFKernel kernel(0.73, 1, 2.5, 3);
    const auto pair = kernel.evaluate(d, 0.7, -0.45, u, v, 1, 0.81);
    EXPECT_NEAR(pair.lj, -0.18209616638319515, 1e-10);
    EXPECT_NEAR(pair.electrostatic, -0.03920016265762186, 1e-10);
    EXPECT_NEAR(pair.lj + pair.electrostatic, -0.221296329040817, 1e-10);
    const Vec3& f = pair.force_i;
    expect_vector(f, {-0.7386968119812629, -0.2898305103549278, -0.30566973299794875});
    expect_vector(pair.torque_i, {0.03391654070799955, 0.022441478097694735, -0.0234469922794857});
    expect_vector(pair.torque_j, {-0.028420057810747676, -0.027029247185105486, 0.014513955597921267});
    ATV::cpu::md::Voigt6 virial;
    virial.add_pair(d.x(), d.y(), d.z(), f.x(), f.y(), f.z());
    constexpr std::array reference{-0.9750797918152685,  -0.15361017048811176, -0.16506165581889223,
                                   -0.38257627366850455, -0.4034840475572925,  -0.16200495848891272};
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(virial.v[k], reference[k], 1e-8 * std::abs(reference[k]));
    // Rotational invariance cancels terms of order one to roundoff.
    EXPECT_LT((d.cross(f) + pair.torque_i + pair.torque_j).norm(), 32 * std::numeric_limits<double>::epsilon());
}

TEST(LJSFDipoleSFKernel, EvaluateNeutralOrientations)
{
    // Sites (4,4,4) and (5.375,4,4), both neutral. Axial then perpendicular moments.
    const LJSFDipoleSFKernel kernel(0, 1, 2.5, 2.5);
    const Vec3 d{-1.375, 0, 0};
    const auto axial = kernel.evaluate(d, 0, 0, Vec3::unit_x(), Vec3::unit_x(), 1, 0.81);
    EXPECT_NEAR(axial.electrostatic, -0.3795225484598047, 1e-10);
    expect_vector(axial.force_i, {1.2352288330032106, 0, 0});
    expect_vector(axial.torque_i, Vec3::zeros());
    expect_vector(axial.torque_j, Vec3::zeros());
    const auto transverse = kernel.evaluate(d, 0, 0, Vec3::unit_x(), Vec3::unit_y(), 1, 0.81);
    EXPECT_EQ(transverse.electrostatic, 0);
    expect_vector(transverse.force_i, {0, -0.414024598319787, 0});
    expect_vector(transverse.torque_i, {0, 0, -0.18976127422990233});
    expect_vector(transverse.torque_j, {0, 0, -0.3795225484598046});
}

TEST(LJSFDipoleSFKernel, EvaluateChargeDipoleSigns)
{
    // Same sites, a single point charge opposite a pure dipole in each order.
    const LJSFDipoleSFKernel kernel(0, 1, 2.5, 2.5);
    const Vec3 d{-1.375, 0, 0};
    const auto pq = kernel.evaluate(d, 0, -0.45, u, Vec3::zeros(), 1, 0.81);
    EXPECT_NEAR(pq.electrostatic, -0.025415470413223156, 1e-11);
    expect_vector(pq.force_i, {0.07246893151014276, 0.016098949000751324, -0.011328890037565745});
    expect_vector(pq.torque_i, {0, 0.015577223801652898, 0.022136054876033068});
    expect_vector(pq.torque_j, Vec3::zeros());
    const auto qp = kernel.evaluate(d, 0.7, 0, Vec3::zeros(), v, 1, 0.81);
    EXPECT_NEAR(qp.electrostatic, 0.028057221818181828, 1e-11);
    expect_vector(qp.force_i, {-0.08000154446280991, -0.03988299299774607, -0.0343179242073629});
    expect_vector(qp.torque_i, Vec3::zeros());
    expect_vector(qp.torque_j, {0, 0.047187145785123986, -0.05483911537190084});
}

TEST(LJSFDipoleSFKernel, EvaluateApproachToCommonCutoff)
{
    // Sites (4,4,4) and (6.49,4,4), charges 0.7,-0.45 and moments u,v.
    const LJSFDipoleSFKernel kernel(0.73, 1, 2.5, 2.5);
    const auto near = kernel.evaluate({-2.49, 0, 0}, 0.7, -0.45, u, v, 1, 0.81);
    EXPECT_NEAR(near.lj, -4.569017120217844e-06, 1e-14);
    EXPECT_NEAR(near.electrostatic, -1.094925368671952e-06, 1e-14);
    expect_vector(near.force_i, {0.0011373411757961633, -1.6140201534003212e-06, -1.3053187136830205e-06});
    expect_vector(near.torque_i, {9.098192299981464e-07, 6.905408897748999e-07, -5.03146952948434e-07});
    expect_vector(near.torque_j, {-9.098192299981464e-07, 2.559702707295821e-06, -3.515763229018366e-06});
    for (double r : {2.5, 2.51})
    {
        const auto pair = kernel.evaluate({-r, 0, 0}, 0.7, -0.45, u, v, 1, 0.81);
        EXPECT_EQ(pair.lj, 0);
        EXPECT_EQ(pair.electrostatic, 0);
        expect_vector(pair.force_i, Vec3::zeros());
        expect_vector(pair.torque_i, Vec3::zeros());
        expect_vector(pair.torque_j, Vec3::zeros());
    }
}

TEST(LJSFDipoleSFKernel, EvaluateIndependentWeightsAndCutoffs)
{
    // At the shorter cutoff only the longer interaction survives, exactly
    // so independent weights rescale these two contributions separately.
    const Vec3 d{2.5, 0, 0};
    const LJSFDipoleSFKernel both(0.73, 1, 3, 3);
    const auto lj = LJSFDipoleSFKernel(0.73, 1, 3, 2.5).evaluate(d, 0.7, -0.45, u, v, 1, 0.81);
    const auto el = LJSFDipoleSFKernel(0.73, 1, 2.5, 3).evaluate(d, 0.7, -0.45, u, v, 1, 0.81);
    EXPECT_EQ(lj.electrostatic, 0);
    EXPECT_EQ(el.lj, 0);
    expect_vector(lj.torque_i, Vec3::zeros());
    expect_vector(lj.torque_j, Vec3::zeros());
    const auto weighted = both.evaluate(d, 0.7, -0.45, u, v, 0.25, 0.81 * 0.5);
    EXPECT_EQ(weighted.lj, 0.25 * lj.lj);
    EXPECT_EQ(weighted.electrostatic, 0.5 * el.electrostatic);
    expect_vector(weighted.force_i, lj.force_i * 0.25 + el.force_i * 0.5);
    expect_vector(weighted.torque_i, el.torque_i * 0.5);
    expect_vector(weighted.torque_j, el.torque_j * 0.5);
}

TEST(LJSFDipoleSFKernel, EvaluateRejectsInteractingCoincidentSites)
{
    const LJSFDipoleSFKernel kernel(0.73, 1, 2.5, 3);
    const auto zero = Vec3::zeros();
    EXPECT_THROW((void)kernel.evaluate(zero, 0, 0, u, v, 0, 1), std::domain_error);
    EXPECT_THROW((void)kernel.evaluate(zero, 0, 0, zero, zero, 1, 0), std::domain_error);
    EXPECT_EQ(kernel.evaluate(zero, 1, 1, u, v, 0, 0).lj, 0);
    EXPECT_EQ(kernel.evaluate(zero, 0, 1, zero, v, 0, 1).electrostatic, 0);
}
} // namespace
