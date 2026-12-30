#include "atomiverse/cpu/path/rest2.h"
#include <gtest/gtest.h>

using namespace ATV;
using cpu::path::kAtomSolute;

namespace
{
class Rest2 : public ::testing::Test
{
  public:
    cpu::Frame f{2};
    cpu::path::Rest2 h{300, 0, 1, 5, 1, 2, 1};
    void SetUp() override
    {
        f.box = cpu::Box::cubic(20);
        f.block("atoms").insert("solute", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
        for (int i = 0; i < 2; ++i)
        {
            f.span(kAtom_tag)[i] = i + 3;
            f.span(kAtom_mass)[i] = 1;
            f.span(kAtom_charge)[i] = 1;
            f.span(kAtomSolute)[i] = i;
        }
        f.span(kAtom_x)[1] = 2;
        f.rebuild_tag_index(0, 2);
    }
};
} // namespace
TEST_F(Rest2, EvaluateRechecksMotionAndChargeInsideSkin)
{
    EXPECT_DOUBLE_EQ(h.evaluate(f, 1), 0.5);
    f.span(kAtom_x)[1] = 2.0625;
    f.span(kAtom_charge)[1] = -2;
    EXPECT_DOUBLE_EQ(h.evaluate(f, 0.25), -1 / 2.0625);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], -1 / (2.0625 * 2.0625));
    f.span(kAtom_x)[1] = 19;
    EXPECT_DOUBLE_EQ(h.evaluate(f, 1), -2);
}
TEST_F(Rest2, ConstructorRejectsInvalidParameters)
{
    EXPECT_THROW(cpu::path::Rest2(0, 0, 1, 5, 1, 2, 1), std::invalid_argument);
    EXPECT_THROW(cpu::path::Rest2(300, 0, 1, NAN, 1, 2, 1), std::invalid_argument);
}
TEST_F(Rest2, EvaluateScalesChannelsAndExcludesBondedPairs)
{
    EXPECT_DOUBLE_EQ(h.evaluate(f, 1), 0.5);
    for (int i : {0, 1})
    {
        for (int j : {0, 1})
        {
            f.span(kAtomSolute)[0] = i;
            f.span(kAtomSolute)[1] = j;
            double w = std::ldexp(1., -i - j);
            EXPECT_DOUBLE_EQ(h.evaluate(f, 0.25), 0.5 * w);
            EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], -0.25 * w);
            EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], 0.5 * w);
        }
    }
    f.add_bond(3, 4, 1);
    EXPECT_DOUBLE_EQ(h.evaluate(f, 0.25), 0.25);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 0.5);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], -1.);
}
TEST_F(Rest2, EvaluateRejectsInvalidScaleOrMembership)
{
    EXPECT_THROW(h.evaluate(f, 0), std::invalid_argument);
    f.span(kAtomSolute)[0] = 2;
    EXPECT_THROW(h.evaluate(f, 1), std::invalid_argument);
    f.block("atoms").erase("solute");
    EXPECT_THROW(h.evaluate(f, 1), std::invalid_argument);
}
TEST_F(Rest2, AttemptRejectsIncompatibleInputsBeforePublishing)
{
    auto g = f;
    f.meta.get(kEnergy) = 7;
    EXPECT_THROW(h.attempt(f, g, 1, 0.25, 1), std::invalid_argument);
    g.span(kAtomSolute)[0] = 1;
    EXPECT_THROW(h.attempt(f, g, 1, 0.25, 0), std::invalid_argument);
    g = f;
    g.span(kAtom_tag)[1] = 3;
    EXPECT_THROW(h.attempt(f, g, 1, 0.25, 0), std::invalid_argument);
    g = f;
    g.box = cpu::Box::cubic(21);
    EXPECT_THROW(h.attempt(f, g, 1, 0.25, 0), std::invalid_argument);
    g = f;
    g.add_bond(3, 4, 1);
    EXPECT_THROW(h.attempt(f, g, 1, 0.25, 0), std::invalid_argument);
    EXPECT_EQ(f.meta.get(kEnergy), 7);
}
TEST_F(Rest2, AttemptUsesStrictBoundaryAndSwapsByTag)
{
    auto g = f;
    std::swap(g.span(kAtom_tag)[0], g.span(kAtom_tag)[1]);
    std::swap(g.span(kAtomSolute)[0], g.span(kAtomSolute)[1]);
    g.span(kAtom_x)[0] = 1;
    g.span(kAtom_x)[1] = 0;
    g.span(kAtom_vy)[0] = 7;
    g.span(kAtom_image)(0, 2) = -3;
    auto d = h.attempt(f, g, 1, 0.25, 0.9);
    ASSERT_FALSE(d.accepted);
    ASSERT_GT(d.probability, 0);
    EXPECT_FALSE(h.attempt(f, g, 1, 0.25, d.probability).accepted);
    EXPECT_EQ(f.span(kAtom_x)[1], 2);
    EXPECT_EQ(f.span(kAtom_vy)[1], 0);
    EXPECT_TRUE(h.attempt(f, g, 1, 0.25, 0).accepted);
    EXPECT_EQ(f.span(kAtom_x)[1], 1);
    EXPECT_EQ(f.span(kAtom_vy)[1], 7);
    EXPECT_EQ(f.span(kAtom_image)(1, 2), -3);
    EXPECT_EQ(g.span(kAtom_image)(0, 2), 0);
    EXPECT_EQ(f.span(kAtom_fx)[1], 1);
    EXPECT_EQ(g.span(kAtom_fx)[0], 0.125);
}
TEST_F(Rest2, AttemptChecksCutoffOnBothSidesOfVerletRebuild)
{
    // The first pair is outside the cutoff. The second is inside, either
    // from the skin of the original list or after a full rebuild.
    for (double distance : {5.03125, 6.0})
    {
        f.span(kAtom_x)[1] = distance;
        auto g = f;
        g.span(kAtom_x)[1] = 4.96875;
        const double inv = 1.0 / 4.96875;
        auto d = h.attempt(f, g, 1, 0.25, 0.99);
        ASSERT_FALSE(d.accepted);
        EXPECT_EQ(d.ui_x, 0);
        EXPECT_EQ(d.uj_x, 0);
        EXPECT_DOUBLE_EQ(d.ui_y, inv);
        EXPECT_DOUBLE_EQ(d.uj_y, 0.5 * inv);
        EXPECT_EQ(f.span(kAtom_fx)[1], 0);
        EXPECT_DOUBLE_EQ(g.span(kAtom_fx)[1], 0.5 * inv * inv);
        EXPECT_DOUBLE_EQ(g.meta.get(kStress)[0], 0.5 * inv);
    }
}

TEST_F(Rest2, EvaluateThreeTypesAgainstReference)
{
    // OpenMM 8.6.1.dev-b399af4 Reference, CustomNonbondedForce (group 0,
    // unshifted 9 Å LJ + Coulomb) and periodic CustomBondForce (group 1,
    // replacing the direct pairs), lambda=1. Virial from X^T F in eV.
    cpu::Frame x(6);
    x.box = cpu::Box::cubic(24);
    x.block("atoms").insert("solute", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    constexpr TagInt tags[] = {7, 2, 11, 4, 13, 6};
    constexpr double q[] = {0.12, -0.18, 0.06, -0.10, 0.16, -0.06};
    constexpr double xyz[][3] = {{1.2, 1.5, 1.7}, {3.7, 1.8, 2.1}, {2.1, 4.8, 2.5},
                                 {4.8, 5.2, 3.2}, {6.8, 2.3, 4.6}, {7.6, 5.1, 5.3}};
    for (int i = 0; i < 6; ++i)
    {
        x.span(kAtom_tag)[i] = tags[i];
        x.span(kAtom_type)[i] = i % 3;
        x.span(kAtomSolute)[i] = i < 3 ? 1 : 0;
        x.span(kAtom_charge)[i] = q[i];
        x.span(kAtom_mass)[i] = 12;
        x.span(kAtom_x)[i] = xyz[i][0];
        x.span(kAtom_y)[i] = xyz[i][1];
        x.span(kAtom_z)[i] = xyz[i][2];
    }
    x.rebuild_tag_index(0, 6);
    x.add_bond(7, 2, 1);
    x.add_bond(2, 11, 2);
    x.add_bond(11, 4, 2);
    x.add_bond(13, 6, 3);
    cpu::path::Rest2 typed{300,
                           {{0, 0, .005, 2.1},
                            {1, 0, .007, 2.3},
                            {0, 2, .009, 2.5},
                            {1, 1, .012, 2.4},
                            {1, 2, .006, 2.2},
                            {2, 2, .008, 2.6}},
                           9,
                           14.3996454784255,
                           {{1, {.45, 2.4}}, {2, {.27, 2.9}}, {3, {.36, 2.7}}}};
    const auto check = [](double actual, double reference) {
        EXPECT_NEAR(actual, reference, 1e-8 * std::abs(reference));
    };
    check(typed.evaluate(x, 1), 0.044705138320340274);
    check(x.meta.get(kEnergyPair), -0.013890324492580453);
    check(x.meta.get(kEnergyBond), 0.058595462812920725);
    constexpr double forces[][3] = {{0.0646468509310287, 0.009586484539177707, 0.009276807588719209},
                                    {-0.11739068559693025, 0.10231354193244051, 0.01678985175927004},
                                    {0.04338484479468816, -0.12277948109999155, -0.022286693313556833},
                                    {0.030702790974454705, 0.0001082783632624744, 0.014671748559952267},
                                    {0.006049700247037972, 0.10853923495008021, 0.004888266142093725},
                                    {-0.027393501350279285, -0.09776805868496935, -0.02333998073647841}};
    for (int i = 0; i < 6; ++i)
    {
        check(x.span(kAtom_fx)[i], forces[i][0]);
        check(x.span(kAtom_fy)[i], forces[i][1]);
        check(x.span(kAtom_fz)[i], forces[i][2]);
    }
    constexpr double virial[] = {-0.28534039342744416, -0.6392112184119944,  -0.05895374994645952,
                                 0.12777626408549914,  -0.04726668608593484, -0.09433698047278044};
    for (int d = 0; d < 6; ++d)
        check(x.meta.get(kStress)[d], virial[d]);
}

TEST_F(Rest2, CoeffsPreserveExternalIdsAndOptionalCutoff)
{
    constexpr int sparse = 1000000000;
    const cpu::path::Rest2 typed{300, {{sparse, 7, 1, 2, 5}, {7, 7, 0, 1}, {sparse, sparse, 0, 1}}, 5, 0, {}};
    const auto& rows = typed.coeffs();
    ASSERT_EQ(rows.size(), 3U);
    EXPECT_EQ(rows[0].type_i, sparse);
    EXPECT_EQ(rows[0].type_j, 7);
    EXPECT_EQ(rows[0].cutoff, 5);
    EXPECT_FALSE(rows[1].cutoff.has_value());
    EXPECT_EQ(h.coeffs().front().sigma, 1);
}
TEST_F(Rest2, BondCoeffsPreserveExternalIds)
{
    constexpr int sparse = 1000000000;
    const cpu::path::Rest2 typed{300, {{7, 7, 1, 2}}, 5, 0, {{sparse, {2, 5}}}};
    EXPECT_EQ(typed.bond_coeffs().at(sparse), std::pair(2., 5.));
    EXPECT_EQ(h.bond_coeffs().at(1), std::pair(2., 1.));
}
TEST_F(Rest2, EvaluateResolvesSparseTypesOnCachedAndPeriodicPairs)
{
    constexpr int sparse = 1000000000;
    cpu::path::Rest2 typed{300, {{0, 0, 0, 1}, {sparse, 0, 1, 1}, {sparse, sparse, 0, 1}}, 5, 0, {}};
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_type)[1] = 0;
    EXPECT_EQ(typed.evaluate(f, 1), 0);
    // At r=2, 4(r^-12-r^-6)=-63/1024. Changing only the type
    // keeps the neighbor list valid. Across the face the force reverses.
    f.span(kAtom_type)[1] = sparse;
    EXPECT_DOUBLE_EQ(typed.evaluate(f, 1), -63. / 1024);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 93. / 512);
    f.span(kAtom_x)[1] = 18;
    EXPECT_DOUBLE_EQ(typed.evaluate(f, 1), -63. / 1024);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], -93. / 512);
    f.span(kAtom_type)[0] = sparse;
    EXPECT_EQ(typed.evaluate(f, 1), 0);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
}

TEST_F(Rest2, EvaluateChecksTypedSingularityOnCacheHit)
{
    cpu::path::Rest2 typed{300, {{0, 0, 0, 1}, {0, 1, 1, 1}, {1, 1, 0, 1}}, 5, 0, {}};
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_type)[1] = 0;
    f.span(kAtom_x)[1] = 0;
    EXPECT_EQ(typed.evaluate(f, 1), 0);
    f.span(kAtom_type)[1] = 1;
    EXPECT_THROW(typed.evaluate(f, 1), std::runtime_error);
}

TEST_F(Rest2, EvaluateTypedBondIgnoresNonbondedCutoff)
{
    cpu::path::Rest2 typed{300, {{0, 0, 1, 1}}, 5, 1, {{9, {2, 5}}}};
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_type)[1] = 0;
    f.span(kAtom_x)[1] = 14;
    f.add_bond(4, 3, 9);
    // Minimum image length 6, mixed weight 1/2.
    EXPECT_DOUBLE_EQ(typed.evaluate(f, .25), .5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], -1);
    EXPECT_DOUBLE_EQ(f.meta.get(kStress)[0], -6);
    EXPECT_EQ(f.meta.get(kEnergyPair), 0);
}
