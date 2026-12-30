#include "atomiverse/cpu/potentials/dihedral_quadratic.h"

#include <gtest/gtest.h>
#include <limits>
#include <numbers>

namespace
{
using namespace ATV;
constexpr double pi = std::numbers::pi;

struct DihedralQuadratic : testing::Test
{
    cpu::Frame frame{4};
    cpu::Context ctx;
    cpu::DihedralQuadratic term{{1.5, 0}, {-pi / 2, 0}};

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(16);
        frame.rebuild_tag_index(0, 4);
        frame.add_dihedral(0, 1, 2, 3, 0);
        for (int i = 0; i < 4; ++i)
        {
            frame.span(kAtom_x)[i] = i > 0 ? 4 : 3;
            frame.span(kAtom_y)[i] = i > 1 ? 5 : 4;
            frame.span(kAtom_z)[i] = i > 2 ? 5 : 4;
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
        }
        term.build({ctx, frame});
    }
    void TearDown() override { term.destroy({ctx, frame}); }
};

TEST_F(DihedralQuadratic, KReturnsStiffnessesInTypeOrder)
{
    const auto& torsion = term;
    EXPECT_EQ(torsion.K(), (std::vector<double>{1.5, 0}));
}

TEST_F(DihedralQuadratic, Phi0PreservesUnwrappedTargetsForDisabledTypes)
{
    const std::vector<double> targets{-pi / 2, 4 * pi, pi};
    const cpu::DihedralQuadratic torsion({1.5, 0, 2}, targets);
    EXPECT_EQ(torsion.phi0(), targets);
}

TEST_F(DihedralQuadratic, ConstructorRejectsInvalidCoefficients)
{
    const auto inf = std::numeric_limits<double>::infinity();
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(cpu::DihedralQuadratic({}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::DihedralQuadratic({1}, {0, 1}), std::invalid_argument);
    EXPECT_THROW(cpu::DihedralQuadratic({-1}, {0}), std::invalid_argument);
    for (double bad : {inf, nan})
    {
        EXPECT_THROW(cpu::DihedralQuadratic({bad}, {0}), std::invalid_argument);
        EXPECT_THROW(cpu::DihedralQuadratic({0}, {bad}), std::invalid_argument);
    }
}

TEST_F(DihedralQuadratic, LaunchHonorsRequestsAtPositivePiTie)
{
    // LAMMPS 22 Jul 2025 Update 4, lj, quadratic 1.5 -90 on the fixture,
    // run 0, unnormalized edihed, atom 1 fz and volume * dihedral pressure xz.
    constexpr double energy = 14.804406601634037;
    constexpr double force = 9.42477796076938;
    term.launch({ctx, frame, 0, 0, false, false});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), energy);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyDihedral), energy);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 0);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[4], 0);
    term.launch({ctx, frame, 0, 1, false, true});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 0);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[4], -force);
    term.launch({ctx, frame, 0, 2, true, false});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], force);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[4], -force);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyDihedral), 3 * energy);
}

TEST_F(DihedralQuadratic, LaunchResolvesPermutedTagsAfterFailedRebuild)
{
    term.launch({ctx, frame, 0, 0, false, false});
    cpu::Frame other = frame;
    other.span(kAtom_dihedral_type)(1, 0) = 2;
    EXPECT_THROW(term.launch({ctx, other, 0, 0}), std::runtime_error);
    term.launch({ctx, frame, 0, 1, false, false});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 3 * pi * pi);
    const TagInt tags[] = {2, 3, 1, 0};
    ASSERT_TRUE(frame.restore_import_order(tags, 4));
    term.launch({ctx, frame, 0, 2});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[3], 3 * pi);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], -3 * pi);
}

TEST_F(DihedralQuadratic, LaunchChecksInactiveTopology)
{
    frame.span(kAtom_dihedral_type)(1, 0) = -1;
    EXPECT_THROW(term.launch({ctx, frame, 0, 0}), std::runtime_error);
    frame.span(kAtom_dihedral_type)(1, 0) = 1;
    frame.span(kAtom_dihedral_atom)(1, 2) = 77;
    EXPECT_THROW(term.launch({ctx, frame, 0, 0}), std::runtime_error);
}

TEST_F(DihedralQuadratic, LaunchUsesPositiveTransAndCorrectsOnlyOnce)
{
    frame.span(kAtom_x)[3] = 5;
    frame.span(kAtom_z)[3] = 4;
    cpu::DihedralQuadratic trans({2}, {-4 * pi});
    trans.build({ctx, frame});
    trans.launch({ctx, frame, 0, 0});
    // +pi - (-4pi) - 2pi = 3pi. The sine guard gives zero force at trans.
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 18 * pi * pi);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 0);
    trans.destroy({ctx, frame});
}

TEST_F(DihedralQuadratic, LaunchRejectsCoincidentAtoms)
{
    frame.span(kAtom_x)[0] = 4;
    EXPECT_THROW(term.launch({ctx, frame, 0, 0}), std::runtime_error);
}

TEST_F(DihedralQuadratic, LaunchFloorsAdjacentSine)
{
    // LAMMPS 22 Jul 2025 Update 4, lj, quadratic 1.5 37, positions
    // (3,4.0004,4), (4,4,4), (5,4,4), (5,5,5). run 0, norm no.
    frame.span(kAtom_y)[0] = 4.0004;
    frame.span(kAtom_x)[2] = frame.span(kAtom_x)[3] = 5;
    frame.span(kAtom_y)[2] = 4;
    cpu::DihedralQuadratic guarded({1.5}, {37 * pi / 180});
    guarded.build({ctx, frame});
    guarded.launch({ctx, frame, 0, 0});
    EXPECT_NEAR(frame.meta.get(kEnergyDihedral), 0.611079011743715, 6e-9);
    EXPECT_NEAR(frame.span(kAtom_fy)[0], 1185.7541656010194, 1e-5);
    EXPECT_NEAR(frame.span(kAtom_fx)[1], -0.4743016662541777, 4e-9);
    EXPECT_NEAR(frame.meta.get(kStress)[5], 0.282322411777042, 2e-9);
    guarded.destroy({ctx, frame});
}

TEST_F(DihedralQuadratic, LaunchUsesPositiveFloorForNegativeSine)
{
    // LAMMPS 22 Jul 2025 Update 4, same deck, fixture with l=(3,5,3.999996).
    frame.span(kAtom_x)[3] = 3;
    frame.span(kAtom_z)[3] = 3.999996;
    cpu::DihedralQuadratic guarded({1.5}, {37 * pi / 180});
    guarded.build({ctx, frame});
    guarded.launch({ctx, frame, 0, 0});
    EXPECT_NEAR(frame.meta.get(kEnergyDihedral), 0.625539620839714, 6e-9);
    EXPECT_NEAR(frame.span(kAtom_fz)[0], 0.7749309879150875, 7e-9);
    guarded.destroy({ctx, frame});
}
} // namespace
