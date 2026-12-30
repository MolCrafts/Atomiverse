#include "atomiverse/cpu/potentials/dihedral_cosine_shift_exp.h"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>

namespace
{
using namespace ATV;
using Term = cpu::DihedralCosineShiftExp;

struct DihedralCosineShiftExp : testing::Test
{
    cpu::Frame frame{4};
    cpu::Context ctx;
    Term term{{2}, {0}, {0}};

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(16);
        frame.rebuild_tag_index(0, 4);
        frame.add_dihedral(0, 1, 2, 3, 0);
        for (int i = 0; i < 4; ++i)
        {
            frame.span(kAtom_x)[i] = i >= 2 ? 1 : 0;
            frame.span(kAtom_y)[i] = i == 0 ? 1 : 0;
            frame.span(kAtom_z)[i] = i == 3 ? 1 : 0;
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
        }
        term.build({ctx, frame});
    }
    void TearDown() override { term.destroy({ctx, frame}); }
};

TEST_F(DihedralCosineShiftExp, LaunchAddsCosineLimitAndHonorsRequests)
{
    // Unit bonds at phi=pi/2 give E=-1 and dE/dphi=1. Fi and Fl point along z and y.
    frame.meta.get(kEnergy) = 5;
    frame.meta.get(kEnergyDihedral) = 1;
    frame.span(kAtom_fz)[0] = 2;
    frame.meta.get(kStress)[5] = 4;
    term.launch({ctx, frame, 0, 0, false, false});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 4);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyDihedral), 0);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[5], 4);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 2);
    term.launch({ctx, frame, 0, 1, false, true});
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[5], 5);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 2);
    term.launch({ctx, frame, 0, 2, true, false});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 3);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[5], 5);
}

TEST_F(DihedralCosineShiftExp, ConstructorRejectsInvalidTables)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(Term({}, {}, {}), std::invalid_argument);
    EXPECT_THROW(Term({1}, {}, {0}), std::invalid_argument);
    EXPECT_THROW(Term({1}, {0}, {0, 1}), std::invalid_argument);
    EXPECT_THROW(Term({nan}, {0}, {1}), std::invalid_argument);
    EXPECT_THROW(Term({1}, {nan}, {1}), std::invalid_argument);
    EXPECT_THROW(Term({1}, {0}, {std::numeric_limits<double>::infinity()}), std::invalid_argument);
}

TEST_F(DihedralCosineShiftExp, LaunchPreservesPlanarExtremaForSharpWells)
{
    // Both normals exist at cis and trans. The normalized depth is exactly 2 at cis.
    frame.span(kAtom_z)[3] = 0;
    for (double a : {-1000., 0., 1000.})
    {
        Term sharp({2}, {0}, {a});
        sharp.build({ctx, frame});
        for (int sign : {-1, 1})
        {
            frame.span(kAtom_y)[3] = sign;
            frame.meta.get(kEnergyDihedral) = 0;
            sharp.launch({ctx, frame});
            EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyDihedral), sign == 1 ? -2 : 0);
            EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 0);
        }
        sharp.destroy({ctx, frame});
    }
}

TEST_F(DihedralCosineShiftExp, LaunchDifferentiatesSmallAndLargeNonzeroShapes)
{
    // At phi=pi/2, h=1/2. Factor exp(a)-1 as a difference of squares:
    // E=-2/(1+exp(a/2)), dE/dphi=a/(2 sinh(a/2)).
    for (double a : {-1000., -0.0005, 0.0005, 1000.})
    {
        Term well({2}, {0}, {a});
        well.build({ctx, frame});
        frame.meta.get(kEnergyDihedral) = 0;
        frame.span(kAtom_fz)[0] = 0;
        well.launch({ctx, frame});
        EXPECT_NEAR(frame.meta.get(kEnergyDihedral) * (1 + std::exp(a / 2)), -2, 1e-13);
        EXPECT_NEAR(frame.span(kAtom_fz)[0] * 2 * std::sinh(a / 2) / a, 1, 1e-13);
        well.destroy({ctx, frame});
    }
}

TEST_F(DihedralCosineShiftExp, LaunchProjectsTorqueAtTrans)
{
    // A pi/2 shift at trans gives a positive unit derivative in the cosine limit.
    frame.span(kAtom_y)[3] = -1;
    frame.span(kAtom_z)[3] = 0;
    Term shifted({2}, {std::numbers::pi / 2}, {0});
    shifted.build({ctx, frame});
    shifted.launch({ctx, frame});
    EXPECT_NEAR(frame.meta.get(kEnergyDihedral), -1, 2 * std::numeric_limits<double>::epsilon());
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[3], 1);
    shifted.destroy({ctx, frame});
}

TEST_F(DihedralCosineShiftExp, LaunchRejectsUndefinedPlanes)
{
    frame.span(kAtom_y)[0] = 0;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
}

TEST_F(DihedralCosineShiftExp, LaunchRejectsInvalidTopology)
{
    frame.span(kAtom_num_dihedral)[1] = -1;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
    frame.span(kAtom_num_dihedral)[1] = 1;
    frame.span(kAtom_dihedral_type)(1, 0) = 1;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
}

TEST_F(DihedralCosineShiftExp, LaunchRebindsAfterFailedFrameChange)
{
    term.launch({ctx, frame});
    cpu::Frame other(frame);
    other.span(kAtom_dihedral_atom)(1, 0) = 9;
    EXPECT_THROW(term.launch({ctx, other}), std::runtime_error);
    term.launch({ctx, frame});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), -2);
    frame.add_dihedral(3, 2, 1, 0, 0);
    term.launch({ctx, frame});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), -4);
}
} // namespace
