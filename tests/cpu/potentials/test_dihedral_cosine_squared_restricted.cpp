#include "atomiverse/cpu/potentials/dihedral_cosine_squared_restricted.h"

#include <gtest/gtest.h>
#include <limits>
#include <numbers>

namespace
{
using namespace ATV;
using Term = cpu::DihedralCosineSquaredRestricted;

struct DihedralCosineSquaredRestricted : testing::Test
{
    cpu::Frame frame{4};
    cpu::Context ctx;
    Term term{{2}, {2 * std::numbers::pi / 3}};

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(16);
        frame.rebuild_tag_index(0, 4);
        frame.add_dihedral(0, 1, 2, 3, 0);
        for (int i = 0; i < 4; ++i)
        {
            frame.span(kAtom_x)[i] = i >= 2 ? 1 : 0;
            frame.span(kAtom_y)[i] = i == 3 ? 3 : static_cast<int>(i == 0);
            frame.span(kAtom_z)[i] = i == 3 ? 4 : 0;
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
        }
        term.build({ctx, frame});
    }
    void TearDown() override { term.destroy({ctx, frame}); }
};

TEST_F(DihedralCosineSquaredRestricted, ConstructorRejectsInvalidTables)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(Term({}, {}), std::invalid_argument);
    EXPECT_THROW(Term({1, 2}, {0}), std::invalid_argument);
    EXPECT_THROW(Term({nan}, {0}), std::invalid_argument);
    EXPECT_THROW(Term({1}, {nan}), std::invalid_argument);
}

TEST_F(DihedralCosineSquaredRestricted, LaunchAddsFullDerivativeAndHonorsRequests)
{
    // Bulacu restricted torsion at c=3/5, sin(phi)=4/5. K=2, p=-1/2:
    // U=2(11/10)^2/(16/25), dU/dphi=-4(11/10)(13/10)/(4/5)^3.
    frame.meta.get(kEnergy) = 5;
    frame.meta.get(kEnergyDihedral) = 1;
    frame.span(kAtom_fz)[0] = 2;
    frame.meta.get(kStress)[5] = 4;
    term.launch({ctx, frame, 0, 0, false, false});
    EXPECT_NEAR(frame.meta.get(kEnergy), 8.78125, 1e-13);
    EXPECT_NEAR(frame.meta.get(kEnergyDihedral), 4.78125, 1e-13);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[5], 4);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 2);
    term.launch({ctx, frame, 0, 1, false, true});
    EXPECT_NEAR(frame.meta.get(kStress)[5], 4 - 7.15, 1e-13);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 2);
    term.launch({ctx, frame, 0, 2, true, false});
    EXPECT_NEAR(frame.span(kAtom_fz)[0], 2 - 11.171875, 1e-13);
    EXPECT_NEAR(frame.meta.get(kStress)[5], 4 - 7.15, 1e-13);
}

TEST_F(DihedralCosineSquaredRestricted, LaunchRejectsInvalidTopology)
{
    frame.span(kAtom_num_dihedral)[1] = -1;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
    frame.span(kAtom_num_dihedral)[1] = 1;
    frame.span(kAtom_dihedral_type)(1, 0) = 1;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
    frame.span(kAtom_dihedral_type)(1, 0) = 0;
    frame.span(kAtom_dihedral_atom)(1, 0) = 9;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
    frame.meta.get(kDihedralPerAtom) = frame.span(kAtom_dihedral_type).cols() + 1;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
}

TEST_F(DihedralCosineSquaredRestricted, LaunchRebindsAfterFailedFrameChange)
{
    term.launch({ctx, frame});
    cpu::Frame other(frame);
    other.span(kAtom_dihedral_atom)(1, 0) = 9;
    EXPECT_THROW(term.launch({ctx, other}), std::runtime_error);
    term.launch({ctx, frame});
    EXPECT_NEAR(frame.meta.get(kEnergy), 2 * 3.78125, 1e-13);
    frame.add_dihedral(3, 2, 1, 0, 0);
    term.launch({ctx, frame});
    EXPECT_NEAR(frame.meta.get(kEnergy), 4 * 3.78125, 1e-13);
}

TEST_F(DihedralCosineSquaredRestricted, LaunchRejectsSingularGeometry)
{
    frame.span(kAtom_z)[3] = 0;
    for (int y : {-1, 1, 0})
    {
        frame.span(kAtom_y)[3] = y;
        EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
    }

    // Coplanar with sin(ijk) = 1/sqrt(2048² + 1). The 0.001 floor gives
    // c = 1000/sqrt(4194305) and U = 2(c + 1/2)² / (1 - c²).
    frame.span(kAtom_x)[0] = -1;
    frame.span(kAtom_y)[0] = 1.0 / 2048;
    frame.span(kAtom_y)[3] = 1;
    term.launch({ctx, frame});
    EXPECT_NEAR(frame.meta.get(kEnergyDihedral), 2.564925073930392, 1e-13);
}
} // namespace
