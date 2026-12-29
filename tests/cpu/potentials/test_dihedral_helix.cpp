#include "atomiverse/cpu/potentials/dihedral_helix.h"

#include <gtest/gtest.h>

#include <limits>
#include <numbers>

using namespace ATV;

namespace
{
class DihedralHelix : public ::testing::Test
{
  protected:
    cpu::Frame frame{4};
    cpu::Context ctx;
    cpu::DihedralHelix term{{0, 0.73}, {0, -0.28}, {0, 0.41}};

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(12);
        frame.clear_tag_index();
        for (int i = 0; i < 4; ++i)
        {
            frame.span(kAtom_tag)[i] = 40 - 3 * i;
            frame.span(kAtom_x)[i] = i < 2 ? 5 : 6;
            frame.span(kAtom_y)[i] = i == 0 || i == 3 ? 6 : 5;
            frame.span(kAtom_z)[i] = 5;
        }
        frame.rebuild_tag_index(0, 4);
        frame.add_dihedral(40, 37, 34, 31, 1);
        term.build({ctx, frame});
    }
};
} // namespace

TEST_F(DihedralHelix, ConstructorRejectsInvalidTables)
{
    EXPECT_THROW(cpu::DihedralHelix({}, {}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::DihedralHelix({1}, {}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::DihedralHelix({1}, {1}, {std::numeric_limits<double>::infinity()}), std::invalid_argument);
}

TEST_F(DihedralHelix, LaunchUsesSignedRightAngleWithSparseTags)
{
    frame.span(kAtom_y)[3] = 5;
    frame.span(kAtom_z)[3] = 6;
    term.launch({ctx, frame, 0, 0});
    // φ = π/2, cos(φ+π/4) = −1/√2.
    EXPECT_NEAR(frame.meta.get(kEnergyDihedral), 0.73 - 0.28 + 0.41 * (1 - 1 / std::numbers::sqrt2), 1e-14);
}

TEST_F(DihedralHelix, LaunchHasZeroPlanarForce)
{
    term.launch({ctx, frame, 0, 0});
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        for (int i = 0; i < 4; ++i)
            EXPECT_DOUBLE_EQ(frame.span(key)[i], 0);
}

TEST_F(DihedralHelix, LaunchUsesPositiveFloorForNegativeSine)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, dihedral_style helix,
    // coeff 0.73 -0.28 0.41 on the coordinates above, run 0, f[1][3].
    frame.span(kAtom_z)[3] = 5 - 5e-6;
    term.launch({ctx, frame, 0, 0});
    EXPECT_NEAR(frame.span(kAtom_fz)[0], 0.14495881534991015, 1e-9);
}

TEST_F(DihedralHelix, LaunchRejectsUnknownType)
{
    frame.span(kAtom_dihedral_type)(1, 0) = 2;
    EXPECT_THROW(term.launch({ctx, frame, 0, 0}), std::runtime_error);
}

TEST_F(DihedralHelix, LaunchRejectsExcessCount)
{
    frame.span(kAtom_num_dihedral)[1] = frame.meta.get(kDihedralPerAtom) + 1;
    EXPECT_THROW(term.launch({ctx, frame, 0, 0}), std::runtime_error);
}

TEST_F(DihedralHelix, LaunchChecksPartnersOfInactiveType)
{
    frame.span(kAtom_dihedral_type)(1, 0) = 0;
    frame.span(kAtom_dihedral_atom)(1, 0) = 99;
    EXPECT_THROW(term.launch({ctx, frame, 0, 0}), std::runtime_error);
    frame.span(kAtom_dihedral_atom)(1, 0) = 40;
    term.launch({ctx, frame, 0, 0});
    EXPECT_EQ(frame.meta.get(kEnergy), 0);
}
