#include "atomiverse/cpu/potentials/dihedral_spherical.h"

#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace ATV;
using Term = cpu::DihedralSpherical;

struct DihedralSpherical : testing::Test
{
    cpu::Frame frame{4};
    cpu::Context ctx;
    // E = -2 cos(phi). A zero first factor still has slope 2 at pi/2.
    Term term{{{}, {{2, -1, 0, 0, 0, 1, 2, 0, 2, 2}}}};

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(16);
        frame.rebuild_tag_index(0, 4);
        frame.add_dihedral(0, 1, 2, 3, 1);
        for (int i = 0; i < 4; ++i)
        {
            frame.span(kAtom_x)[i] = static_cast<double>(i > 0);
            frame.span(kAtom_y)[i] = static_cast<double>(i > 1);
            frame.span(kAtom_z)[i] = static_cast<double>(i > 2);
            frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
        }
        term.build({ctx, frame});
    }
    void TearDown() override { term.destroy({ctx, frame}); }
};

TEST_F(DihedralSpherical, ConstructorRejectsInvalidCoefficients)
{
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(Term(std::vector<std::vector<cpu::SphericalTerm>>{}), std::invalid_argument);
    EXPECT_THROW(Term(std::vector<std::vector<cpu::SphericalTerm>>(2)), std::invalid_argument);
    auto rows = term.terms();
    rows[1][0].C = inf;
    EXPECT_THROW((void)Term(rows), std::invalid_argument);
    rows[1][0].C = 1;
    rows[1][0].b = inf;
    EXPECT_THROW((void)Term(rows), std::invalid_argument);
}

TEST_F(DihedralSpherical, LaunchHonorsIndependentForceAndVirialRequests)
{
    // Unit steps in x,y,z. F_iz=2, F_lx=-2, W_xz=-2.
    frame.meta.get(kStress)[4] = 3;
    frame.span(kAtom_fz)[0] = 5;
    term.launch({ctx, frame, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyDihedral), 0);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[4], 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 5);
    term.launch({ctx, frame, 0, 1, true, false});
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[4], 1);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 7);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[3], -2);

    // Trans, with no row change. Each launch adds -2 cos(pi) = 2.
    frame.span(kAtom_x)[3] = 2;
    frame.span(kAtom_z)[3] = 0;
    frame.meta.get(kEnergy) = 3;
    term.launch({ctx, frame, 0, 2, false, false});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 5);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyDihedral), 2);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 7);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[4], 1);
}

TEST_F(DihedralSpherical, LaunchRejectsMissingRowsAndPartnersBeforeCaching)
{
    for (const int type : {-1, 0, 2})
    {
        frame.span(kAtom_dihedral_type)(1, 0) = type;
        EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
    }
    frame.span(kAtom_dihedral_type)(1, 0) = 1;
    frame.span(kAtom_num_dihedral)[1] = -1;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
    frame.span(kAtom_num_dihedral)[1] = 1;
    frame.span(kAtom_dihedral_atom)(1, 0) = 9;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
    frame.span(kAtom_dihedral_atom)(1, 0) = 0;
    term.launch({ctx, frame});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 2);
    frame.add_dihedral(3, 2, 1, 0, 1);
    term.launch({ctx, frame});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[0], 6);
}

TEST_F(DihedralSpherical, LaunchRejectsUndefinedPlane)
{
    frame.span(kAtom_z)[3] = 0;
    frame.span(kAtom_y)[3] = 2;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
}
} // namespace
