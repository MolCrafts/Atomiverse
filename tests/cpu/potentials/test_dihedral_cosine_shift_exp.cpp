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
} // namespace
