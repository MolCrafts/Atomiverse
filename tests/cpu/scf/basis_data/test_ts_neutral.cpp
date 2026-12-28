#include "atomiverse/cpu/scf/basis_data/ts_neutral.h"
#include <gtest/gtest.h>
using ATV::cpu::scf::internal::NeutralAtom;
TEST(NeutralAtom, EvaluatePreservesKnotsSlopesAndSupport)
{
    for (int z : {1, 6, 8})
    {
        NeutralAtom atom(z);
        for (double r : {0., atom.first, 1.23, atom.last + .2})
        {
            auto sample = atom.evaluate(r);
            if (r == atom.first)
            {
                EXPECT_DOUBLE_EQ(sample.density, atom.samples.front().density);
            }
            if (r > atom.last)
            {
                EXPECT_EQ(sample.density, 0);
            }
            double h = 1e-6;
            if (r > atom.first)
            {
                EXPECT_NEAR(sample.slope, (atom.evaluate(r + h).density - atom.evaluate(r - h).density) / (2 * h),
                            1e-9);
            }
        }
    }
}
