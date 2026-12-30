#include "atomiverse/cpu/scf/internal/nevpt2_contractions.h"
#include <array>
#include <gtest/gtest.h>
#include <stdexcept>

namespace
{
using ATV::cpu::scf::internal::add_dyall_pattern;

TEST(QDNEVPT2, AddDyallPatternAveragesUnequalReciprocalGaps)
{
    // For E* = -2 and shift 1 the two gaps are 1+8/4=3 and 1+36/9-1=4.
    // Rephasing the second ket changes only the off-diagonal sign.
    for (double sign : {-1., 1.})
    {
        xt::xtensor<double, 2> correction = xt::zeros<double>({2, 2});
        std::array moments{8., 36.};
        add_dyall_pattern(correction, std::array{-2., -1.}, 1, std::array{4., 3. * sign, 0., 9.}, moments);
        EXPECT_DOUBLE_EQ(correction(0, 0), -4. / 3);
        EXPECT_DOUBLE_EQ(correction(1, 1), -9. / 4);
        EXPECT_DOUBLE_EQ(correction(0, 1), -sign * 7 / 8);
    }
}

TEST(QDNEVPT2, AddDyallPatternIgnoresZeroAndThresholdNorms)
{
    xt::xtensor<double, 2> correction = xt::zeros<double>({2, 2});
    std::array moments{0., 0.};
    add_dyall_pattern(correction, std::array{0., 1.}, 0, std::array{0., 0., 0., 1e-14}, moments);
    EXPECT_EQ(xt::sum(xt::abs(correction))(), 0);
}

TEST(QDNEVPT2, AddDyallPatternRecoversScalarQuotient)
{
    xt::xtensor<double, 2> correction = xt::zeros<double>({1, 1});
    std::array moments{6.};
    add_dyall_pattern(correction, std::array{-1.}, 2, std::array{2.}, moments);
    EXPECT_DOUBLE_EQ(correction(0, 0), -2. / (2 + 6. / 2));
}

TEST(QDNEVPT2, AddDyallPatternRejectsSingularGap)
{
    xt::xtensor<double, 2> correction = xt::zeros<double>({1, 1});
    std::array moments{-2.};
    EXPECT_THROW(add_dyall_pattern(correction, std::array{-1.}, 1, std::array{2.}, moments), std::runtime_error);
}
} // namespace
