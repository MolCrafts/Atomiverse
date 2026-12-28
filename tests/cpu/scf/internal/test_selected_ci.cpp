#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include "atomiverse/cpu/scf/internal/selected_ci.h"
#include "atomiverse/cpu/scf/rhf.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::scf;
class SelectedSpace : public testing::Test
{
  protected:
    RHF hf{BasisSet::STO3G};
    SelectedCI method{hf};
    xt::xtensor<double, 2> h = xt::zeros<double>({4, 4});
    xt::xtensor<double, 4> g = xt::zeros<double>({4, 4, 4, 4});
};

TEST_F(SelectedSpace, ConstructorRejectsInvalidSectorAndBounds)
{
    EXPECT_THROW(internal::SelectedSpace(method, h, g, 5), std::invalid_argument);
    method.max_space = 1;
    EXPECT_THROW(internal::SelectedSpace(method, h, g, 2), std::invalid_argument);
}
TEST_F(SelectedSpace, EnlargeUsesStrictHalfScaledOrderedDoubles)
{
    method.select_cutoff = 0.5;
    g(2, 1, 3, 0) = 1;
    g(3, 1, 2, 0) = 2;
    internal::SelectedSpace space(method, h, g, 2);
    space.enlarge();
    EXPECT_EQ(space.alphas(), (std::vector<std::uint64_t>{3, 9}));
    // Pass the single screen independently while the ordered double ties.
    g(2, 1, 2, 0) = 2;
    internal::SelectedSpace tied(method, h, g, 2);
    tied.enlarge();
    EXPECT_EQ(tied.alphas(), (std::vector<std::uint64_t>{3, 5, 9}));
    g(2, 1, 3, 0) = 2;
    internal::SelectedSpace more(method, h, g, 2);
    more.enlarge();
    EXPECT_EQ(more.betas(), (std::vector<std::uint64_t>{3, 5, 9, 12}));
}
TEST_F(SelectedSpace, EnlargeRemapsRetainedIntersectionAndDeduplicates)
{
    h.fill(1);
    method.ci_coeff_cutoff = 0.1;
    internal::SelectedSpace space(method, h, g, 1);
    space.enlarge();
    ASSERT_EQ(space.coefficients.size(), 16u);
    space.coefficients[0] = 0.1;
    space.coefficients[6] = std::sqrt(0.99);
    space.enlarge();
    EXPECT_EQ(space.alphas(), enumerate_strings(4, 1));
    EXPECT_EQ(space.coefficients[0], 0.);
    EXPECT_EQ(space.coefficients[6], std::sqrt(0.99));
}
TEST_F(SelectedSpace, ApplyGivesH2ReferenceResidual)
{
    // PySCF 2.15.1, first record.
    // At the HF determinant only the opposite-spin double contributes to r.
    xt::xtensor<double, 2> core = {{-1.2533097866459775, 0.}, {0., -0.4750688487721778}};
    xt::xtensor<double, 4> eri = xt::zeros<double>({2, 2, 2, 2});
    eri(0, 0, 0, 0) = 0.6747559268144483;
    eri(0, 0, 1, 1) = eri(1, 1, 0, 0) = 0.6637114013508135;
    eri(1, 1, 1, 1) = 0.6976515044904629;
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
            eri(i, 1 - i, j, 1 - j) = 0.18121046201519705;
    }
    internal::SelectedSpace space(method, core, eri, 1);
    space.enlarge();
    ASSERT_EQ(space.coefficients.size(), 4u);
    double hc[4];
    space.apply(space.coefficients.data(), hc);
    EXPECT_NEAR(hc[0] + 0.7151043390810812, -1.1167593073964255, 1e-13);
    EXPECT_EQ(hc[1], 0.);
    EXPECT_EQ(hc[2], 0.);
    EXPECT_DOUBLE_EQ(hc[3], 0.18121046201519705);
}

TEST_F(SelectedSpace, PreconditionShiftsDiagonalAndBoundsZeroDenominator)
{
    h(0, 0) = -1;
    internal::SelectedSpace space(method, h, g, 1);
    space.enlarge();
    double direction[] = {2.};
    space.precondition(direction, -2.);
    EXPECT_DOUBLE_EQ(direction[0], 2000.);
    space.precondition(direction, -2. + method.level_shift);
    EXPECT_NEAR(std::abs(direction[0]), 2e15, 1.);
}

TEST_F(SelectedSpace, EnlargeShrinksBothSpinSpaces)
{
    h.fill(1);
    internal::SelectedSpace space(method, h, g, 1);
    space.enlarge();
    space.coefficients[0] = 0;
    space.coefficients[6] = 1;
    method.select_cutoff = 1;
    space.enlarge();
    EXPECT_EQ(space.alphas(), (std::vector<std::uint64_t>{2}));
    EXPECT_EQ(space.betas(), (std::vector<std::uint64_t>{4}));
    EXPECT_EQ(space.coefficients, (std::vector<double>{1}));
}

TEST_F(SelectedSpace, EnlargeThrowsWhenCapacityExhausted)
{
    h.fill(1);
    method.max_strings = 2;
    internal::SelectedSpace space(method, h, g, 2);
    EXPECT_THROW(space.enlarge(), std::length_error);
}
TEST_F(SelectedSpace, ApplyMatchesHermitianSpinSymmetricSlaterCondonColumns)
{
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            h(i, j) = 0.05 * (i + j + 1);
            for (int k = 0; k < 4; ++k)
            {
                for (int l = 0; l < 4; ++l)
                    g(i, j, k, l) = 0.01 * (1 + (i + j) * (k + l));
            }
        }
    }
    internal::SelectedSpace space(method, h, g, 2);
    space.enlarge();
    const auto strings = enumerate_strings(4, 2);
    ASSERT_EQ(space.alphas(), strings);
    ASSERT_EQ(space.betas(), strings);
    double x[36] = {};
    double y[36];
    for (int j = 0; j < 36; ++j)
    {
        x[j] = 1;
        space.apply(x, y);
        x[j] = 0;
        for (int i = 0; i < 36; ++i)
        {
            auto a = strings[i / 6];
            auto b = strings[i % 6];
            auto c = strings[j / 6];
            auto d = strings[j % 6];
            EXPECT_NEAR(y[i], ci_element(a, b, c, d, h, g, 0), 1e-13);
            EXPECT_NEAR(y[i], ci_element(d, c, b, a, h, g, 0), 1e-13);
        }
    }
}
} // namespace
