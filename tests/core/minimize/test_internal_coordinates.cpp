#include "../../../src/core/minimize/internal_coordinates.h"
#include <gtest/gtest.h>
#include <numeric>
#include <xtensor-blas/xlinalg.hpp>

namespace
{
using namespace ATV::minimizer::internal;
constexpr auto open = [](double&, double&, double&) {};
const Vector chain = {0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1};

TEST(InternalCoordinates, NormPreservesExtremeMagnitudes)
{
    for (double scale : {1e-200, 1., 1e200})
        EXPECT_DOUBLE_EQ(norm(Vector{3 * scale, 4 * scale}), 5 * scale);
}

TEST(WilsonMatrix, ApplySatisfiesAdjointAndCosineLaw)
{
    WilsonMatrix b;
    b.prepare({{2, {0, 1}}, {2, {1, 2}}, {3, {0, 1, 2}}, {2, {0, 2}}, {4, {0, 1, 2, 3}}}, std::array{0, 0, 0, 0});
    Vector v = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    Vector u = {3, 4, -1, 2, 5};
    Vector bv(5);
    Vector bt(12);
    Vector q(5);
    ASSERT_TRUE(b.update(chain, open, q));
    EXPECT_NEAR(q[4], std::acos(0.), 1e-14);
    EXPECT_DOUBLE_EQ(b.rows()[2].gradient[0][0], -1);
    b.apply(false, v, bv);
    b.apply(true, u, bt);
    EXPECT_NEAR(bv[3], (bv[0] + bv[1] + bv[2]) / std::sqrt(2.), 1e-13);
    EXPECT_NEAR(std::inner_product(bv.begin(), bv.end(), u.begin(), 0.),
                std::inner_product(v.begin(), v.end(), bt.begin(), 0.), 1e-13);
    auto plus = chain;
    auto minus = chain;
    Vector p(5);
    Vector m(5);
    for (size_t i = 0; i < v.size(); ++i)
    {
        plus[i] += 1e-6 * v[i];
        minus[i] -= 1e-6 * v[i];
    }
    ASSERT_TRUE(b.update(plus, open, p));
    ASSERT_TRUE(b.update(minus, open, m));
    for (int i = 0; i < 5; ++i)
        EXPECT_NEAR(bv[i], (p[i] - m[i]) / 2e-6, 1e-8);
}

TEST(WilsonMatrix, ApplySubtractsPreviousInPlaceWithFixedAndIsolatedSites)
{
    WilsonMatrix b;
    b.prepare({{2, {0, 1}}, {2, {1, 2}}, {2, {0, 1}}}, std::array{1, 0, 0, 0});
    Vector q(3);
    ASSERT_TRUE(b.update(chain, open, q));
    Vector x = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    Vector y = {1, 2, 3};
    b.apply(false, x, y, y, 2);
    EXPECT_EQ(y, (Vector{-7, -1, -11}));
    b.apply(true, y, x, x, 2);
    EXPECT_EQ(x, (Vector{-2, -4, -6, -7, 8, -12, -15, -16, -18, -20, -22, -24}));

    b.prepare(b.rows(), std::array{0, 1, 1, 1});
    ASSERT_TRUE(b.update(chain, open, q));
    b.apply(true, y, x);
    EXPECT_EQ(x, (Vector{0, -18, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}));
}

TEST(WilsonMatrix, SolveMatchesRankSixDenseSvd)
{
    WilsonMatrix b;
    b.prepare({{2, {0, 1}}, {2, {1, 2}}, {2, {2, 3}}, {3, {0, 1, 2}}, {3, {1, 2, 3}}, {4, {0, 1, 2, 3}}, {2, {0, 2}}},
              std::array{0, 0, 0, 0});
    Vector q(7);
    Vector rhs = {2, 1, 4, 6, 3, 8, -4};
    Vector x(12);
    ASSERT_TRUE(b.update(chain, open, q));
    xt::xtensor<double, 2> a = xt::zeros<double>({7, 12});
    for (int i = 0; i < 7; ++i)
    {
        for (int j = 0; j < b.rows()[i].count; ++j)
        {
            for (int k = 0; k < 3; ++k)
                a(i, 3 * b.rows()[i].atom[j] + k) = b.rows()[i].gradient[j][k];
        }
    }
    auto [u, s, vt] = xt::linalg::svd(a, false);
    ASSERT_LT(s(6), 1e-12);
    ASSERT_GT(s(5), 1e-3);
    ASSERT_TRUE(b.solve(false, rhs, x));
    for (int k = 0; k < 12; ++k)
    {
        double expected = 0;
        for (int i = 0; i < 6; ++i)
        {
            for (int j = 0; j < 7; ++j)
                expected += vt(i, k) * u(j, i) * rhs[j] / s(i);
        }
        EXPECT_NEAR(x[k], expected, 1e-11);
    }
}

TEST(WilsonMatrix, SolveProjectsDuplicateRowsWithFixedEndpoint)
{
    WilsonMatrix b;
    b.prepare({{2, {0, 1}}, {2, {0, 1}}}, std::array{1, 0});
    Vector q(2);
    Vector x(6);
    ASSERT_TRUE(b.update(chain, open, q));
    ASSERT_TRUE(b.solve(false, {1, 3}, x));
    EXPECT_EQ(x[1], 0);
    EXPECT_NEAR(x[4], -2, 1e-14);
    ASSERT_TRUE(b.solve(true, x, q));
    for (double v : q)
        EXPECT_NEAR(v, 1, 1e-14);
}

TEST(WilsonMatrix, SolveRemovesFreeRotationBetweenAnchors)
{
    WilsonMatrix b;
    std::vector<Primitive> rows;
    for (int i = 0; i < 4; ++i)
    {
        rows.push_back({2, {0, 1}});
        rows.push_back({2, {1, 2}});
    }
    b.prepare(rows, std::array{1, 0, 1});
    Vector q(8);
    Vector x(9);
    ASSERT_TRUE(b.update(chain, open, q));
    ASSERT_TRUE(b.solve(false, {1, 2, 1, 2, 1, 2, 1, 2}, x));
    EXPECT_EQ(x, (Vector{0, 0, 0, -2, -1, 0, 0, 0, 0}));
    x[5] = 3;
    ASSERT_TRUE(b.solve(true, x, q));
    EXPECT_EQ(q, (Vector{0.25, 0.5, 0.25, 0.5, 0.25, 0.5, 0.25, 0.5}));
    EXPECT_EQ(b.iterations(), 0);
}

TEST(WilsonMatrix, UpdateRejectsSingularGeometry)
{
    WilsonMatrix b;
    Vector x = {0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0};
    Vector q(1);
    for (int n : {3, 4})
    {
        b.prepare({{n, {0, 1, 2, 3}}}, std::array{0, 0, 0, 0});
        EXPECT_FALSE(b.update(x, open, q));
    }
}

TEST(Primitive, ResidualWrapsOnlyProperTorsions)
{
    Primitive p{4, {}};
    EXPECT_NEAR(p.residual(6.4), 6.4 - 2 * std::acos(-1.), 1e-14);
    p.count = 3;
    EXPECT_EQ(p.residual(6.4), 6.4);
}
} // namespace
