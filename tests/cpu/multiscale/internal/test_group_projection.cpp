/// @file tests/cpu/multiscale/internal/test_group_projection.cpp
#include "atomiverse/cpu/multiscale/internal/group_projection.h"

#include <array>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

using ATV::Vec3;
using ATV::cpu::multiscale::internal::GroupProjection;

namespace
{

constexpr std::array atom_mass{1., 2., 1., 1.};
constexpr std::array node_mass{8. / 3, 8. / 3, 8. / 3};
constexpr std::array weights{.75, .125, .125, .5, .375, .125, .25, .375, .375, .5, .125, .375};
constexpr double tolerance = 1e-12;

constexpr std::array masses{1., 2., 3.};
constexpr std::array lumped{3., 4.};
constexpr std::array interpolation{1., 0., .5, .5, 0., 1.};
constexpr std::array test_weight{2., 4., 1.};

} // namespace

TEST(GroupProjection, ProjectMatchesTwoBodyMomentumBalance)
{
    // One constraint gives the center-of-mass velocity (2 a + 3 b) / 5.
    GroupProjection projection(std::array{2.}, std::array{3.}, std::array{1.});
    std::array atoms{Vec3{4, -1, 8}};
    std::array nodes{Vec3{-1, 4, -2}};
    std::array<Vec3, 1> pa;
    std::array<Vec3, 1> pn;
    projection.project(atoms, nodes, pa, pn);
    EXPECT_LT((atoms[0] - Vec3{1, 2, 2}).norm(), tolerance);
    EXPECT_LT((nodes[0] - atoms[0]).norm(), tolerance);
    EXPECT_LT((pa[0] - Vec3{-6, 6, -12}).norm(), tolerance);
    EXPECT_LT((pa[0] + pn[0]).norm(), tolerance);
}

TEST(GroupProjection, ProjectMatchesConstrainedMassSystem)
{
    // Exact rational elimination (SymPy 1.13.1) with the above masses and H.
    // [M Cᵀ; C 0] [x; λ] = [M e₀; 0], C = Hᵀ A [I −H]. First seven entries x:
    constexpr std::array exact{733345. / 1724471, -84044. / 1724471, 580402. / 1724471, -326680. / 1724471,
                               90603. / 492706,   1083. / 492706,    5331. / 492706};
    const Vec3 initial{1, -2, 3};
    const std::array<Vec3, 7> position{
        {{.5, .5, 0}, {1.5, .5, 0}, {1.5, 1.5, 0}, {.5, 1.5, 0}, {0, 0, 0}, {4, 0, 0}, {0, 4, 0}}};
    std::array<Vec3, 7> field{};
    std::array<Vec3, 7> impulse{};
    field[0] = initial;
    auto atoms = std::span(field).first<4>();
    auto nodes = std::span(field).last<3>();
    GroupProjection projection(atom_mass, node_mass, weights);
    projection.project(atoms, nodes, std::span(impulse).first<4>(), std::span(impulse).last<3>());
    Vec3 balance = Vec3::zeros();
    Vec3 moment = Vec3::zeros();
    double work = 0;
    double loss = .5 * initial.norm_squared();
    for (std::size_t i = 0; i < field.size(); ++i)
    {
        const double mass = i < 4 ? atom_mass[i] : node_mass[i - 4];
        EXPECT_LT((field[i] - initial * exact[i]).norm(), tolerance);
        EXPECT_LT((impulse[i] - initial * (mass * (exact[i] - (i == 0 ? 1 : 0)))).norm(), tolerance);
        balance = balance + impulse[i];
        moment = moment + position[i].cross(impulse[i]);
        work += impulse[i].dot(field[i]);
        loss -= .5 * mass * field[i].norm_squared();
    }
    EXPECT_LT(balance.norm(), tolerance);
    EXPECT_LT(moment.norm(), tolerance);
    EXPECT_NEAR(work, 0, tolerance);
    EXPECT_NEAR(loss, initial.norm_squared() * 495563 / 1724471, tolerance);

    std::array<Vec3, 3> residual;
    projection.residual(atoms, nodes, residual);
    for (const auto& r : residual)
        EXPECT_LT(r.norm(), tolerance);
    projection.project(atoms, nodes, std::span(impulse).first<4>(), std::span(impulse).last<3>());
    for (const auto& p : impulse)
        EXPECT_LT(p.norm(), tolerance);
}

TEST(GroupProjection, ProjectSeparatesTestWeightsFromInertia)
{
    // C = [2 2 0 -3 -1; 0 2 1 -1 -2]. The exact solution x satisfies
    // C x = 0 and M (x - initial) = -Cᵀ (4, -6)ᵀ. A common scaling of D cancels.
    constexpr std::array exact{2., 2., 7., 1., 5.};
    constexpr std::array reaction{-8., 4., 6., 6., -8.};
    const Vec3 v{1, -2, .5};
    for (double scale : {1., 1e-180, 1e180})
    {
        GroupProjection projection(masses, lumped, interpolation, std::array{2 * scale, 4 * scale, scale});
        std::array field{v * 10, Vec3::zeros(), v * 5, v * -1, v * 7};
        std::array<Vec3, 5> impulse;
        projection.project(std::span(field).first<3>(), std::span(field).last<2>(), std::span(impulse).first<3>(),
                           std::span(impulse).last<2>());
        Vec3 balance = Vec3::zeros();
        double work = 0;
        for (std::size_t i = 0; i < field.size(); ++i)
        {
            EXPECT_LT((field[i] - v * exact[i]).norm(), tolerance);
            EXPECT_LT((impulse[i] - v * reaction[i]).norm(), tolerance);
            balance = balance + impulse[i];
            work += impulse[i].dot(field[i]);
        }
        EXPECT_LT(balance.norm(), tolerance);
        EXPECT_NEAR(work, 0, tolerance);
    }
}

TEST(GroupProjection, ResidualUsesIndependentTestWeightsOnBothSides)
{
    const GroupProjection projection(masses, lumped, interpolation, test_weight);
    const Vec3 v{1, -2, .5};
    std::array<Vec3, 2> residual;
    projection.residual(std::array{v * 10, Vec3::zeros(), v * 5}, std::array{v * -1, v * 7}, residual);
    // Hᵀ D ([10, 0, 5]ᵀ − H [-1, 7]ᵀ) = (16, -8)ᵀ.
    EXPECT_LT((residual[0] - v * 16).norm(), tolerance);
    EXPECT_LT((residual[1] + v * 8).norm(), tolerance);

    // The mismatch [1, -1, 2] is in the null space only with the intended D.
    const std::array atoms{v * 2, v * 2, v * 7};
    const std::array nodes{v, v * 5};
    projection.residual(atoms, nodes, residual);
    for (const auto& r : residual)
        EXPECT_LT(r.norm(), tolerance);
    GroupProjection(masses, lumped, interpolation).residual(atoms, nodes, residual);
    EXPECT_LT((residual[1] - v * 5).norm(), tolerance);
}

TEST(GroupProjection, ConstructorMatchesTheDefaultForExplicitAtomicMasses)
{
    GroupProjection original(atom_mass, node_mass, weights);
    const auto copy = atom_mass;
    GroupProjection explicit_mass(atom_mass, node_mass, weights, copy);
    const auto evaluate = [](GroupProjection& projection) {
        // Four atom and three node fields, their impulses, then three residuals.
        std::array<Vec3, 17> values{};
        values[0] = Vec3{1, -2, 3};
        values[5] = Vec3{3, 5, -4};
        auto atoms = std::span(values).first<4>();
        auto nodes = std::span(values).subspan<4, 3>();
        projection.residual(atoms, nodes, std::span(values).last<3>());
        projection.project(atoms, nodes, std::span(values).subspan<7, 4>(), std::span(values).subspan<11, 3>());
        return values;
    };
    const auto a = evaluate(original);
    const auto b = evaluate(explicit_mass);
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        for (int d = 0; d < 3; ++d)
            EXPECT_EQ(a[i][d], b[i][d]);
    }
}

TEST(GroupProjection, ProjectPreservesRelativeMotionInTheNullSpace)
{
    // Hᵀ A (1, −1/2, 1, −1)ᵀ = 0, so this mode carries no force.
    GroupProjection projection(atom_mass, node_mass, weights);
    const Vec3 v{2, -3, 1};
    const std::array mode{v, v * -.5, v, v * -1};
    auto atoms = mode;
    std::array<Vec3, 4> pa;
    std::array<Vec3, 3> nodes{};
    std::array<Vec3, 3> pn;
    projection.project(atoms, nodes, pa, pn);
    for (std::size_t i = 0; i < atoms.size(); ++i)
    {
        EXPECT_LT((atoms[i] - mode[i]).norm(), tolerance);
        EXPECT_LT(pa[i].norm(), tolerance);
    }
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
        EXPECT_LT(nodes[i].norm(), tolerance);
        EXPECT_LT(pn[i].norm(), tolerance);
    }
}

TEST(GroupProjection, ResidualWeighsBothSidesByAtomicMass)
{
    const GroupProjection projection(atom_mass, node_mass, weights);
    const Vec3 v{1, 2, -1};
    std::array<Vec3, 3> residual;
    projection.residual(std::array{v, v * 2, v * 3, v * 4}, std::array{v * 5, v * 6, v * 7}, residual);
    // Direct evaluation of Hᵀ A ([1..4]ᵀ − H [5..7]ᵀ).
    EXPECT_LT((residual[0] - v * (-69. / 8)).norm(), tolerance);
    EXPECT_LT((residual[1] - v * (-299. / 64)).norm(), tolerance);
    EXPECT_LT((residual[2] - v * (-213. / 64)).norm(), tolerance);
}

TEST(GroupProjection, ConstructorEnforcesSingularValueCutoff)
{
    constexpr std::array mass{1., 1.};
    // For unit masses the squared singular values are λ(1+λ), where λ are
    // the eigenvalues of Hᵀ H. The last two ratios straddle 10^−5.
    const auto h = [](double e) { return std::array{1., 0., 1 - e, e}; };
    EXPECT_THROW(GroupProjection(mass, mass, h(0)), std::invalid_argument);
    EXPECT_THROW(GroupProjection(mass, mass, h(1e-7)), std::invalid_argument);
    EXPECT_THROW(GroupProjection(mass, mass, h(3.46e-5)), std::invalid_argument);
    EXPECT_NO_THROW(GroupProjection(mass, mass, h(3.47e-5)));

    // Identity interpolation and matching masses give σ_i = sqrt(2 m_i).
    constexpr std::array identity{1., 0., 0., 1.};
    // With unit inertia and independent D, the ratio is min(D) / max(D).
    constexpr double eps = std::numeric_limits<double>::epsilon();
    EXPECT_THROW(GroupProjection(mass, mass, identity, std::array{1., 1e-5}), std::invalid_argument);
    EXPECT_THROW(GroupProjection(mass, mass, identity, std::array{1., 1e-5 + 16 * eps}), std::invalid_argument);
    EXPECT_NO_THROW(GroupProjection(mass, mass, identity, std::array{1., 1e-5 + 64 * eps}));

    constexpr std::array scaled{370000000000., 37.};
    EXPECT_THROW(GroupProjection(scaled, scaled, identity), std::invalid_argument);
    constexpr std::array resolved{370000000000., 37.00001};
    EXPECT_NO_THROW(GroupProjection(resolved, resolved, identity));
    constexpr std::array cutoff{1., 1e-10};
    EXPECT_THROW(GroupProjection(cutoff, cutoff, std::array{1., 0., 0., 1.}), std::invalid_argument);
}

TEST(GroupProjection, ConstructorRejectsInvalidMassAndWeightData)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr std::array one{1.};
    EXPECT_THROW(GroupProjection(one, {}, {}), std::invalid_argument);
    EXPECT_THROW(GroupProjection(one, std::array{1., 1.}, std::array{.5, .5}), std::invalid_argument);
    EXPECT_THROW(GroupProjection(one, one, {}), std::invalid_argument);
    EXPECT_THROW(GroupProjection(std::array{0.}, one, one), std::invalid_argument);
    EXPECT_THROW(GroupProjection(one, std::array{-1.}, one), std::invalid_argument);
    EXPECT_THROW(GroupProjection(one, std::array{inf}, one), std::invalid_argument);
    EXPECT_THROW(GroupProjection(one, one, std::array{inf}), std::invalid_argument);
    EXPECT_THROW(GroupProjection(one, one, std::array{.9}), std::invalid_argument);
}

TEST(GroupProjection, ConstructorRequiresOneFinitePositiveTestWeightPerAtom)
{
    constexpr std::array one{1.};
    EXPECT_THROW(GroupProjection(one, one, one, {}), std::invalid_argument);
    EXPECT_THROW(GroupProjection(one, one, one, std::array{1., 2.}), std::invalid_argument);
    for (double d : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(GroupProjection(masses, lumped, interpolation, std::array{1., d, 3.}), std::invalid_argument);
}

TEST(GroupProjection, ConstructorRejectsUnresolvedConstraints)
{
    constexpr double tiny = std::numeric_limits<double>::denorm_min();
    constexpr double low = std::numeric_limits<double>::min();
    constexpr double high = std::numeric_limits<double>::max();
    constexpr std::array one{1.};
    constexpr std::array two{1., 1.};
    constexpr std::array h{.5, .5, 0., 1.};
    // A nonzero atom coefficient or its contribution to the node block vanishes.
    EXPECT_THROW(GroupProjection(two, two, h, std::array{tiny, 2 * tiny}), std::invalid_argument);
    EXPECT_THROW(GroupProjection(two, two, h, std::array{2 * tiny, 2 * tiny}), std::invalid_argument);
    // With all masses equal, x = H y and (I + Hᵀ H) y = Hᵀ e₀ give x₀ = 3/11.
    // At twice the smallest subnormal, the first nodal row rounds to zero.
    constexpr std::array small{2 * tiny, 2 * tiny};
    EXPECT_THROW(GroupProjection(small, small, h), std::invalid_argument);
    EXPECT_THROW(GroupProjection(small, small, h, small), std::invalid_argument);
    // Division by sqrt(9) rounds 4 subnormal units to one. The apparent rank stays one.
    EXPECT_THROW(GroupProjection(std::array{9.}, one, one, std::array{4 * tiny}), std::invalid_argument);
    EXPECT_THROW(GroupProjection(std::array{high}, one, one, std::array{low}), std::invalid_argument);
    EXPECT_THROW(GroupProjection(one, std::array{high}, one, std::array{low}), std::invalid_argument);
    // Both mass-scaled coefficients are normal, but their ratio loses precision.
    EXPECT_THROW(GroupProjection(std::array{tiny}, std::array{high / 3}, one, one), std::invalid_argument);
    // For C = [t, 1, -(1+t)] a constant velocity is an exact null mode.
    // The first site's correction amplifies cancellation by order 1/t.
    constexpr double t = 0x1p-52;
    EXPECT_THROW(GroupProjection(std::array{t * t, 2.}, std::array{3.}, two, std::array{t, 1.}), std::invalid_argument);
    constexpr double v = 0x1p-17;
    EXPECT_THROW(GroupProjection(std::array{v * v, 2.}, std::array{3.}, two, std::array{v, 1.}), std::invalid_argument);
    EXPECT_THROW(GroupProjection(two, one, two, std::array{high, high}), std::invalid_argument);
    EXPECT_THROW(GroupProjection(std::array{low}, one, one, std::array{high}), std::invalid_argument);
}

TEST(GroupProjection, ConstructorChecksAmplificationTogetherWithRankAndSupport)
{
    // A single row [t, 1, ..., 1, -(127+t)] has condition number one.
    // Its gain is about 65534, but 129 terms contribute to the row sum.
    constexpr double t = 0x1p-16;
    std::array<double, 128> h{};
    std::array<double, 128> a{};
    std::array<double, 128> d{};
    h.fill(1);
    a.fill(1);
    d.fill(1);
    a[0] = t * t;
    d[0] = t;
    EXPECT_THROW(GroupProjection(a, std::array{128.}, h, d), std::invalid_argument);
    EXPECT_NO_THROW(GroupProjection(a, std::array{128.}, h, a));

    EXPECT_THROW(
        GroupProjection(std::span(a).first<64>(), std::array{64.}, std::span(h).first<64>(), std::span(d).first<64>()),
        std::invalid_argument);

    // Two almost parallel constraints have a singular value ratio of
    // 2.99e-5. Their gain (about 26215) amplifies errors in the weak mode.
    constexpr double u = 0x1p-14;
    constexpr std::array rows{.5 + t, .5 - t, .5 - t, .5 + t};
    constexpr std::array unit{1., 1.};
    EXPECT_THROW(GroupProjection(std::array{u * u, 1.}, unit, rows, std::array{u, 1.}), std::invalid_argument);
    EXPECT_NO_THROW(GroupProjection(unit, unit, rows, unit));

    // Despite a weak contrast mode, equal masses resolve this block.
    // H has eigenvalues 1 and t, yielding a singular value ratio just above 1e-5.
    std::array<double, 8> equal{};
    std::array<double, 64> block{};
    equal.fill(1);
    block.fill((1 - t) / 8);
    for (std::size_t i = 0; i < equal.size(); ++i)
        block[9 * i] += t;
    EXPECT_NO_THROW(GroupProjection(equal, equal, block));
    EXPECT_NO_THROW(GroupProjection(equal, equal, block, equal));
}

TEST(GroupProjection, ConstructorChecksAllCompatibleColumnsInPhysicalCoordinates)
{
    // [H; I] spans the compatible states here. A weak singular direction
    // and a light site can corrupt these states even with small row gains.
    constexpr std::array light{0x1p-30, 1.};
    constexpr std::array unit{1., 1.};
    constexpr std::array h{.75, .25, .25, .75};
    EXPECT_THROW(GroupProjection(light, unit, h), std::invalid_argument);
    EXPECT_THROW(GroupProjection(light, unit, h, std::array{0x1p-29, 1.}), std::invalid_argument);
    EXPECT_NO_THROW(GroupProjection(unit, unit, h));
}

TEST(GroupProjection, ConstructorKeepsResolvedExtremeInputs)
{
    constexpr double tiny = std::numeric_limits<double>::denorm_min();
    constexpr std::array one{1.};
    constexpr std::array two{1., 1.};
    constexpr std::array h{1., 1e-180, 0., 1.};
    EXPECT_NO_THROW(GroupProjection(two, two, h));
    EXPECT_NO_THROW(GroupProjection(two, two, h, std::array{2., 3.}));
    EXPECT_NO_THROW(GroupProjection(std::array{tiny}, std::array{tiny}, one));
    EXPECT_NO_THROW(GroupProjection(std::array{tiny}, std::array{tiny}, one, std::array{tiny}));
    EXPECT_NO_THROW(GroupProjection(one, one, one, std::array{tiny}));
    // The same mass contrast is harmless if the light atom also carries
    // a proportionally small test weight.
    constexpr std::array light{0x1p-104, 2.};
    EXPECT_NO_THROW(GroupProjection(light, std::array{3.}, two));
    EXPECT_NO_THROW(GroupProjection(light, std::array{3.}, two, light));
}

TEST(GroupProjection, ProjectRejectsUnusableFieldsBeforeWriting)
{
    constexpr std::array one{1.};
    GroupProjection projection(one, one, one);
    std::array atoms{Vec3{1, 2, 3}};
    std::array nodes{Vec3{4, 5, 6}};
    std::array pa{Vec3{7, 8, 9}};
    std::array pn{Vec3{10, 11, 12}};
    EXPECT_THROW(projection.project({}, nodes, pa, pn), std::invalid_argument);
    EXPECT_THROW(projection.project(atoms, nodes, pa, {}), std::invalid_argument);
    nodes[0].z() = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(projection.project(atoms, nodes, pa, pn), std::invalid_argument);
    nodes[0].z() = std::numeric_limits<double>::max();
    atoms[0].z() = -nodes[0].z();
    EXPECT_THROW(projection.project(atoms, nodes, pa, pn), std::overflow_error);
    EXPECT_EQ(atoms[0].x(), 1);
    EXPECT_EQ(nodes[0].x(), 4);
    EXPECT_EQ(pa[0].x(), 7);
    EXPECT_EQ(pn[0].x(), 10);
}

TEST(GroupProjection, ResidualRejectsWrongCountAndNonfiniteInput)
{
    constexpr std::array one{1.};
    const GroupProjection projection(one, one, one);
    std::array atoms{Vec3{1, 2, 3}};
    std::array nodes{Vec3{4, 5, 6}};
    std::array<Vec3, 1> result;
    EXPECT_THROW(projection.residual(atoms, {}, result), std::invalid_argument);
    EXPECT_THROW(projection.residual(atoms, nodes, {}), std::invalid_argument);
    atoms[0].x() = std::numeric_limits<double>::infinity();
    EXPECT_THROW(projection.residual(atoms, nodes, result), std::invalid_argument);
}

TEST(GroupProjection, ResidualKeepsOutputOnLateOverflowAndCanRetry)
{
    constexpr std::array mass{1., 1.};
    const GroupProjection projection(mass, mass, std::array{1., 0., 0., 1.});
    const auto large = Vec3::unit_x() * std::numeric_limits<double>::max();
    std::array atoms{Vec3::unit_z(), large};
    std::array nodes{Vec3::zeros(), large * -1};
    std::array result{Vec3::unit_y(), Vec3::unit_z()};
    EXPECT_THROW(projection.residual(atoms, nodes, result), std::overflow_error);
    EXPECT_EQ(result[0].y(), 1.);
    EXPECT_EQ(result[1].z(), 1.);
    atoms[1] = nodes[1] = Vec3::zeros();
    projection.residual(atoms, nodes, result);
    EXPECT_EQ(result[0].z(), 1.);
    EXPECT_EQ(result[1].norm_squared(), 0.);
}
