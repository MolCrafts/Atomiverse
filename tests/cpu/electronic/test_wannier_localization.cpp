/// @file tests/cpu/electronic/test_wannier_localization.cpp
/// @brief Unit tests of cpu/electronic/wannier_localization.h on link matrices
///        built from known point-like orbitals.

#include "atomiverse/cpu/electronic/wannier_localization.h"

#include "atomiverse/cpu/linalg/orbital_tangent.h"

#include <cmath>
#include <complex>
#include <numbers>
#include <random>
#include <stdexcept>

#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

using namespace ATV::cpu::electronic;
using ATV::Mat3;
using ATV::cpu::linalg::CplxMatrix;
using Cplx = std::complex<double>;

namespace
{

/// Lattice vectors as columns.
Mat3 cell_of(const std::array<std::array<double, 3>, 3>& a)
{
    Mat3 cell;
    for (int d = 0; d < 3; ++d)
    {
        for (int c = 0; c < 3; ++c)
            cell(c, d) = a[d][c];
    }
    return cell;
}
Mat3 fcc() { return cell_of({{{0, 2.7, 2.7}, {2.7, 0, 2.7}, {2.7, 2.7, 0}}}); }
Mat3 triclinic() { return cell_of({{{3.1, 0, 0}, {2.6, 4.2, 0}, {1.9, -1.4, 5.3}}}); }

std::vector<std::array<double, 3>> uniform_mesh(const std::array<int, 3>& n, double shift = 0)
{
    std::vector<std::array<double, 3>> k;
    for (int i = 0; i < n[0]; ++i)
    {
        for (int j = 0; j < n[1]; ++j)
        {
            for (int l = 0; l < n[2]; ++l)
                k.push_back({(i + shift) / n[0], (j + shift) / n[1], (l + shift) / n[2]});
        }
    }
    return k;
}

double dot(const std::array<double, 3>& a, const std::array<double, 3>& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

CplxMatrix random_unitary(int n, std::mt19937& engine)
{
    std::normal_distribution<double> normal;
    auto a = CplxMatrix::from_shape({static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
    for (auto& z : a)
        z = {normal(engine), normal(engine)};
    return unitary_from_projection(a);
}

/// Links of orbitals with centres r and |M_nn| = modulus, in random gauges.
struct Orbitals
{
    std::vector<CplxMatrix> links, gauge;

    Orbitals(const WannierMesh& mesh, const std::vector<std::array<double, 3>>& centers, double modulus, bool mixed)
    {
        std::mt19937 engine(7);
        const int n = static_cast<int>(centers.size());
        for (int k = 0; k < mesh.n_kpts; ++k)
            gauge.push_back(mixed ? random_unitary(n, engine) : CplxMatrix(xt::eye<Cplx>(n)));
        for (const auto& link : mesh.links)
        {
            CplxMatrix m = xt::zeros<Cplx>({static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
            for (int w = 0; w < n; ++w)
                m(w, w) = std::polar(modulus, -dot(mesh.star[link.star].b_cart, centers[w]));
            links.push_back(
                ATV::cpu::linalg::c_dagger_mul(gauge[link.from], ATV::cpu::linalg::c_mul(m, gauge[link.to])));
        }
    }
};

} // namespace

TEST(WannierMesh, StarIsCompleteForEveryCellAndMesh)
{
    const Mat3 cells[] = {fcc(), triclinic(), cell_of({{{3, 0, 0}, {-1.5, 1.5 * std::numbers::sqrt3, 0}, {0, 0, 5}}}),
                          cell_of({{{3, 0, 0}, {8.9, 2, 0}, {0.1, 7, 4}}})};
    for (int c = 0; c < 8; ++c)
    {
        const std::array n = c < 4 ? std::array{2, 2, 2} : std::array{2, 1, 3};
        const WannierMesh mesh(uniform_mesh(n), n, cells[c % 4]);
        EXPECT_LE(mesh.star.size(), 6u);
        for (int a = 0; a < 3; ++a)
        {
            for (int b = 0; b < 3; ++b)
            {
                double sum = 0;
                for (const auto& s : mesh.star)
                    sum += 2 * s.weight * s.b_cart[a] * s.b_cart[b];
                EXPECT_NEAR(sum, a == b, 1e-12);
            }
        }
        for (const auto& s : mesh.star)
            EXPECT_GT(s.weight, 0);
    }
}

TEST(WannierMesh, OrthorhombicStarKeepsAxisPairs)
{
    const WannierMesh mesh(uniform_mesh({3, 3, 3}), {3, 3, 3}, cell_of({{{3, 0, 0}, {0, 4, 0}, {0, 0, 5}}}));
    ASSERT_EQ(mesh.star.size(), 3u);
    for (const auto& s : mesh.star)
    {
        EXPECT_EQ(std::abs(s.step[0]) + std::abs(s.step[1]) + std::abs(s.step[2]), 1);
        EXPECT_NEAR(s.weight * 2 * dot(s.b_cart, s.b_cart), 1, 1e-13);
    }
}

TEST(WannierMesh, LinksReachNeighborModuloReciprocalVector)
{
    for (const double shift : {0.0, 0.5})
    {
        const std::array n{3, 1, 4};
        const auto k = uniform_mesh(n, shift);
        const WannierMesh mesh(k, n, triclinic());
        EXPECT_EQ(mesh.links.size(), k.size() * mesh.star.size());
        for (const auto& link : mesh.links)
        {
            for (int d = 0; d < 3; ++d)
            {
                EXPECT_NEAR(k[link.from][d] + mesh.star[link.star].step[d] / static_cast<double>(n[d]),
                            k[link.to][d] + link.umklapp[d], 1e-14);
            }
        }
    }
}

TEST(WannierMesh, RejectsIncompleteMeshAndSingularCell)
{
    auto k = uniform_mesh({2, 2, 2});
    EXPECT_THROW(WannierMesh(k, {2, 2, 2}, Mat3{}), std::invalid_argument);
    EXPECT_THROW(WannierMesh(k, {2, 2, 1}, fcc()), std::invalid_argument);
    EXPECT_THROW(WannierMesh(k, {-2, -2, 2}, fcc()), std::invalid_argument);
    k[3] = k[4];
    EXPECT_THROW(WannierMesh(k, {2, 2, 2}, fcc()), std::invalid_argument);
    k[3] = {0.3, 0, 0};
    EXPECT_THROW(WannierMesh(k, {2, 2, 2}, fcc()), std::invalid_argument);
    k.pop_back();
    EXPECT_THROW(WannierMesh(k, {2, 2, 2}, fcc()), std::invalid_argument);
}

// A centre beyond half the supercell puts the phases of different star vectors
// on different branches.
TEST(WannierLocalization, WannierSpreadRecoversPointOrbitals)
{
    const WannierMesh mesh(uniform_mesh({2, 2, 2}), {2, 2, 2}, fcc());
    const std::vector<std::array<double, 3>> centers{{0.4, -0.2, 0.3}, {2.5, 2.4, 2.6}};
    const Orbitals orbitals(mesh, centers, 1, false);
    const auto out = wannier_spread(mesh, orbitals.links);
    EXPECT_NEAR(out.total, 0, 1e-12);
    for (std::size_t n = 0; n < centers.size(); ++n)
    {
        for (const auto& s : mesh.star)
        {
            const auto& r = out.centers[n];
            const double turns = dot(s.b_cart, {r[0] - centers[n][0], r[1] - centers[n][1], r[2] - centers[n][2]}) /
                                 (2 * std::numbers::pi);
            EXPECT_NEAR(turns, std::round(turns), 1e-12);
        }
    }
}

TEST(WannierLocalization, WannierSpreadCountsLostWeight)
{
    const WannierMesh mesh(uniform_mesh({2, 2, 2}), {2, 2, 2}, fcc());
    const Orbitals orbitals(mesh, {{0.4, -0.2, 0.3}}, 0.5, false);
    double weights = 0;
    for (const auto& s : mesh.star)
        weights += 2 * s.weight;
    EXPECT_NEAR(wannier_spread(mesh, orbitals.links).total, 0.75 * weights, 1e-12);
    EXPECT_NEAR(wannier_invariant_spread(mesh, orbitals.links), 0.75 * weights, 1e-12);
}

// Moving every orbital by one vector changes centres only. The squared centre
// must therefore enter the gradient beside the link phase.
TEST(WannierLocalization, WannierGradientIsTranslationInvariant)
{
    const WannierMesh mesh(uniform_mesh({2, 2, 2}), {2, 2, 2}, triclinic());
    std::mt19937 engine(11);
    Orbitals orbitals(mesh, {{0.1, 0.2, -0.1}, {0.5, -0.3, 0.2}}, 1, false);
    std::normal_distribution<double> noise(0, 0.1);
    for (auto& m : orbitals.links)
    {
        for (auto& z : m)
            z += Cplx(noise(engine), noise(engine));
    }
    auto moved = orbitals.links;
    const std::array<double, 3> shift{0.3, 0.25, -0.2};
    for (std::size_t l = 0; l < moved.size(); ++l)
        moved[l] *= std::polar(1.0, -dot(mesh.star[mesh.links[l].star].b_cart, shift));
    const auto here = wannier_spread(mesh, orbitals.links);
    const auto there = wannier_spread(mesh, moved);
    EXPECT_NEAR(here.total, there.total, 1e-12);
    const auto a = wannier_gradient(mesh, orbitals.links, here);
    const auto b = wannier_gradient(mesh, moved, there);
    for (std::size_t k = 0; k < a.size(); ++k)
    {
        for (std::size_t i = 0; i < a[k].size(); ++i)
            EXPECT_NEAR(std::abs(a[k].data()[i] - b[k].data()[i]), 0, 1e-12);
    }
}

TEST(WannierLocalization, WannierGradientIsSlopeOfSpread)
{
    const WannierMesh mesh(uniform_mesh({2, 2, 2}), {2, 2, 2}, fcc());
    std::mt19937 engine(3);
    Orbitals orbitals(mesh, {{0.6, 0.2, -0.1}, {-0.5, 0.8, 0.4}}, 1, false);
    std::normal_distribution<double> noise(0, 0.15);
    for (auto& m : orbitals.links)
    {
        for (auto& z : m)
            z += Cplx(noise(engine), noise(engine));
    }
    const auto gradient = wannier_gradient(mesh, orbitals.links, wannier_spread(mesh, orbitals.links));

    // Rotate one k-point by exp(h W) with W = i σ_x and the real rotation.
    const double h = 1e-4;
    for (const bool imaginary : {true, false})
    {
        const auto total = [&](double angle) {
            CplxMatrix u = std::cos(angle) * xt::eye<Cplx>(2);
            u(0, 1) = imaginary ? Cplx(0, std::sin(angle)) : std::sin(angle);
            u(1, 0) = imaginary ? Cplx(0, std::sin(angle)) : -std::sin(angle);
            auto links = orbitals.links;
            for (std::size_t l = 0; l < links.size(); ++l)
            {
                if (mesh.links[l].from == 5)
                    links[l] = ATV::cpu::linalg::c_dagger_mul(u, links[l]);
                if (mesh.links[l].to == 5)
                    links[l] = ATV::cpu::linalg::c_mul(links[l], u);
            }
            return wannier_spread(mesh, links).total;
        };
        const Cplx up = imaginary ? Cplx(0, 1) : Cplx(1);
        const Cplx down = imaginary ? Cplx(0, 1) : Cplx(-1);
        const auto& g = gradient[5];
        const double slope = std::real(std::conj(g(0, 1)) * up + std::conj(g(1, 0)) * down) / mesh.n_kpts;
        EXPECT_NEAR((total(h) - total(-h)) / (2 * h), slope, 1e-6);
        EXPECT_GT(std::abs(slope), 1e-3);
    }
}

TEST(WannierLocalization, WannierGradientRejectsVanishingDiagonal)
{
    const WannierMesh mesh(uniform_mesh({2, 2, 2}), {2, 2, 2}, fcc());
    Orbitals orbitals(mesh, {{0, 0, 0}}, 1, false);
    orbitals.links[4](0, 0) = 0;
    const auto spread = wannier_spread(mesh, orbitals.links);
    EXPECT_TRUE(std::isfinite(spread.total));
    EXPECT_THROW(wannier_gradient(mesh, orbitals.links, spread), std::invalid_argument);
    EXPECT_THROW(wannier_spread(mesh, {}), std::invalid_argument);
}

// The bands are a random mixture of point orbitals. A start near the right
// gauge must come back to them, whose spread is zero.
TEST(WannierLocalization, LocalizeWannierUndoesMixing)
{
    const std::vector<std::array<double, 3>> centers{{0.7, 0.7, 0.7}, {0.7, -0.7, -0.7}, {-0.7, 0.7, -0.7}};
    for (const auto& cell : {fcc(), triclinic()})
    {
        const WannierMesh mesh(uniform_mesh({2, 2, 2}), {2, 2, 2}, cell);
        const Orbitals orbitals(mesh, centers, 1, true);
        std::mt19937 engine(5);
        std::normal_distribution<double> noise(0, 0.15);
        std::vector<CplxMatrix> start;
        for (const auto& u : orbitals.gauge)
        {
            CplxMatrix trial = xt::conj(xt::transpose(u));
            for (auto& z : trial)
                z += Cplx(noise(engine), noise(engine));
            start.push_back(unitary_from_projection(trial));
        }
        const auto out = localize_wannier(mesh, orbitals.links, start, 100, 1e-9, 0.5);
        EXPECT_TRUE(out.converged);
        EXPECT_LT(out.iterations, 40);
        EXPECT_GT(out.identity, 1);
        EXPECT_NEAR(out.invariant, 0, 1e-12);
        EXPECT_NEAR(out.spread.total, 0, 1e-12);
        for (std::size_t n = 0; n < centers.size(); ++n)
        {
            for (int c = 0; c < 3; ++c)
                EXPECT_NEAR(out.spread.centers[n][c], centers[n][c], 1e-9);
        }

        const auto fixed = localize_wannier(mesh, orbitals.links, start, 0, 1e-9, 0.5);
        EXPECT_TRUE(fixed.converged);
        EXPECT_EQ(fixed.iterations, 0);
        EXPECT_GT(fixed.spread.total, 1e-3);
        EXPECT_FALSE(localize_wannier(mesh, orbitals.links, start, 1, 1e-9, 0.5).converged);
    }
}

TEST(WannierLocalization, WannierInvariantSpreadIgnoresGauge)
{
    const WannierMesh mesh(uniform_mesh({2, 2, 2}), {2, 2, 2}, fcc());
    const std::vector<std::array<double, 3>> centers{{0, 0, 0}, {1, 0, 0}};
    EXPECT_NEAR(wannier_invariant_spread(mesh, Orbitals(mesh, centers, 0.8, true).links),
                wannier_invariant_spread(mesh, Orbitals(mesh, centers, 0.8, false).links), 1e-12);
}

TEST(WannierLocalization, UnitaryFromProjectionRemovesStretch)
{
    std::mt19937 engine(2);
    const auto u = random_unitary(3, engine);
    const auto v = random_unitary(3, engine);
    CplxMatrix stretch = xt::zeros<Cplx>({3, 3});
    stretch(0, 0) = 1e-6;
    stretch(1, 1) = 0.4;
    stretch(2, 2) = 3;
    using ATV::cpu::linalg::c_dagger_mul;
    using ATV::cpu::linalg::c_mul;
    // u · (positive matrix v† s v)
    const auto out = unitary_from_projection(c_mul(u, c_dagger_mul(v, c_mul(stretch, v))));
    for (std::size_t i = 0; i < out.size(); ++i)
        EXPECT_NEAR(std::abs(out.data()[i] - u.data()[i]), 0, 1e-9);
}

TEST(WannierLocalization, UnitaryFromProjectionRejectsDependentTrials)
{
    CplxMatrix a = xt::ones<Cplx>({2, 2});
    EXPECT_THROW(unitary_from_projection(a), std::invalid_argument);
    EXPECT_THROW(unitary_from_projection(CplxMatrix(xt::zeros<Cplx>({2, 2}))), std::invalid_argument);
    EXPECT_THROW(unitary_from_projection(CplxMatrix(xt::ones<Cplx>({2, 1}))), std::invalid_argument);
}
