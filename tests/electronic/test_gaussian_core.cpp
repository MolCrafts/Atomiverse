/// @file tests/electronic/test_gaussian_core.cpp
/// @brief Unit tests of electronic/gaussian_core.h (namespace
///        `ATV::gaussian_core`): the free functions `make_model` (image
///        domain, wrapping, tail budgets, input validation) and
///        `detail::image_tail`, read through `Model::pairs()` /
///        `Model::tail_bounds()` and `evaluate_pair`.
///
/// Every check compares against an independent ordered image sum written
/// here; no GPW code is used.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/electronic/gaussian_core.h"

namespace {
using namespace ATV::gaussian_core;
constexpr int aa[6] = {0, 1, 2, 0, 0, 1};
constexpr int bb[6] = {0, 1, 2, 1, 2, 2};
const std::array<double, 3> cell{2.7, 3.1, 3.7};
const std::vector<Site> sites{{{.13, .42, .27}, 1, .41},
                              {{1.24, 1.66, 2.16}, 4, .73}};
struct Observation {
    double energy = 0;
    std::vector<std::array<double, 3>> force;
    std::array<double, 6> virial{};
};
// Energy, forces and virial summed over model.pairs(). The loop is the same
// arithmetic as the GPW adapter cpu/gpw/internal/core_overlap.h, written here
// so this test does not need the GPW module.
Observation observe(const Model& model, std::size_t n) {
    Observation out;
    out.force.resize(n);
    for (const auto& pair : model.pairs()) {
        const auto value = evaluate_pair(pair);
        out.energy += value.energy;
        if (pair.atom_a != pair.atom_b)
            for (int k = 0; k < 3; ++k) {
                const double f = value.force_over_r * pair.displacement[k];
                out.force[pair.atom_a][k] += f;
                out.force[pair.atom_b][k] -= f;
            }
        for (int k = 0; k < 6; ++k)
            out.virial[k] += value.force_over_r * pair.displacement[aa[k]]
                             * pair.displacement[bb[k]];
    }
    return out;
}
// Independent ordered sum: all A/B and +/- images, with an explicit 1/2.
// It neither builds the production model nor calls its scalar radial law.
Observation ordered(const std::vector<Site>& input,
                    const std::array<double, 3>& lengths, int images,
                    int strain = -1, double h = 0) {
    Observation out;
    out.force.resize(input.size());
    for (std::size_t a = 0; a < input.size(); ++a)
        for (std::size_t b = 0; b < input.size(); ++b)
            for (int x = -images; x <= images; ++x)
                for (int y = -images; y <= images; ++y)
                    for (int z = -images; z <= images; ++z) {
                        if (a == b && x == 0 && y == 0 && z == 0)
                            continue;
                        const int image[3] = {x, y, z};
                        double d[3], r2 = 0;
                        for (int k = 0; k < 3; ++k)
                            d[k] = input[a].position[k] - input[b].position[k]
                                   - image[k] * lengths[k];
                        // F=I+epsilon acts on both the positions and the
                        // lattice image. Sigma stays fixed in atomic units.
                        if (strain >= 0) {
                            const double old[3] = {d[0], d[1], d[2]};
                            d[aa[strain]] += h * old[bb[strain]];
                            if (aa[strain] != bb[strain])
                                d[bb[strain]] += h * old[aa[strain]];
                        }
                        for (double v : d)
                            r2 += v * v;
                        const double r = std::sqrt(r2);
                        const double g =
                            1
                            / std::sqrt(2
                                        * (input[a].sigma * input[a].sigma
                                           + input[b].sigma * input[b].sigma));
                        const double q = input[a].charge * input[b].charge;
                        const double energy = q * std::erfc(g * r) / r;
                        const double c = q
                                         * (std::erfc(g * r) / (r * r * r)
                                            + 2 * g / std::sqrt(std::acos(-1.0))
                                                  * std::exp(-g * g * r2) / r2);
                        out.energy += .5 * energy;
                        if (a != b)
                            for (int k = 0; k < 3; ++k) {
                                out.force[a][k] += .5 * c * d[k];
                                out.force[b][k] -= .5 * c * d[k];
                            }
                        for (int k = 0; k < 6; ++k)
                            out.virial[k] += .5 * c * d[aa[k]] * d[bb[k]];
                    }
    return out;
}
void compare(const Observation& got, const Observation& expected,
             double tolerance = 3e-14) {
    EXPECT_NEAR(got.energy, expected.energy, tolerance);
    ASSERT_EQ(got.force.size(), expected.force.size());
    for (std::size_t a = 0; a < got.force.size(); ++a)
        for (int k = 0; k < 3; ++k)
            EXPECT_NEAR(got.force[a][k], expected.force[a][k], tolerance);
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(got.virial[k], expected.virial[k], tolerance);
}

} // namespace

TEST(GaussianCore, MakeModelIsInvariantToLatticeTranslationsOfSingleSites) {
    auto moved = sites;
    const int shifts[2][3] = {{17, -23, 11}, {-31, 9, -15}};
    for (int a = 0; a < 2; ++a)
        for (int k = 0; k < 3; ++k)
            moved[a].position[k] += shifts[a][k] * cell[k];
    compare(observe(make_model(moved, cell, true), 2),
            observe(make_model(sites, cell, true), 2));
}

TEST(GaussianCore, MakeModelIsolatedUsesActualSeparationWithoutMinimumImage) {
    auto moved = sites;
    const int shifts[2][3] = {{17, -23, 11}, {-31, 9, -15}};
    for (int a = 0; a < 2; ++a)
        for (int k = 0; k < 3; ++k)
            moved[a].position[k] += shifts[a][k] * cell[k];
    const auto original = observe(make_model(sites, cell, false), 2);
    const auto translated = observe(make_model(moved, cell, false), 2);
    EXPECT_GT(original.energy, .001);
    EXPECT_LT(translated.energy, 1e-100);
    compare(original, ordered(sites, cell, 0));
    compare(translated, ordered(moved, cell, 0));
}

TEST(GaussianCore,
     MakeModelKeepsTailBudgetsAndPhysicalScalingAtSmallLengthScale) {
    auto tiny = sites;
    auto small_cell = cell;
    for (auto& site : tiny) {
        site.sigma *= 1e-3;
        for (double& p : site.position)
            p *= 1e-3;
    }
    for (double& length : small_cell)
        length *= 1e-3;
    const auto model = make_model(tiny, small_cell, true);
    const auto bounds = model.tail_bounds();
    EXPECT_LE(bounds.energy, 1e-14);
    EXPECT_LE(bounds.force, 1e-14);
    EXPECT_LE(bounds.virial, 1e-14);
    auto scaled = observe(model, 2);
    scaled.energy *= 1e-3;
    for (auto& f : scaled.force)
        for (double& component : f)
            component *= 1e-6;
    for (double& w : scaled.virial)
        w *= 1e-3;
    compare(scaled, observe(make_model(sites, cell, true), 2));
}

TEST(GaussianCore, ImageTailBoundsDominateIndependentLargerImageSum) {
    // A deliberately short one-atom cube leaves observable tails. Verify the
    // complete tensor norm, especially in Bohr scales below one.
    const std::array<double, 3> lengths{.0027, .0031, .0037};
    const std::vector<Site> one{{{0, 0, 0}, 4, .00073}};
    const auto large = ordered(one, lengths, 8);
    const auto short_sum = ordered(one, lengths, 0);
    const double gamma = 1 / (2 * one[0].sigma);
    const auto bound = detail::image_tail(gamma, 16, lengths, {0, 0, 0});
    EXPECT_LE(std::abs(large.energy - short_sum.energy), bound.energy);
    double norm2 = 0;
    for (int k = 0; k < 6; ++k) {
        const double d = large.virial[k] - short_sum.virial[k];
        norm2 += (k < 3 ? 1 : 2) * d * d;
    }
    EXPECT_LE(std::sqrt(norm2), bound.virial);
    // Self-image force is zero by translation invariance, independently of the
    // energy/virial tail; mixed-site force tails are bounded below.
    auto mixed = sites;
    mixed[1].position[2] = 1.8; // Each base separation is <= L_k/2.
    for (auto& site : mixed) {
        site.sigma *= 1e-3;
        for (double& p : site.position)
            p *= 1e-3;
    }
    const auto mixed_large = ordered(mixed, lengths, 8);
    const auto mixed_short = ordered(mixed, lengths, 0);
    const double mixed_gamma =
        1
        / std::sqrt(2
                    * (mixed[0].sigma * mixed[0].sigma
                       + mixed[1].sigma * mixed[1].sigma));
    const auto mixed_bound =
        detail::image_tail(mixed_gamma, 4, lengths, {0, 0, 0});
    for (int a = 0; a < 2; ++a) {
        double f2 = 0;
        for (int k = 0; k < 3; ++k) {
            const double d = mixed_large.force[a][k] - mixed_short.force[a][k];
            f2 += d * d;
        }
        EXPECT_LE(std::sqrt(f2), mixed_bound.force);
    }
}

TEST(GaussianCore, MakeModelRejectsInvalidAndSingularInputs) {
    auto bad = sites;
    bad[1].sigma = 0;
    EXPECT_THROW(make_model(bad, cell, true), std::invalid_argument);
    bad = sites;
    bad[1].charge = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(make_model(bad, cell, true), std::invalid_argument);
    bad = sites;
    for (int k = 0; k < 3; ++k)
        bad[1].position[k] = bad[0].position[k];
    EXPECT_THROW(make_model(bad, cell, true), std::invalid_argument);
    EXPECT_THROW(make_model(sites, {0, 1, 1}, true), std::invalid_argument);
    EXPECT_TRUE(make_model({}, cell, true).pairs().empty());
}
