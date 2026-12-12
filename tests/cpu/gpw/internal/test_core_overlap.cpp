/// @file tests/cpu/gpw/internal/test_core_overlap.cpp
/// @brief Unit tests of cpu/gpw/internal/core_overlap.h: the GPW Gaussian
///        core-overlap energy, forces and virial (`core_overlap_energy`,
///        `add_core_overlap_forces`, `core_overlap_virial`) summed over the
///        pairs of a `gaussian_core::Model`, against an independent ordered
///        image sum and its finite differences.

#include "atomiverse/cpu/gpw/internal/core_overlap.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <vector>

namespace {
using namespace ATV::gaussian_core;
using ATV::cpu::gpw::internal::add_core_overlap_forces;
using ATV::cpu::gpw::internal::core_overlap_energy;
using ATV::cpu::gpw::internal::core_overlap_virial;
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
Observation observe(const Model& model, std::size_t n) {
    Observation out;
    out.energy = core_overlap_energy(model);
    out.force.resize(n);
    add_core_overlap_forces(model, out.force);
    out.virial = core_overlap_virial(model);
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
void compare_energy(const Observation& got, const Observation& expected,
                    double tolerance = 3e-14) {
    EXPECT_NEAR(got.energy, expected.energy, tolerance);
}
void compare_forces(const Observation& got, const Observation& expected,
                    double tolerance = 3e-14) {
    ASSERT_EQ(got.force.size(), expected.force.size());
    for (std::size_t a = 0; a < got.force.size(); ++a)
        for (int k = 0; k < 3; ++k)
            EXPECT_NEAR(got.force[a][k], expected.force[a][k], tolerance);
}
void compare_virial(const Observation& got, const Observation& expected,
                    double tolerance = 3e-14) {
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(got.virial[k], expected.virial[k], tolerance);
}
} // namespace

TEST(CoreOverlap, CoreOverlapEnergyMatchesOrderedMixedWidthImageSum) {
    const auto model = make_model(sites, cell, true);
    compare_energy(observe(model, sites.size()), ordered(sites, cell, 8));
    // The production image domain must leave no tail the 8-image sum sees.
    const auto bounds = model.tail_bounds();
    EXPECT_LE(bounds.energy, 1e-14);
    EXPECT_LE(bounds.force, 1e-14);
    EXPECT_LE(bounds.virial, 1e-14);
}

TEST(CoreOverlap, AddCoreOverlapForcesMatchesOrderedMixedWidthImageSum) {
    const auto model = make_model(sites, cell, true);
    compare_forces(observe(model, sites.size()), ordered(sites, cell, 8));
}

TEST(CoreOverlap, CoreOverlapVirialMatchesOrderedMixedWidthImageSum) {
    const auto model = make_model(sites, cell, true);
    compare_virial(observe(model, sites.size()), ordered(sites, cell, 8));
}

// A self-image pair moves with its atom: energy and virial, no atomic force.
TEST(CoreOverlap, AddCoreOverlapForcesSkipsSelfImagePairs) {
    const std::vector<Site> one{sites[1]};
    const auto periodic = observe(make_model(one, cell, true), 1);
    EXPECT_GT(periodic.energy, 0);
    for (int k = 0; k < 3; ++k) {
        EXPECT_GT(periodic.virial[k], 0);
        EXPECT_DOUBLE_EQ(periodic.force[0][k], 0);
    }
    const auto isolated = observe(make_model(one, cell, false), 1);
    EXPECT_DOUBLE_EQ(isolated.energy, 0);
    for (double w : isolated.virial)
        EXPECT_DOUBLE_EQ(w, 0);
}

// Five-point derivatives remove the coarse h^2 truncation without relaxing
// tolerances. At each h the independent ordered law supplies all energies.
TEST(CoreOverlap, AddCoreOverlapForcesMatchesFiniteDifferenceSweep) {
    for (bool periodic : {false, true}) {
        const int images = periodic ? 8 : 0;
        const auto base = observe(make_model(sites, cell, periodic), 2);
        for (double h : {1e-3, 3e-4, 1e-4, 3e-5}) {
            SCOPED_TRACE(::testing::Message()
                         << "periodic=" << periodic << " h=" << h);
            for (int a = 0; a < 2; ++a)
                for (int k = 0; k < 3; ++k) {
                    auto plus = sites, minus = sites;
                    plus[a].position[k] += h;
                    minus[a].position[k] -= h;
                    const double fd = -(ordered(plus, cell, images).energy
                                        - ordered(minus, cell, images).energy)
                                      / (2 * h);
                    plus[a].position[k] += h;
                    minus[a].position[k] -= h;
                    const double fd2 = -(ordered(plus, cell, images).energy
                                         - ordered(minus, cell, images).energy)
                                       / (4 * h);
                    EXPECT_NEAR((4 * fd - fd2) / 3, base.force[a][k], 1e-9);
                }
        }
    }
}

TEST(CoreOverlap, CoreOverlapVirialMatchesFiniteStrainDifferenceSweep) {
    for (bool periodic : {false, true}) {
        const int images = periodic ? 8 : 0;
        const auto base = observe(make_model(sites, cell, periodic), 2);
        for (double h : {1e-3, 3e-4, 1e-4, 3e-5}) {
            SCOPED_TRACE(::testing::Message()
                         << "periodic=" << periodic << " h=" << h);
            for (int k = 0; k < 6; ++k) {
                const double shear = k < 3 ? 1 : 2;
                const double fd =
                    -(ordered(sites, cell, images, k, h).energy
                      - ordered(sites, cell, images, k, -h).energy)
                    / (2 * h * shear);
                const double fd2 =
                    -(ordered(sites, cell, images, k, 2 * h).energy
                      - ordered(sites, cell, images, k, -2 * h).energy)
                    / (4 * h * shear);
                EXPECT_NEAR((4 * fd - fd2) / 3, base.virial[k], 1e-9);
            }
        }
    }
}

// Rebuild production periodic image domains at strained diagonal cells too,
// including fixed-fractional atoms.
TEST(CoreOverlap,
     CoreOverlapEnergyOfRebuiltStrainedCellsMatchesOrderedDifference) {
    for (bool periodic : {false, true}) {
        const int images = periodic ? 8 : 0;
        for (double h : {1e-3, 3e-4, 1e-4, 3e-5}) {
            SCOPED_TRACE(::testing::Message()
                         << "periodic=" << periodic << " h=" << h);
            for (int k = 0; k < 3; ++k) {
                const double fd =
                    -(ordered(sites, cell, images, k, h).energy
                      - ordered(sites, cell, images, k, -h).energy)
                    / (2 * h);
                auto plus = sites, minus = sites;
                auto lp = cell, lm = cell;
                lp[k] *= 1 + h;
                lm[k] *= 1 - h;
                for (int a = 0; a < 2; ++a) {
                    plus[a].position[k] *= 1 + h;
                    minus[a].position[k] *= 1 - h;
                }
                const double rebuilt =
                    -(core_overlap_energy(make_model(plus, lp, periodic))
                      - core_overlap_energy(make_model(minus, lm, periodic)))
                    / (2 * h);
                EXPECT_NEAR(rebuilt, fd, 2e-11);
            }
        }
    }
}
