#include "atomiverse/cpu/scf/internal/vv10.h"
#include <gtest/gtest.h>
#include <numbers>

namespace ATV::cpu::scf::internal {
TEST(VV10, AddMatchesPySCFOperatorForBothSpinPartitions) {
    for (int copies : {1, 65}) {
        MolecularGrid grid;
        grid.points = {{0, 0, 0, .8, 0}, {1, 2, -1, 1.3, 0}};
        XCGridBasis basis;
        auto& b = basis.blocks.emplace_back();
        b.ng = 2;
        b.ao = {0};
        b.phi = {{1.}, {.7}};
        b.dx = {{.1}, {.3}};
        b.dy = b.dz = {{0.}, {0.}};
        // Splitting each weight across coincident copies preserves the
        // PySCF integral and exercises reverse contributions in a partial tile.
        for (auto& point : grid.points)
            point.weight /= copies;
        const auto pair = grid.points;
        basis.blocks.resize(copies, b);
        for (int i = 1; i < copies; ++i) {
            grid.points.insert(grid.points.end(), pair.begin(), pair.end());
            basis.blocks[i].g0 = 2 * i;
        }
        VV10 term;
        term.prepare(grid.points.size(), 1);
        for (double a : {.5, .8}) {
            RealMatrix pa = {{a}}, pb = {{1 - a}}, v = {{0.}};
            EXPECT_NEAR(term.add(basis, grid, pa, pb, v), .0068347180469902034,
                        1e-15);
            EXPECT_NEAR(v(0, 0), .0067787221754854205, 1e-15);
        }
    }
}
TEST(VV10, AddIncludesThresholdSelfPairWithZeroGradient) {
    MolecularGrid grid;
    grid.points = {{0, 0, 0, 1., 0}};
    XCGridBasis basis;
    auto& b = basis.blocks.emplace_back();
    b.ng = 1;
    b.ao = {0};
    b.phi = {{1.}};
    b.dx = b.dy = b.dz = {{0.}};
    VV10 term;
    term.prepare(1, 1);
    constexpr double pi = std::numbers::pi, n = 1e-8;
    const double k = 9 * pi * std::pow(n / (9 * pi), 1. / 6);
    const double shift = std::pow(1. / 12, .75) / 32;
    // E = beta*n - 3*n^2/(8*k^3), with k proportional to n^(1/6).
    const double pair = 3 * n / (8 * k * k * k);
    RealMatrix pa = {{n}}, pb = {{0.}}, v = {{0.}};
    EXPECT_NEAR(term.add(basis, grid, pa, pb, v), n * (shift - pair), 1e-23);
    EXPECT_NEAR(v(0, 0), shift - 1.5 * pair, 1e-15);
    pa(0, 0) = std::nextafter(n, 0.);
    v.fill(0.);
    EXPECT_EQ(term.add(basis, grid, pa, pb, v), 0.);
    EXPECT_EQ(v(0, 0), 0.);
}
} // namespace ATV::cpu::scf::internal
