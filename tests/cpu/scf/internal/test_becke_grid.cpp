/// @file tests/cpu/scf/internal/test_becke_grid.cpp
/// @brief Unit tests of `cpu::scf::internal::BeckeGrid`
///        (cpu/scf/internal/becke_grid.h): raw PySCF-level-3 points and
///        moving-weight responses against frozen PySCF 2.15.1 pins, tile tails,
///        thread determinism and grid levels. No SCF.

#ifdef ATV_HAS_HF

#include <algorithm>
#include <cmath>
#include <omp.h>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "../../../support/reference.h"
#include "../pins/angular_sequence.h"
#include "atomiverse/cpu/scf/grid.h"
#include "atomiverse/cpu/scf/internal/becke_grid.h"
#include "atomiverse/cpu/scf/native_integrals.h"

using namespace ATV::cpu::scf;

namespace
{

/// Unpruned and pruned atomic shells of water, PySCF 2.15.1, grid level 3: a row is
/// x, y, z, weight, volume and the weight derivative for each coordinate.
struct GridPin
{
    struct Center : native::Atom
    {
        void read(atv_test::Reference& in) { in(Z, pos); }
    };
    struct Shell
    {
        int n{};
        std::vector<double> rows;
        void read(atv_test::Reference& in) { in(n, rows); }
    };
    std::vector<Center> centers;
    std::vector<std::vector<Shell>> shells;
    void read(atv_test::Reference& in) { in(centers, shells); }
};

double point_distance(const GridPoint& p, const double* xyz)
{
    return std::max({std::abs(p.x - xyz[0]), std::abs(p.y - xyz[1]), std::abs(p.z - xyz[2])});
}

/// Normalized partition weight of `parent` at one point.
double partition_weight(const std::vector<native::Atom>& atoms, const double* xyz, int parent, GridLevel level)
{
    const GridPoint point{xyz[0], xyz[1], xyz[2], 0.0, parent, 1.0};
    std::vector<double> dw(atoms.size() * 3);
    double weight = 0.0;
    internal::BeckeGrid(atoms.data(), static_cast<int>(atoms.size()), level).response(&point, 1, dw.data(), &weight);
    return weight;
}

/// Compare the weight derivatives of one retained point per atom with central differences.
void expect_weight_differences(const std::vector<native::Atom>& atoms, const MolecularGrid& grid,
                               const std::vector<std::size_t>& fd_indices,
                               const std::vector<std::vector<double>>& fd_derivatives)
{
    const std::size_t natm = atoms.size();
    const int n_atoms = static_cast<int>(natm);
    constexpr double h = 1e-5;
    for (std::size_t k = 0; k < natm * 3; ++k)
    {
        auto displaced = atoms;
        displaced[k / 3].pos[k % 3] += h;
        const MolecularGrid plus(displaced.data(), n_atoms, GridLevel::Fine);
        displaced[k / 3].pos[k % 3] -= 2 * h;
        const MolecularGrid minus(displaced.data(), n_atoms, GridLevel::Fine);
        for (std::size_t parent = 0; parent < natm; ++parent)
        {
            const auto& p = grid.points[fd_indices[parent]];
            double xyz[3] = {p.x, p.y, p.z};
            const double shift = k / 3 == parent ? h : 0;
            xyz[k % 3] += shift;
            const auto locate = [&](const MolecularGrid& g) -> const GridPoint* {
                for (const auto& q : g.points)
                {
                    if (q.parent_atom == static_cast<int>(parent) && point_distance(q, xyz) < 1e-11)
                        return &q;
                }
                return nullptr;
            };
            const auto* pp = locate(plus);
            ASSERT_NE(pp, nullptr);
            xyz[k % 3] -= 2 * shift;
            const auto* pm = locate(minus);
            ASSERT_NE(pm, nullptr);
            EXPECT_NEAR((pp->weight - pm->weight) / (2 * h), fd_derivatives[parent][k], 1e-8);
        }
    }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one pass over the grid, one comparison per property
void check_spice_grid(bool moving)
{
    const auto pin = atv_test::Reference::load<GridPin>("molecular_grid");
    const std::vector<native::Atom> atoms(pin.centers.begin(), pin.centers.end());
    const std::size_t natm = atoms.size();
    const int n_atoms = static_cast<int>(natm);
    ASSERT_EQ(natm, 3u);
    std::size_t total_raw = 0;
    std::size_t total_discarded = 0;
    {
        const internal::BeckeGrid engine(atoms.data(), n_atoms, GridLevel::Fine);
        const auto raw = engine.raw_points();
        const MolecularGrid grid(atoms.data(), n_atoms, GridLevel::Fine);
        std::vector<double> dw(moving ? raw.size() * natm * 3 : 0);
        if (moving)
            engine.response(raw.data(), raw.size(), dw.data());
        std::size_t sequence = 0;
        std::size_t retained_sequence = 0;
        std::size_t negatives = 0;
        double max_xyz = 0;
        double max_weight = 0;
        double max_response = 0;
        double max_translation = 0;
        std::vector<std::size_t> fd_indices(natm);
        std::vector<std::vector<double>> fd_derivatives(natm);
        for (std::size_t parent = 0; parent < natm; ++parent)
        {
            double best_response = 0;
            for (const auto& [n, rows] : pin.shells[parent])
            {
                const std::size_t width = 5 + 3 * natm;
                ASSERT_EQ(rows.size(), n * width);
                const auto* order = spice_grid_pin::angular_order(n);
                for (int j = 0; j < n; ++j)
                {
                    const auto* ref = rows.data() + order[j] * width;
                    ASSERT_LT(sequence, raw.size());
                    const auto& p = raw[sequence];
                    ASSERT_EQ(p.parent_atom, static_cast<int>(parent));
                    max_xyz = std::max(max_xyz, point_distance(p, ref));
                    max_weight = std::max(max_weight, std::abs(p.weight - ref[3]));
                    EXPECT_NEAR(p.volume, ref[4], 1e-11);
                    const bool keep = std::abs(ref[3]) > 1e-30;
                    ASSERT_EQ(std::abs(p.weight) > 1e-30, keep) << "raw index " << sequence;
                    if (keep)
                    {
                        ASSERT_LT(retained_sequence, grid.points.size());
                        const auto& q = grid.points[retained_sequence];
                        EXPECT_EQ(p.x, q.x);
                        EXPECT_EQ(p.y, q.y);
                        EXPECT_EQ(p.z, q.z);
                        EXPECT_EQ(p.weight, q.weight);
                        EXPECT_EQ(p.volume, q.volume);
                        EXPECT_EQ(p.parent_atom, q.parent_atom);
                        EXPECT_EQ(std::signbit(p.weight), std::signbit(ref[3]));
                    }
                    else
                    {
                        ++total_discarded;
                    }
                    negatives += static_cast<std::size_t>(p.weight < 0);
                    if (moving)
                    {
                        double sum[3]{};
                        double largest = 0;
                        const auto* deriv = dw.data() + sequence * natm * 3;
                        for (std::size_t k = 0; k < natm * 3; ++k)
                        {
                            ASSERT_TRUE(std::isfinite(deriv[k]));
                            max_response = std::max(max_response, std::abs(deriv[k] - ref[5 + k]));
                            largest = std::max(largest, std::abs(deriv[k]));
                            sum[k % 3] += deriv[k];
                        }
                        for (double v : sum)
                            max_translation = std::max(max_translation, std::abs(v));
                        const auto* c = atoms[parent].pos;
                        if (keep && std::hypot(p.x - c[0], p.y - c[1], p.z - c[2]) < 5 && std::abs(p.weight) > 1e-4 &&
                            largest > best_response)
                        {
                            best_response = largest;
                            fd_indices[parent] = retained_sequence;
                            fd_derivatives[parent].assign(deriv, deriv + natm * 3);
                        }
                    }
                    retained_sequence += static_cast<std::size_t>(keep);
                    ++sequence;
                }
            }
            if (moving)
            {
                ASSERT_GT(best_response, 1e-4);
            }
        }
        EXPECT_EQ(sequence, raw.size());
        EXPECT_EQ(retained_sequence, grid.points.size());
        EXPECT_GT(negatives, 0u);
        EXPECT_LE(max_xyz, 1e-12);
        EXPECT_LE(max_weight, 1e-12);
        EXPECT_LE(max_response, 1e-10);
        EXPECT_LE(max_translation, 1e-11);
        total_raw += sequence;
        if (moving)
            expect_weight_differences(atoms, grid, fd_indices, fd_derivatives);
    }
    EXPECT_EQ(total_raw, 33698u);
    EXPECT_EQ(total_discarded, 46u);
}

} // namespace

TEST(BeckeGrid, RawPointsMatchPySCFSpiceLevel3Grid) { check_spice_grid(false); }

TEST(BeckeGrid, ResponseMatchesPySCFSpiceLevel3MovingWeights) { check_spice_grid(true); }

TEST(BeckeGrid, ResponseTileTailsAndThreadsAreDeterministic)
{
    const native::Atom atoms[] = {{8, {0, 0, 0}}, {1, {0, 1.43, 1.1}}, {1, {0, -1.43, 1.1}}};
    const internal::BeckeGrid engine(atoms, 3, GridLevel::Fine);
    const int old_threads = omp_get_max_threads();
    omp_set_num_threads(1);
    const auto raw = engine.raw_points();
    std::vector<GridPoint> selected;
    for (std::size_t i = 0; i < raw.size(); i += 37)
        selected.push_back(raw[i]);
    // One full tile plus tails on either side of parent boundaries; repeated
    // same-parent points also exercise the final scalar SIMD lane.
    selected.insert(selected.end(), raw.begin(), raw.begin() + 513);
    std::vector<double> expected(selected.size() * 9);
    std::vector<double> actual(expected.size());
    engine.response(selected.data(), selected.size(), expected.data());
    omp_set_num_threads(4);
    engine.response(selected.data(), selected.size(), actual.data());
    const auto threaded = engine.raw_points();
    omp_set_num_threads(old_threads);
    EXPECT_EQ(expected, actual);
    ASSERT_EQ(raw.size(), threaded.size());
    for (std::size_t i = 0; i < raw.size(); ++i)
    {
        EXPECT_EQ(raw[i].x, threaded[i].x);
        EXPECT_EQ(raw[i].y, threaded[i].y);
        EXPECT_EQ(raw[i].z, threaded[i].z);
        EXPECT_EQ(raw[i].weight, threaded[i].weight);
    }
    for (std::size_t count : {0u, 1u, 7u, 511u, 512u, 513u})
    {
        std::vector<double> prefix(count * 9 + 2, -99);
        engine.response(raw.data(), count, prefix.data() + 1);
        EXPECT_EQ(prefix.front(), -99);
        EXPECT_EQ(prefix.back(), -99);
        for (std::size_t i = 0; i < count; ++i)
        {
            double scalar[9];
            const auto& p = raw[i];
            engine.response(&p, 1, scalar);
            for (int k = 0; k < 9; ++k)
                EXPECT_NEAR(prefix[1 + i * 9 + k], scalar[k], 1e-12);
        }
    }
}

TEST(BeckeGrid, AccumulateCurvatureMovingMidpoint)
{
    // At the midpoint mu = R0/R - 1. The triple step has slope 27/8
    // and zero curvature at mu=0. The point moves with the first atom.
    constexpr double r = 2.5;
    const native::Atom atoms[] = {{1, {0, 0, 0}}, {1, {r, 0, 0}}};
    const internal::BeckeGrid grid(atoms, 2, GridLevel::Fine);
    const GridPoint points[] = {{r / 2, 0, 0, 0.5, 0, 1}};
    double dw[6]{};
    double h[36]{};
    const double energy = 1;
    grid.response(points, 1, dw);
    grid.accumulate_curvature(points, &energy, dw, h);
    const double expected = -27 / (8 * r * r);
    EXPECT_NEAR(h[21], expected, 1e-14);
    EXPECT_NEAR(h[0], expected, 1e-14);
    EXPECT_NEAR(h[3], -expected, 1e-14);
    EXPECT_NEAR(h[18], -expected, 1e-14);
}

TEST(BeckeGrid, RawPointsMatchLegacyLevelsAndSingleAtom)
{
    const native::Atom atoms[] = {{8, {0, 0, 0}}, {1, {0, 1.43, 1.1}}, {1, {0, -1.43, 1.1}}};
    for (auto level : {GridLevel::SG0, GridLevel::SG1})
    {
        const internal::BeckeGrid engine(atoms, 3, level);
        const auto raw = engine.raw_points(7, 50);
        const MolecularGrid grid(atoms, 3, level, 7, 50);
        std::size_t kept = 0;
        for (const auto& p : raw)
        {
            if (std::abs(p.weight) > 1e-30)
            {
                ASSERT_LT(kept, grid.points.size());
                const auto& q = grid.points[kept++];
                EXPECT_EQ(p.x, q.x);
                EXPECT_EQ(p.y, q.y);
                EXPECT_EQ(p.z, q.z);
                EXPECT_EQ(p.weight, q.weight);
                EXPECT_EQ(p.volume, q.volume);
            }
        }
        EXPECT_EQ(kept, grid.points.size());
        // Moving-parent finite differences exercise the level-specific radius
        // adjustment without adopting the separately owned gradient consumer.
        const auto p = raw[raw.size() / 2];
        double dw[9];
        engine.response(&p, 1, dw);
        constexpr double h = 1e-5;
        for (int a = 0; a < 3; ++a)
        {
            for (int d = 0; d < 3; ++d)
            {
                auto plus = std::vector<native::Atom>(atoms, atoms + 3);
                auto minus = plus;
                plus[a].pos[d] += h;
                minus[a].pos[d] -= h;
                double xyz[3] = {p.x, p.y, p.z};
                if (a == p.parent_atom)
                    xyz[d] += h;
                const double wp = partition_weight(plus, xyz, p.parent_atom, level);
                if (a == p.parent_atom)
                    xyz[d] -= 2 * h;
                const double wm = partition_weight(minus, xyz, p.parent_atom, level);
                EXPECT_NEAR(dw[a * 3 + d], (wp - wm) / (2 * h) * p.volume, 1e-8);
            }
        }
    }
    double dw[3] = {9, 9, 9};
    double weight = 0;
    const GridPoint centre{0, 0, 0, 0, 0, 1};
    internal::BeckeGrid(atoms, 1, GridLevel::Fine).response(&centre, 1, dw, &weight);
    EXPECT_EQ(weight, 1);
    for (double v : dw)
        EXPECT_EQ(v, 0);
    EXPECT_TRUE(internal::BeckeGrid(nullptr, 0, GridLevel::Fine).raw_points().empty());
}

#endif // ATV_HAS_HF
