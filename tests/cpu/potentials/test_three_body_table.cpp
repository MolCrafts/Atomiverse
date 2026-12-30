#include "../neighbor/periodic_neighbor_fixture.h"
#include "atomiverse/cpu/potentials/three_body_table.h"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>

namespace
{
using namespace ATV;
using cpu::ThreeBodyTable;

TEST(ThreeBodyTable, ConstructorRejectsInvalidGrids)
{
    std::vector<ThreeBodyTable::Sample> rows(12);
    const auto check = [&](double cutoff, int count, double low, double high) {
        return ThreeBodyTable({{0, "A"}}, {{{"A", "A", "A"}, {cutoff, count, low, high, rows}}}).neighbor_cutoff();
    };
    EXPECT_THROW(check(0, 2, 1, 2), std::invalid_argument);
    EXPECT_THROW(check(-1, 2, 1, 2), std::invalid_argument);
    EXPECT_THROW(check(1, 1, 1, 2), std::invalid_argument);
    EXPECT_THROW(check(1, std::numeric_limits<int>::max(), 1, 2), std::invalid_argument);
    EXPECT_THROW(check(1, 2, 0, 2), std::invalid_argument);
    EXPECT_THROW(check(1, 2, 2, 2), std::invalid_argument);
    EXPECT_THROW(check(1, 2, 2, std::numeric_limits<double>::infinity()), std::invalid_argument);
    rows.front()[2] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(check(2, 2, 1, 2), std::invalid_argument);
    rows.front()[2] = 0;
    rows.pop_back();
    EXPECT_THROW(check(2, 2, 1, 2), std::invalid_argument);
}

TEST(ThreeBodyTable, NeighborCutoffAcceptsAliasedTypeIndices)
{
    ThreeBodyTable term({{0, "A"}, {17, "A"}},
                        {{{"A", "A", "A"}, {5.5, 2, 2, 4, std::vector<ThreeBodyTable::Sample>(12)}}});
    EXPECT_DOUBLE_EQ(term.neighbor_cutoff(), 5.5);
    EXPECT_EQ(term.neighbor_list_mode(), cpu::NeighborListMode::Full);
}

// Only a centre of type C can contribute. At N=2 there are three radial
// pairs and four angles each. U is the 1-based row number in the triangle.
ThreeBodyTable::Tables centered()
{
    ThreeBodyTable::Tables tables;
    for (const std::string i : {"C", "A"})
    {
        for (const std::string j : {"C", "A"})
        {
            for (const std::string k : {"C", "A"})
            {
                const bool active = i == "C" && j == "A" && k == "A";
                std::vector<ThreeBodyTable::Sample> rows(j == k ? 12 : 16);
                for (std::size_t h = 0; h < rows.size(); ++h)
                    rows[h] = {1, 1, -1, 0, -1, 0, static_cast<double>(h + 1)};
                tables[{i, j, k}] = {active ? 5.5 : 0, 2, 2, 4, std::move(rows)};
            }
        }
    }
    return tables;
}

TEST(ThreeBodyTable, ConstructorRequiresOrderedSquare)
{
    auto tables = centered();
    const std::map<int, std::string> types{{0, "C"}, {1, "A"}};
    std::get<4>(tables.at({"C", "A", "C"})).resize(12);
    EXPECT_THROW(ThreeBodyTable(types, tables), std::invalid_argument);
    tables.erase({"C", "A", "C"});
    EXPECT_THROW(ThreeBodyTable(types, tables), std::invalid_argument);
}

void evaluate(ThreeBodyTable& term, cpu::Frame& f, bool forces, bool stress)
{
    f.box = cpu::Box::cubic(24);
    for (int i = 0; i < f.nlocal(); ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = i == 0 ? 0 : 1;
        f.span(kAtom_x)[i] += 12;
        f.span(kAtom_y)[i] += 12;
        f.span(kAtom_z)[i] += 12;
    }
    test::ListedFrame fixture(f, term.neighbor_cutoff());
    term.build({fixture.context, f});
    term.launch({fixture.context, f, 0, 0, forces, stress});
    fixture.context.md.chunk_forces->flush();
}

TEST(ThreeBodyTable, LaunchIncludesSupportEdgesAndBiasesTiesDown)
{
    ThreeBodyTable term({{0, "C"}, {1, "A"}}, centered());
    const auto energy = [&](double r, double x, double y) {
        cpu::Frame f(3);
        f.span(kAtom_x)[1] = r;
        f.span(kAtom_x)[2] = x;
        f.span(kAtom_y)[2] = y;
        evaluate(term, f, false, false);
        return f.meta.get(kEnergy);
    };
    EXPECT_EQ(energy(1, -5, 0), 8);
    EXPECT_EQ(energy(0.99, -5, 0), 0);
    EXPECT_EQ(energy(1, -5.01, 0), 0);
    EXPECT_EQ(energy(2, 3, 0), 1);
    EXPECT_EQ(energy(3, 0, 4), 6);
    EXPECT_EQ(energy(3 + 2e-8, 0, 4), 10);
    EXPECT_EQ(energy(3, -2e-8, 4), 7);
}

TEST(ThreeBodyTable, LaunchSelectsBothSidesOfEveryAngularBoundary)
{
    auto tables = centered();
    constexpr std::size_t n = 7;
    // Only the central CAA section is active. Give each of its angular
    // samples energy equal to its index in the first radial pair.
    std::vector<ThreeBodyTable::Sample> rows(n * n * (n + 1));
    for (std::size_t h = 0; h < 2 * n; ++h)
        rows[h][6] = h;
    tables.at({"C", "A", "A"}) = {5.5, n, 2, 4, std::move(rows)};
    ThreeBodyTable term({{0, "C"}, {1, "A"}}, std::move(tables));
    for (std::size_t h = 1; h < 2 * n; ++h)
    {
        for (double shift : {-0.01, 0.01})
        {
            const double angle = (h * 90.0 / n + shift) * std::numbers::pi / 180;
            cpu::Frame f(3);
            f.span(kAtom_x)[1] = 2;
            f.span(kAtom_x)[2] = 2 * std::cos(angle);
            f.span(kAtom_y)[2] = 2 * std::sin(angle);
            evaluate(term, f, false, false);
            EXPECT_EQ(f.meta.get(kEnergy), shift < 0 ? h - 1 : h);
        }
    }
}

TEST(ThreeBodyTable, LaunchRoutesForcesAndVirialSeparately)
{
    auto tables = centered();
    std::get<2>(tables.at({"C", "A", "A"})) = 1;
    ThreeBodyTable term({{0, "C"}, {1, "A"}}, std::move(tables));
    for (bool forces : {true, false})
    {
        cpu::Frame f(3);
        f.span(kAtom_x)[1] = 2;
        f.span(kAtom_y)[2] = 4;
        evaluate(term, f, forces, !forces);
        EXPECT_EQ(f.meta.get(kEnergyPair), 6);
        EXPECT_EQ(f.span(kAtom_fx)[0], forces ? 2 : 0);
        EXPECT_EQ(f.span(kAtom_fy)[2], forces ? -4 : 0);
        EXPECT_EQ(f.meta.get(kStress)[0], forces ? 0 : -4);
        EXPECT_EQ(f.meta.get(kStress)[1], forces ? 0 : -16);
    }
}

TEST(ThreeBodyTable, LaunchCountsEveryCrossTilePairOnce)
{
    ThreeBodyTable term({{0, "C"}, {1, "A"}}, centered());
    constexpr int n = 133;
    cpu::Frame f(n + 1);
    // Collinear, distinct neighbours in the first bin. Each contributes
    // -r along x in n-1 triplets, and every pair contributes unit energy.
    for (int j = 1; j <= n; ++j)
        f.span(kAtom_x)[j] = 1 + j / 128.0;
    evaluate(term, f, true, true);
    EXPECT_EQ(f.meta.get(kEnergy), n * (n - 1) / 2);
    for (int j = 1; j <= n; ++j)
        EXPECT_EQ(f.span(kAtom_fx)[j], -(n - 1) * (1 + j / 128.0));
}
} // namespace
