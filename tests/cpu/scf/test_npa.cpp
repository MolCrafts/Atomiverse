#include "atomiverse/cpu/scf/npa.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <gtest/gtest.h>
#include <string_view>

namespace ATV::cpu::scf {
TEST(NPA, RunRejectsGhostsBeforePublishing) {
    RHF hf{BasisSet::STO3G};
    hf.ghost_atoms = {0};
    Frame frame(1);
    EXPECT_THROW(NPA{hf}.run(frame), std::invalid_argument);
    EXPECT_FALSE(frame.has("atoms", "npa_population"));
}

namespace internal {
TEST(NpaBasis, PublishUpdatesScalarWriteBackColumnsInFrameUnits) {
    Frame frame(2);
    units::annotate(frame, "si");
    for (double a : {0.25, 0.75}) {
        NpaBasis::publish(frame, {1, 1}, {{a, 0}, {1 - a, 0}}, 1, 1, 1);
        const auto columns =
            frame.block("atoms").resolve_columns(kColWriteBack);
        for (auto key : {kNpaPopulation, kNpaCharge, kNpaSpin}) {
            EXPECT_EQ(frame.span(key).cols(), 1);
            EXPECT_EQ(std::count_if(columns.begin(), columns.end(),
                                    [&](const auto& col) {
                                        return col.key
                                               == std::string_view(key.key);
                                    }),
                      1);
        }
        EXPECT_DOUBLE_EQ(frame.span(kNpaPopulation)[0], a);
        EXPECT_DOUBLE_EQ(frame.span(kNpaSpin)[1], 1 - a);
        EXPECT_NEAR(frame.span(kNpaCharge)[0], (1 - a) * 1.602176634e-19,
                    1e-33);
        auto native = units::convert(frame, "electronic");
        EXPECT_DOUBLE_EQ(native.span(kNpaPopulation)[0], a);
        EXPECT_DOUBLE_EQ(native.span(kNpaSpin)[1], 1 - a);
        EXPECT_DOUBLE_EQ(native.span(kNpaCharge)[0], 1 - a);
    }
}

TEST(NpaBasis, PublishRejectsNonconservingTracesBeforeWriting) {
    Frame frame(1);
    for (auto expected :
         {std::array{2, 0, 1}, std::array{1, 1, 1}, std::array{1, 0, 0}}) {
        EXPECT_THROW(NpaBasis::publish(frame, {1}, {{1, 0}}, expected[0],
                                       expected[1], expected[2]),
                     std::runtime_error);
        EXPECT_FALSE(frame.has("atoms", "npa_population"));
    }
}

TEST(NpaBasis, GroupReusesInterleavedShellsAndRejectsUnsupportedInputs) {
    NpaBasis basis;
    basis.species = {8, 1, 0, 119};
    NpaBasis::GroupIndex index(basis.species.size());
    basis.group(index, 0, 0);
    basis.group(index, 1, 0);
    basis.group(index, 0, 1);
    const auto& oxygen = basis.group(index, 0, 0);
    EXPECT_EQ(basis.groups.size(), 3u);
    EXPECT_EQ(&oxygen, &basis.groups.front());
    EXPECT_EQ(oxygen.core, 1);
    EXPECT_EQ(oxygen.minimal, 2);
    EXPECT_THROW(basis.group(index, 0, -1), std::invalid_argument);
    EXPECT_THROW(basis.group(index, 0, kMaxLOrbital + 1),
                 std::invalid_argument);
    EXPECT_THROW(basis.group(index, 2, 0), std::invalid_argument);
    EXPECT_THROW(basis.group(index, 3, 0), std::invalid_argument);
}

TEST(NpaBasis, PopulationsWeightValenceAndFollowPermutedOwners) {
    // For one occupied AO, S12=t and weights (1,t²) up to a common
    // factor. The second component of sqrt(W S W) e1 follows from the
    // closed form sqrt(A)=(A+sqrt(det A) I)/sqrt(tr A+2 sqrt(det A)).
    constexpr double t = 0.6;
    const double expected =
        std::pow(t, 6)
        / (1 + std::pow(t, 4) + 2 * t * t * std::sqrt(1 - t * t));
    NpaBasis basis{{1, 1}, {{0, 0, 0, 1, {{0}}}, {1, 0, 0, 1, {{1}}}}, 2};
    const SlaterDeterminant det{RealMatrix{{1.}, {0.}}, {0.}, {1.}, 1};
    const auto pop = basis.populations({{1, t}, {t, 1}}, det);
    EXPECT_NEAR(pop[1][0], expected, 1e-12);
    EXPECT_NEAR(pop[0][0], 1 - expected, 1e-12);
    EXPECT_EQ(pop[0][0], pop[0][1]);
    // Swap the AOs and independently change their normalization.
    std::swap(basis.groups[0].radial, basis.groups[1].radial);
    const SlaterDeterminant swapped{RealMatrix{{0.}, {0.5}}, {0.}, {1.}, 1};
    const auto other = basis.populations({{1, 2 * t}, {2 * t, 4}}, swapped);
    EXPECT_NEAR(other[0][0], pop[0][0], 1e-10);
    EXPECT_NEAR(other[1][1], pop[1][1], 1e-10);
}

TEST(NpaBasis, PopulationsPreserveSpinTracesAcrossRadialRotation) {
    // The first atom's occupations in input order are 2, 0, 1.
    // Sorting is essential: the empty direction must be Rydberg.
    const NpaBasis basis{
        {8, 1}, {{0, 0, 1, 2, {{0}, {1}, {2}}}, {1, 0, 0, 1, {{3}}}}, 4, true};
    for (double angle : {0., 0.37}) {
        const double x = std::cos(angle), y = std::sin(angle);
        const SlaterDeterminant det{
            RealMatrix{{1., 0.}, {0., y}, {0., x}, {0., 0.}},
            {0., 0.},
            {1., 1.},
            2,
            RealMatrix{{1., 0.}, {0., 0.}, {0., 0.}, {0., 1.}},
            {0., 0.},
            {1., 1.},
            2};
        const auto p = basis.populations(xt::eye<double>(4), det);
        EXPECT_NEAR(p[0][0], 2, 1e-12);
        EXPECT_NEAR(p[0][1], 1, 1e-12);
        EXPECT_NEAR(p[1][0], 0, 1e-12);
        EXPECT_NEAR(p[1][1], 1, 1e-12);
    }
}

TEST(NpaBasis, PopulationsRespectAngularLabelsUnderShellPermutation) {
    // Two p shells and an s shell. Only the x components overlap the
    // s function. Mix the radial functions, then permute both shells
    // and components so adjacency no longer identifies the x pair.
    NpaBasis basis{
        {8, 1}, {{0, 1, 0, 1, {{0, 1, 2}, {3, 4, 5}}}, {1, 0, 0, 1, {{6}}}}, 7};
    RealMatrix s = xt::eye<double>(7);
    s(0, 6) = s(6, 0) = 0.2;
    s(3, 6) = s(6, 3) = 0.3;
    RealMatrix c = xt::zeros<double>({7, 1});
    c(0, 0) = 0.6;
    c(3, 0) = 0.8;
    const auto p = basis.populations(s, {c, {0.}, {1.}, 1});
    const int perm[] = {5, 2, 0, 1, 6, 3, 4};
    RealMatrix t = s, f = c;
    for (int i = 0; i < 7; ++i) {
        f(perm[i], 0) = c(i, 0);
        for (int j = 0; j < 7; ++j)
            t(perm[i], perm[j]) = s(i, j);
    }
    basis.groups[0].radial = {{1, 6, 3}, {5, 2, 0}};
    basis.groups[1].radial = {{4}};
    const auto q = basis.populations(t, {f, {0.}, {1.}, 1});
    EXPECT_NEAR(p[0][0], q[0][0], 1e-10);
    EXPECT_NEAR(p[1][0], q[1][0], 1e-10);
}

TEST(NpaBasis, PopulationsRejectInvalidMetricsAndAmbiguousPartitions) {
    NpaBasis basis{{1, 1}, {{0, 0, 0, 1, {{0}}}, {1, 0, 0, 1, {{1}}}}, 2};
    const SlaterDeterminant det{RealMatrix{{1.}, {0.}}, {0.}, {1.}, 1};
    EXPECT_THROW(basis.populations(xt::eye<double>(3), det),
                 std::invalid_argument);
    EXPECT_THROW(basis.populations({{1, 1}, {1, 1}}, det), std::runtime_error);
    basis.groups = {{0, 0, 1, 2, {{0}, {1}}}};
    const SlaterDeterminant tied{xt::eye<double>(2), {0., 0.}, {1., 1.}, 2};
    EXPECT_THROW(basis.populations(xt::eye<double>(2), tied),
                 std::runtime_error);
}
} // namespace internal
} // namespace ATV::cpu::scf
