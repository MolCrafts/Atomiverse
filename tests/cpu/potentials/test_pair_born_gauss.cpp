#include "atomiverse/cpu/potentials/pair_born_gauss.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"
#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace ATV;
using cpu::PairBornGauss;
namespace pt = atv_test::potentials;

TEST(PairBornGauss, LaunchMatchesSignedRadialForce)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, born/gauss 5, coeff 100 2 1 4 2.
    // Dimer (1,3,4), (3.3,3,4). Unnormalized pe, first fx and volume times pair pxx.
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(12);
    frame.span(kAtom_x)[1] = 2.3;
    PairBornGauss pair(100, 2, 1, 4, 2, 5);
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, frame, energy, stress);
    EXPECT_NEAR(energy, 0.30750724839232724, 1e-14);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], -0.3359439663562429, 1e-14);
    EXPECT_NEAR(stress.v[0], 0.7726711226193584, 1e-14);
}

TEST(PairBornGauss, ConstructorRejectsInvalidParameters)
{
    constexpr auto inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(PairBornGauss(1, 0, 1, 1, 1, 5), std::invalid_argument);
    EXPECT_THROW(PairBornGauss(1, 1, 1, -1, 1, 5), std::invalid_argument);
    EXPECT_THROW(PairBornGauss(1, 1, 1, 1, 1, 0), std::invalid_argument);
    EXPECT_THROW(PairBornGauss(1, 1, 1, 1, inf, 5), std::invalid_argument);
    EXPECT_THROW(PairBornGauss(1, 1, inf, 1, 1, 5), std::invalid_argument);
    EXPECT_THROW(PairBornGauss(1, 1, 1, 1, 1, inf), std::invalid_argument);
    EXPECT_THROW(PairBornGauss(1, 1, 1, 1, 1, 5, false, {0, 0, 1.1}), std::invalid_argument);
}

TEST(PairBornGauss, ConstructorRequiresEveryUnorderedPairOnce)
{
    const std::array<double, 5> c{1, 2, 3, 4, 5};
    EXPECT_THROW(PairBornGauss({}, 5), std::invalid_argument);
    EXPECT_THROW(PairBornGauss({{{-1, 0}, c}}, 5), std::invalid_argument);
    EXPECT_THROW(PairBornGauss({{{0, 0}, c}, {{1, 1}, c}}, 5), std::invalid_argument);
    EXPECT_THROW(PairBornGauss({{{0, 0}, c}, {{1, 0}, c}, {{0, 1}, c}}, 5), std::invalid_argument);
    EXPECT_THROW(PairBornGauss({{{0, std::numeric_limits<int>::max()}, c}}, 5), std::invalid_argument);
}

TEST(PairBornGauss, LaunchRequiresCoveringList)
{
    cpu::Frame f(2);
    cpu::Context ctx;
    PairBornGauss pair(100, 2, 1, 4, 2, 5);
    pair.build({ctx, f});
    f.span(kAtom_x)[1] = 2;
    EXPECT_THROW(pair.launch({ctx, f, 0, 0}), std::runtime_error);
    auto pairs = atv_test::all_pairs_half(2);
    pairs.cutoff = 4.9;
    ctx.md.pair_list = &pairs;
    EXPECT_THROW(pair.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST(PairBornGauss, LaunchRejectsUnknownType)
{
    auto f = pt::four_atom_chain();
    PairBornGauss pair({{{0, 0}, {100, 2, 1, 4, 2}}}, 5);
    double energy = 0;
    pt::Voigt stress;
    for (int type : {-1, 1})
    {
        f.span(kAtom_type)[3] = type;
        EXPECT_THROW(pt::run_style(pair, f, energy, stress), std::invalid_argument);
    }
}

TEST(PairBornGauss, LaunchScalesShiftedOneFour)
{
    for (bool direct : {false, true})
    {
        auto f = pt::four_atom_chain();
        auto pairs = atv_test::all_pairs_half(4);
        // Exceed the reserved special-row cache without changing the listed pairs.
        if (direct)
            pairs.neighbors.resize(f.capacity() * cpu::md::kPairChunk + 1);
        cpu::Context ctx;
        ctx.md.pair_list = &pairs;
        PairBornGauss pair(0, 1, 2, 1, 4, 5, true, {0, 0, 0.5});
        pair.build({ctx, f});
        pair.launch({ctx, f, 0, 0});
        // At r=4.5 only the half-weight Gaussian survives. The shift leaves its slope intact.
        const double g = std::exp(-0.25);
        EXPECT_NEAR(f.meta.get(kEnergyPair), std::exp(-1.) - g, 1e-14);
        EXPECT_NEAR(f.span(kAtom_fx)[0], g, 1e-14);
        EXPECT_NEAR(f.span(kAtom_fx)[3], -g, 1e-14);
        EXPECT_EQ(f.span(kAtom_fx)[1], 0);
        EXPECT_NEAR(f.meta.get(kStress)[0], -4.5 * g, 1e-14);
    }
}

TEST(PairBornGauss, LaunchRejectsCoincidentSitesUnlessExcluded)
{
    auto f = pt::four_atom_chain();
    f.span(kAtom_x)[3] = 0;
    double energy = 0;
    pt::Voigt stress;
    PairBornGauss pair(1, 1, 0, 1, 0, 5);
    EXPECT_THROW(pt::run_style(pair, f, energy, stress), std::runtime_error);
    pt::zero_forces_energy(f);
    PairBornGauss excluded(1, 1, 0, 1, 0, 5, false, {0, 0, 0});
    pt::run_style(excluded, f, energy, stress);
    EXPECT_EQ(energy, 0);
    EXPECT_EQ(f.span(kAtom_fx)[0], 0);
}

TEST(PairBornGauss, LaunchRejectsOffCentreGaussianAtCoincidence)
{
    cpu::Frame frame(2);
    PairBornGauss pair(0, 1, 2, 1, 1, 5);
    double energy = 0;
    pt::Voigt stress;
    EXPECT_THROW(pt::run_style(pair, frame, energy, stress), std::runtime_error);
}

TEST(PairBornGauss, LaunchAcceptsCentredGaussianAtCoincidence)
{
    // U = -2 exp(-r²) has U(0) = -2 and zero gradient at the origin.
    cpu::Frame frame(2);
    PairBornGauss pair(0, 1, 2, 1, 0, 5);
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, frame, energy, stress);
    EXPECT_EQ(energy, -2);
    EXPECT_EQ(frame.span(kAtom_fx)[0], 0);
    EXPECT_EQ(stress.trace(), 0);
}

TEST(PairBornGauss, LaunchTruncatesAtCutoff)
{
    cpu::Frame frame(2);
    frame.span(kAtom_x)[1] = 5;
    PairBornGauss pair(100, 2, 1, 4, 2, 5);
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, frame, energy, stress);
    EXPECT_EQ(energy, 0);
    EXPECT_EQ(frame.span(kAtom_fx)[0], 0);
    EXPECT_EQ(stress.trace(), 0);
}
} // namespace
