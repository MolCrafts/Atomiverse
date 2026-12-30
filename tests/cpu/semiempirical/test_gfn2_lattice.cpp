#include "../../../src/cpu/semiempirical/gfn2_lattice.h"
#include <cmath>
#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::semiempirical::internal;

TEST(Gfn2Lattice, UpdateCrossesTranslationShellWithoutReallocation)
{
    ATV::cpu::Frame frame(1);
    ATV::cpu::Context context;
    ATV::cpu::PairList full;
    full.inum = 1;
    full.cutoff = 27.;
    context.md.full_pair_list = &full;
    frame.box = ATV::cpu::Box::cubic(40.1 / ATV::units::kAngstromInBohr);
    Gfn2Lattice lattice(frame.box, 1, 1.);
    const auto* translations = lattice.charge_translations().data();
    // For a cube the grid has (2 ceil(40 / side) + 1)^3 entries.
    ASSERT_EQ(lattice.charge_translations().size(), 27U);
    frame.box = ATV::cpu::Box::cubic(39.9 / ATV::units::kAngstromInBohr);
    lattice.update({context, frame});
    EXPECT_EQ(lattice.charge_translations().size(), 125U);
    EXPECT_EQ(lattice.charge_translations().data(), translations);
}

TEST(Gfn2Lattice, UpdateRequiresPreparationForLargeCellChange)
{
    ATV::cpu::Frame frame(1);
    ATV::cpu::Context context;
    ATV::cpu::PairList full;
    full.inum = 1;
    full.cutoff = 2.7;
    context.md.full_pair_list = &full;
    // A 1 nm cube spans ceil(100 / 18.897) = 6 shells in each direction.
    Gfn2Lattice lattice(ATV::cpu::Box::cubic(1.), 1, 10.);
    ASSERT_EQ(lattice.moment_translations().size(), 13U * 13U * 13U);
    frame.box = ATV::cpu::Box::cubic(.5);
    EXPECT_THROW(lattice.update({context, frame}), std::length_error);
    EXPECT_EQ(lattice.moment_translations().size(), 13U * 13U * 13U);
    lattice.prepare(frame.box);
    EXPECT_NO_THROW(lattice.update({context, frame}));
    EXPECT_EQ(lattice.moment_translations().size(), 23U * 23U * 23U);
}

TEST(Gfn2Lattice, WeightHalvesOrderedSelfImages)
{
    EXPECT_EQ(Gfn2Lattice::weight(1, 1), 0.5);
    EXPECT_EQ(Gfn2Lattice::weight(1, 0), 1.);
}

TEST(Gfn2Lattice, WaveIncludesOppositeVectorAndStrainDerivative)
{
    // G=(2,0,0), alpha=1, volume=pi so x=1. E1(1) from the
    // convergent exponential integral series, DLMF 6.6.2.
    const auto wave = Gfn2Lattice::wave({2, 0, 0}, 1., ATV::units::pi);
    EXPECT_NEAR(wave.w, 2 / std::exp(1.), 1e-14);
    EXPECT_NEAR(wave.w3, 4 * 0.21938393439552027, 1e-14);
    EXPECT_NEAR(4 * wave.slope - wave.w, 6 / std::exp(1.), 1e-14);
}

TEST(Gfn2Lattice, AddDyadKeepsTensorShearForOppositeImages)
{
    Strain strain{};
    add_dyad(strain, {1., 0., 0.}, {1., 2., 3.}, 0.5);
    add_dyad(strain, {-1., 0., 0.}, {-1., -2., -3.}, 0.5);
    EXPECT_EQ(strain, (Strain{1., 0., 0., 1., 1.5, 0.}));
}

TEST(Gfn2Lattice, DispersionSwitchHasQuinticMidpointSlope)
{
    // At x=1/2 the quintic smoothstep has value 1/2 and slope 15/8.
    constexpr double r = 24.975;
    const auto mid = ATV::cpu::scf::internal::dispersion_switch(r * r, 25., 0.05);
    EXPECT_NEAR(mid.weight, 0.5, 1.e-13);
    EXPECT_NEAR(mid.dr2, -15. / (16. * r * 0.05), 1.e-13);
}
} // namespace
