#include "atomiverse/cpu/montecarlo/gibbs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include <gtest/gtest.h>

namespace
{
using namespace ATV;
using cpu::mc::Gibbs;

void configure(Gibbs& chain)
{
    chain.set_units("lj");
    for (int box = 0; box < 2; ++box)
    {
        chain.set_neighbor(box, cpu::NeighborList<>{2.5, .3});
        chain.set_evaluator(box, cpu::PairLJCut{0, 1, 2.5});
    }
}

TEST(Gibbs, RunTransfersOneParticleWithTheVolumeRatio)
{
    // With one particle and U=0 the forward ratio is Vb/Va=8.
    // A move in the opposite direction then has the reciprocal ratio.
    cpu::Frame a(1), b;
    a.box = cpu::Box::cubic(8);
    b.box = cpu::Box::cubic(16);
    a.span(kAtom_tag)[0] = 11;
    a.span(kAtom_mass)[0] = 2;
    a.span(kAtom_type)[0] = 1;
    a.span(kAtom_image)(0, 0) = 4;
    Gibbs chain(1, 1);
    configure(chain);
    chain.run(a, b, 1);
    ASSERT_TRUE(chain.last().has_value());
    ASSERT_TRUE(chain.last()->accepted);
    EXPECT_NEAR(*chain.last()->log_ratio, std::log(8.), 1e-12);
    EXPECT_EQ(a.nlocal(), 0);
    ASSERT_EQ(b.nlocal(), 1);
    EXPECT_EQ(b.span(kAtom_mass)[0], 2);
    EXPECT_EQ(b.span(kAtom_image)(0, 0), 0);
    EXPECT_EQ(b.meta.get(cpu::kTagIndex).at(11), 0);
    EXPECT_EQ(b.acquire_tag(), 12);
    chain.run(a, b, 1);
    EXPECT_NEAR(*chain.last()->log_ratio, -std::log(8.), 1e-12);
}
} // namespace
