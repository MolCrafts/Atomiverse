#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_expand.h"

#include "cpu/neighbor/all_pairs_list.h"
#include "cpu/potentials/pair_virial_helpers.h"

using namespace ATV;
namespace pot_test = atv_test::potentials;

TEST(PairLJExpand, ConstructorRejectsInvalidParameters)
{
    EXPECT_THROW(cpu::PairLJExpand(0, 1, 0, 2), std::invalid_argument);
    EXPECT_THROW(cpu::PairLJExpand(1, -1, 0, 2), std::invalid_argument);
    EXPECT_THROW(cpu::PairLJExpand(1, 1, 1, 0), std::invalid_argument);
    EXPECT_THROW(cpu::PairLJExpand(1, 1, -2, 2), std::invalid_argument);
    EXPECT_THROW(cpu::PairLJExpand(1, 1, NAN, 2), std::invalid_argument);
    EXPECT_THROW(cpu::PairLJExpand(INFINITY, 1, 0, 2), std::invalid_argument);
}

TEST(PairLJExpand, NeighborCutoffIncludesSignedDisplacement)
{
    cpu::PairLJExpand pair(1, 1, -0.25, 2.5);
    EXPECT_EQ(pair.pair_cutoff(), 2.25);
    EXPECT_EQ(pair.neighbor_cutoff(), 2.25);
}

TEST(PairLJExpand, RespaTermUsesPairLevel)
{
    EXPECT_EQ(cpu::PairLJExpand(1, 1, 0.25, 2.5).respa_term(), ATV::md::RespaTerm::pair);
}

TEST(PairLJExpand, LaunchUsesSignedDerivativeAndPhysicalShiftAcrossBoundary)
{
    for (bool shift : {false, true})
    {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(16);
        for (int i = 0; i < 2; ++i)
        {
            f.span(kAtom_x)[i] = i * 15.5;
            f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        f.meta.get(kEnergy) = 0;
        cpu::PairLJExpand pair(1, 1, 1.5, 2.5, shift);
        cpu::Evaluate eval;
        eval.set_neighbor(cpu::NeighborList<>{pair.neighbor_cutoff()});
        eval.set_evaluator(std::move(pair));
        eval.build();
        eval.run(f);
        const double q = std::pow(0.25, 6);
        EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), shift ? 4 * q * (1 - q) : 0);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], -24);
        EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 24);
    }
}

TEST(PairLJExpand, LaunchRejectsSingularDistances)
{
    for (double r : {0., 0.5})
    {
        cpu::Frame f(2);
        f.box = cpu::Box::cubic(16);
        for (int i = 0; i < 2; ++i)
        {
            f.span(kAtom_x)[i] = i * r;
            f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
        }
        cpu::Context ctx;
        const auto pairs = atv_test::all_pairs_half(f.nlocal());
        ctx.md.pair_list = &pairs;
        cpu::PairLJExpand pair(1, 1, 0.5, 2.5);
        pair.build({ctx, f});
        EXPECT_THROW(pair.launch({ctx, f, 0, 0}), std::runtime_error);
    }
}

TEST(PairLJExpand, LaunchVirialMatchesPhysicalPairSum)
{
    auto f = pot_test::cluster(1);
    cpu::PairLJExpand pair(1, 1, -0.25, 14.25);
    pot_test::expect_virial_matches_pair_sum(
        pair, f, 14,
        [](int, int, double r2) {
            const double r = std::sqrt(r2);
            const double s = r + 0.25;
            return 24 * (2 * std::pow(s, -13) - std::pow(s, -7)) / r;
        },
        1.);
}
