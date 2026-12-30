#include "atomiverse/cpu/montecarlo/gibbs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include <gtest/gtest.h>
#include <limits>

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

TEST(Gibbs, ConstructorRequiresAProbabilityInRange)
{
    for (const double p :
         {0., -1., 1.1, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW((Gibbs{1, 19, Gibbs::VolumeExchange{64, p}}), std::invalid_argument);
    const Gibbs chain(1, 19, Gibbs::VolumeExchange{64, .5});
    ASSERT_TRUE(chain.volume_exchange());
    EXPECT_EQ(chain.volume_exchange()->dv_max, 64);
    EXPECT_EQ(chain.volume_exchange()->probability, .5);
}

TEST(Gibbs, RunKeepsPublishedPairOnVolumeRejection)
{
    cpu::Frame a(1);
    cpu::Frame b;
    a.box = b.box = cpu::Box::cubic(8);
    a.span(kAtom_tag)[0] = 11;
    a.span(kAtom_mass)[0] = 2;
    a.span(kAtom_type)[0] = 1;
    a.span(kAtom_x)[0] = 3;
    // Only the occupied box contributes to J. mt19937_64(2) proposes dV=322.88.
    // Use the occupied box as B so J=1-dV/512, below the second draw (0.85).
    Gibbs chain(1, 2, Gibbs::VolumeExchange{400, 1});
    configure(chain);
    chain.run(b, a, 0);
    const auto first = a.row_revision();
    const auto second = b.row_revision();
    const auto left = b.box.revision();
    const auto right = a.box.revision();
    chain.run(b, a, 1);
    ASSERT_TRUE(chain.last());
    ASSERT_TRUE(chain.last()->log_ratio);
    EXPECT_NEAR(*chain.last()->log_ratio, std::log1p(-322.88322095519544 / 512), 1e-12);
    EXPECT_EQ(chain.accepts(), 0);
    EXPECT_EQ(a.row_revision(), first);
    EXPECT_EQ(b.row_revision(), second);
    EXPECT_EQ(b.box.revision(), left);
    EXPECT_EQ(a.box.revision(), right);
    EXPECT_EQ(a.meta.get(cpu::kTagIndex).at(11), 0);
    EXPECT_EQ(a.span(kAtom_x)[0], 3);
    EXPECT_EQ(a.box.volume(), 512);
    EXPECT_EQ(b.box.volume(), 512);
}

struct RejectExpansion : cpu::Potential
{
    [[nodiscard]] std::string name() const override { return "reject_expansion"; }
    [[nodiscard]] bool trial_invariant() const override { return true; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        constexpr double first_delta = -12.68705058390327 * 64 / 400;
        if (std::abs(ctx.frame.box.volume() - (512 - first_delta)) < 1e-8)
            throw std::runtime_error("trial expansion");
    }
};

TEST(Gibbs, RunReplaysVolumeDrawAfterSecondEvaluationFailure)
{
    cpu::Frame a;
    cpu::Frame b;
    a.box = b.box = cpu::Box::cubic(8);
    // mt19937_64(8) gives dV = -12.68705058390327 * 64/400 on the first draw.
    Gibbs chain(1, 8, Gibbs::VolumeExchange{64, 1});
    configure(chain);
    chain.set_evaluator(1, RejectExpansion{});
    EXPECT_THROW(chain.run(a, b, 1), std::runtime_error);
    EXPECT_THROW(chain.run(a, b, 1), std::runtime_error);
    EXPECT_EQ(a.box.volume(), 512);
    EXPECT_EQ(b.box.volume(), 512);
    EXPECT_EQ(chain.attempts(), 0);
    EXPECT_FALSE(chain.last());
}

TEST(Gibbs, RunTransfersOneParticleWithTheVolumeRatio)
{
    // With one particle and U=0 the forward ratio is Vb/Va=8.
    // A move in the opposite direction then has the reciprocal ratio.
    cpu::Frame a(1);
    cpu::Frame b;
    a.box = cpu::Box::cubic(8);
    b.box = cpu::Box::cubic(16);
    a.span(kAtom_tag)[0] = 11;
    a.span(kAtom_mass)[0] = 2;
    a.span(kAtom_type)[0] = 1;
    a.span(kAtom_image)(0, 0) = 4;
    // Seed 12 moves the particle there and back with libstdc++ and libc++.
    Gibbs chain(1, 12);
    configure(chain);
    chain.run(a, b, 1);
    ASSERT_TRUE(chain.last().has_value());
    ASSERT_TRUE(chain.last()->accepted);
    ASSERT_TRUE(chain.last()->log_ratio.has_value());
    EXPECT_NEAR(*chain.last()->log_ratio, std::log(8.), 1e-12);
    EXPECT_EQ(a.nlocal(), 0);
    ASSERT_EQ(b.nlocal(), 1);
    EXPECT_EQ(b.span(kAtom_mass)[0], 2);
    EXPECT_EQ(b.span(kAtom_image)(0, 0), 0);
    EXPECT_EQ(b.meta.get(cpu::kTagIndex).at(11), 0);
    EXPECT_EQ(b.acquire_tag(), 12);
    chain.run(a, b, 1);
    ASSERT_TRUE(chain.last().has_value());
    ASSERT_TRUE(chain.last()->log_ratio.has_value());
    EXPECT_NEAR(*chain.last()->log_ratio, -std::log(8.), 1e-12);
}

TEST(Gibbs, RunRejectsEmptyDonorWithoutRedrawing)
{
    cpu::Frame a;
    cpu::Frame b(1);
    a.box = b.box = cpu::Box::cubic(8);
    b.span(kAtom_tag)[0] = 11;
    b.span(kAtom_mass)[0] = 1;
    b.span(kAtom_type)[0] = 1;
    Gibbs chain(1, 1);
    configure(chain);
    // The first five uniform numbers from mt19937_64(1) are below
    // one half. Only the sixth direction selects the occupied box.
    chain.run(a, b, 0);
    const auto first = a.row_revision();
    const auto second = b.row_revision();
    chain.run(a, b, 5);
    EXPECT_EQ(a.row_revision(), first);
    EXPECT_EQ(b.row_revision(), second);
    EXPECT_EQ(chain.attempts(), 5);
    EXPECT_EQ(chain.accepts(), 0);
    ASSERT_TRUE(chain.last());
    EXPECT_FALSE(chain.last()->tag);
    EXPECT_FALSE(chain.last()->log_ratio);
    chain.run(a, b, 1);
    EXPECT_EQ(chain.accepts(), 1);
    EXPECT_EQ(a.nlocal(), 1);
    EXPECT_EQ(b.nlocal(), 0);
    EXPECT_THROW(chain.set_units("metal"), std::logic_error);
}

TEST(Gibbs, RunRequiresBothPlansBeforeDrawing)
{
    cpu::Frame a;
    cpu::Frame b;
    a.box = b.box = cpu::Box::cubic(8);
    for (int side = 0; side < 2; ++side)
    {
        for (int fault = 0; fault < 3; ++fault)
        {
            Gibbs chain(1, 1);
            for (int box = 0; box < 2; ++box)
            {
                if (box != side || fault != 0)
                    chain.set_neighbor(box, cpu::NeighborList<>{box == side && fault == 1 ? 1. : 2.5, .3});
                if (box != side || fault != 2)
                    chain.set_evaluator(box, cpu::PairLJCut{1, 1, 2.5});
            }
            EXPECT_THROW(chain.run(a, b, 1), std::exception);
            EXPECT_EQ(chain.attempts(), 0);
            EXPECT_FALSE(chain.last());
        }
    }
}

struct RejectPopulation : cpu::Potential
{
    [[nodiscard]] std::string name() const override { return "reject_population"; }
    [[nodiscard]] bool trial_invariant() const override { return true; }
    [[nodiscard]] bool requires_tag_index() const override { return true; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        if (ctx.frame.nlocal() == 2)
        {
            // The first draw inserts tag 11 after the original owner, tag 22.
            EXPECT_EQ(ctx.frame.meta.get(cpu::kTagIndex).at(11), 1);
            throw std::runtime_error("trial population");
        }
    }
};

TEST(Gibbs, RunPreservesBothFramesOnSecondEvaluationFailure)
{
    cpu::Frame a(1);
    cpu::Frame b(1);
    a.box = b.box = cpu::Box::cubic(8);
    a.span(kAtom_tag)[0] = 11;
    b.span(kAtom_tag)[0] = 22;
    for (auto* f : {&a, &b})
    {
        f->span(kAtom_mass)[0] = 1;
        f->span(kAtom_type)[0] = 1;
        f->span(kAtom_fx)[0] = 5;
        f->meta.set(kEnergy, 7.);
    }
    Gibbs chain(1, 1);
    configure(chain);
    chain.set_evaluator(1, RejectPopulation{});
    const auto first = a.row_revision();
    const auto second = b.row_revision();
    EXPECT_THROW(chain.run(a, b, 1), std::runtime_error);
    // A failed batch must also restore the random stream. The next direction
    // would send the particle the other way and bypass the failing evaluator.
    EXPECT_THROW(chain.run(a, b, 1), std::runtime_error);
    EXPECT_EQ(a.row_revision(), first);
    EXPECT_EQ(b.row_revision(), second);
    for (auto* f : {&a, &b})
    {
        EXPECT_EQ(f->span(kAtom_fx)[0], 5);
        EXPECT_EQ(f->meta.get(kEnergy), 7.);
    }
    EXPECT_EQ(chain.attempts(), 0);
    EXPECT_FALSE(chain.last());
}

TEST(Gibbs, RunRejectsInvalidFrames)
{
    EXPECT_THROW((Gibbs{0, 1}), std::invalid_argument);
    Gibbs chain(1, 1);
    configure(chain);
    cpu::Frame a(1);
    cpu::Frame b(1);
    a.span(kAtom_tag)[0] = 11;
    b.span(kAtom_tag)[0] = 22;
    a.span(kAtom_mass)[0] = 1;
    b.span(kAtom_mass)[0] = 2;
    a.box = cpu::Box::cubic(8);
    EXPECT_THROW(chain.run(a, b, 0), std::invalid_argument);
    b.box = a.box;
    EXPECT_THROW(chain.run(a, b, -1), std::invalid_argument);
    EXPECT_THROW(chain.run(a, a, 0), std::invalid_argument);
    b.span(kAtom_tag)[0] = std::numeric_limits<TagInt>::max();
    EXPECT_THROW(chain.run(a, b, 0), std::invalid_argument);
    b.span(kAtom_tag)[0] = 22;
    b.span(kAtom_mass)[0] = 0;
    EXPECT_THROW(chain.run(a, b, 0), std::invalid_argument);
    b.span(kAtom_mass)[0] = 2;
    b.block("atoms").erase(kAtom_type.key);
    EXPECT_THROW(chain.run(a, b, 0), std::invalid_argument);
    b.insert_field(AtomFieldId::type);
    b.ensure_bonded_storage();
    EXPECT_THROW(chain.run(a, b, 0), std::invalid_argument);
}

TEST(Gibbs, RunRejectsDifferentReducedReferences)
{
    cpu::Frame a;
    cpu::Frame b;
    a.box = b.box = cpu::Box::cubic(8);
    units::annotate(a, "lj");
    units::annotate(b, "lj");
    units::annotate_reduced_reference(a, {"one", 1., 1., 1.});
    units::annotate_reduced_reference(b, {"two", 1., 1., 2.});
    Gibbs chain(1, 1);
    configure(chain);
    EXPECT_THROW(chain.run(a, b, 1), std::invalid_argument);
    EXPECT_EQ(chain.attempts(), 0);
}
} // namespace
