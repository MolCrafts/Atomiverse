#include "atomiverse/cpu/scf/gcp.h"
#include "cpu/neighbor/all_pairs_list.h"

#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace ATV;

struct GCP : testing::Test
{
    using Term = cpu::scf::GCP;
    cpu::Context ctx;
    cpu::Frame frame{2};
    cpu::PairList list = atv_test::all_pairs_half(2);
    Term term{Term::Method::HF3c};

    void SetUp() override
    {
        ctx.units = units::from_style("electron");
        ctx.md.pair_list = &list;
        frame.box = cpu::Box::cubic(150);
        frame.span(kAtom_atomic_number)[0] = frame.span(kAtom_atomic_number)[1] = 1;
        frame.span(kAtom_x)[1] = 2;
        frame.meta.set(kEnergy, 0.);
    }
};

TEST_F(GCP, ConstructorRejectsUnknownFit) { EXPECT_THROW(Term{static_cast<Term::Method>(2)}, std::invalid_argument); }

TEST_F(GCP, BuildRequiresPhysicalUnits)
{
    ctx.units = units::UnitSystem::lj();
    EXPECT_THROW(term.build({ctx, frame}), std::invalid_argument);
}

TEST_F(GCP, LaunchRejectsNonfinitePositions)
{
    term.build({ctx, frame});
    frame.span(kAtom_z)[1] = std::numeric_limits<StorageReal>::infinity();
    EXPECT_THROW(term.launch({ctx, frame}), std::invalid_argument);
}

TEST_F(GCP, LaunchAddsEnergyWithoutChangingForcesOnTrial)
{
    // Kruse & Grimme (2012), HF/MINIX H2 at 2 Bohr. The normalized
    // 1s overlap is exp(-x)(1+x+x²/3), x = eta * ZS(H) * R.
    constexpr double x = 1.1526 * 1.2 * 2;
    const double overlap = std::exp(-x) * (1 + x + x * x / 3);
    const double expected = 2 * .129 * .0424 * std::exp(-1.1549 * std::pow(2., 1.1763)) / std::sqrt(.5 * overlap);
    term.build({ctx, frame});
    frame.meta.set(kEnergy, 1.);
    frame.span(kAtom_fx)[0] = 3;
    term.launch({ctx, frame, 0, 0, false});
    EXPECT_NEAR(frame.meta.get(kEnergy), 1 + expected, 1e-8);
    EXPECT_EQ(frame.span(kAtom_fx)[0], 3);
}

TEST_F(GCP, LaunchReadsCurrentSpeciesAndHalfList)
{
    term.build({ctx, frame});
    list.numneigh[0] = 0;
    term.launch({ctx, frame});
    EXPECT_EQ(frame.meta.get(kEnergy), 0);
    list.numneigh[0] = 1;
    frame.span(kAtom_atomic_number)[0] = frame.span(kAtom_atomic_number)[1] = 2;
    term.launch({ctx, frame});
    EXPECT_EQ(frame.meta.get(kEnergy), 0); // He has no virtuals in MINIX.
    frame.span(kAtom_atomic_number)[0] = 1;
    term.launch({ctx, frame});
    EXPECT_GT(frame.meta.get(kEnergy), 0);
}
} // namespace
