/// @file tests/cpu/scf/internal/test_hf3c_corrections.cpp
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/scf/internal/hf3c_corrections.h"
#include <cmath>
#include <gtest/gtest.h>

using namespace ATV;
using cpu::scf::internal::HF3cCorrections;
using cpu::scf::internal::slater_overlap;

TEST(HF3cCorrections, SlaterOverlapMatchesEqualExponentOneS)
{
    // Normalized hydrogenic 1s integral exp(-x)(1+x+x^2/3), x=zeta R.
    EXPECT_NEAR(slater_overlap(1, 1, 1.5, 1.5, 2), 7 * std::exp(-3.0), 1e-14);
}

TEST(HF3cCorrections, SlaterOverlapIsSymmetricForUnequalShells)
{
    for (double b : {1.00000001, 2.5})
        EXPECT_NEAR(slater_overlap(2, 3, 1, b, 4), slater_overlap(3, 2, b, 1, 4), 1e-14);
}

TEST(HF3cCorrections, LaunchMatchesHydrogenPair)
{
    // Closed form for H2 at R = 2 Bohr in the geometric counterpoise fit.
    // Sure and Grimme doi:10.1002/jcc.23317, HF/MINIX and H-H R0 tables.
    cpu::Frame frame(2);
    frame.span(kAtom_atomic_number)[0] = 1;
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_x)[1] = 2 * 0.52917726;
    HF3cCorrections terms;
    cpu::Evaluate pass;
    pass.set_neighbor(cpu::NeighborList<>{terms.neighbor_cutoff(), 0.01});
    pass.on(evaluate::Phase::evaluate).add_ref(terms);
    pass.run(frame);
    const double r = frame.span(kAtom_x)[1] / 0.52917726;
    const double x = r * 1.1526 * 1.2F;
    const double overlap = (1 + x + x * x / 3) * std::exp(-x);
    EXPECT_NEAR(terms.gcp(), 2 * 0.129 * 0.042400F * std::exp(-1.1549 * std::pow(r, 1.1763)) / std::sqrt(0.5 * overlap),
                1e-14);
    EXPECT_NEAR(terms.srb(), -0.03 * std::exp(-0.7 * std::pow(2.1823F / 0.5291772083, 0.75) * r), 1e-14);
    EXPECT_LT(terms.d3(), 0);
}

TEST(HF3cCorrections, BuildRequiresFullCutoffCoverage)
{
    HF3cCorrections terms;
    cpu::Evaluate missing;
    missing.on(evaluate::Phase::evaluate).add_ref(terms);
    EXPECT_THROW(missing.build(), std::runtime_error);
    cpu::Evaluate short_list;
    short_list.set_neighbor(cpu::NeighborList<>{1.0, 0.1});
    short_list.on(evaluate::Phase::evaluate).add_ref(terms);
    EXPECT_THROW(short_list.build(), std::runtime_error);
}
