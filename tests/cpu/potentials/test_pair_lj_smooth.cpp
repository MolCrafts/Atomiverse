#include "atomiverse/cpu/potentials/pair_lj_smooth.h"
#include "cpu/neighbor/all_pairs_list.h"
#include "cpu/potentials/pair_virial_helpers.h"

#include <cmath>
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
using cpu::PairLJSmooth;
namespace pt = atv_test::potentials;

TEST(PairLJSmooth, ConstructorRejectsInvalidParameters)
{
    EXPECT_THROW(PairLJSmooth(-1, 1, 1, 2), std::invalid_argument);
    EXPECT_THROW(PairLJSmooth(NAN, 1, 1, 2), std::invalid_argument);
    EXPECT_THROW(PairLJSmooth(1, 0, 1, 2), std::invalid_argument);
    EXPECT_THROW(PairLJSmooth(1, INFINITY, 1, 2), std::invalid_argument);
    EXPECT_THROW(PairLJSmooth(1, 1, 0, 2), std::invalid_argument);
    EXPECT_THROW(PairLJSmooth(1, 1, 3, 2), std::invalid_argument);
    EXPECT_THROW(PairLJSmooth(1, 1, 1, INFINITY), std::invalid_argument);
    EXPECT_THROW(PairLJSmooth(1, 1, 1e-30, 2), std::invalid_argument);
}

TEST(PairLJSmooth, NeighborCutoffCoversShell)
{
    PairLJSmooth pair(1, 1, 1, 2);
    EXPECT_EQ(pair.neighbor_cutoff(), 2);
    EXPECT_EQ(pair.respa_term(), ATV::md::RespaTerm::pair);
}

TEST(PairLJSmooth, LaunchRequiresCoveringList)
{
    cpu::Frame frame(2);
    frame.span(kAtom_x)[1] = 1.5;
    cpu::Context ctx;
    PairLJSmooth pair(1, 1, 1, 2);
    pair.build({ctx, frame});
    EXPECT_THROW(pair.launch({ctx, frame, 0, 0}), std::runtime_error);
    auto list = atv_test::all_pairs_half(2);
    list.cutoff = 1.9;
    ctx.md.pair_list = &list;
    EXPECT_THROW(pair.launch({ctx, frame, 0, 0}), std::runtime_error);
}

TEST(PairLJSmooth, LaunchRejectsInteractingOverlaps)
{
    cpu::Frame frame(2);
    double energy = 0;
    pt::Voigt stress;
    PairLJSmooth pair(1, 1, 1, 2);
    EXPECT_THROW(pt::run_style(pair, frame, energy, stress), std::runtime_error);
    PairLJSmooth inactive(0, 1, 1, 2);
    pt::run_style(inactive, frame, energy, stress);
    EXPECT_EQ(energy, 0);
}

TEST(PairLJSmooth, LaunchMatchesCubicBoundaryConditionsAndIntegral)
{
    // Unit LJ at r=1 gives F=24, F'=-456, U=0. F(2)=F'(2)=0 fixes
    // the other two coefficients. Integrating -F gives U(2-) = 26.
    for (double t : {0., 0.25, 0.5, 0.75, 0.999, 1.})
    {
        cpu::Frame frame(2);
        frame.span(kAtom_x)[0] = 1 + t;
        PairLJSmooth pair(1, 1, 1, 2, true);
        double energy = 0;
        pt::Voigt stress;
        pt::run_style(pair, frame, energy, stress);
        const double force = 24 + t * (-456 + t * (840 - 408 * t));
        const double integral = t * (-24 + t * (228 + t * (-280 + 102 * t)));
        EXPECT_NEAR(frame.span(kAtom_fx)[0], force, 1e-12);
        EXPECT_NEAR(energy, integral - 26, 1e-12);
    }
}

TEST(PairLJSmooth, LaunchMatchesShiftedShellDimer)
{
    // LAMMPS 22 Jul 2025 Update 4, units lj, lj/smooth 1.5 2.5,
    // pair_coeff 1 1 1.25 0.9375, shift yes, r=2 along x. Run 0:
    // pe, fx on the right atom, volume times pair pressure xx.
    cpu::Frame frame(2);
    frame.span(kAtom_x)[0] = 2;
    PairLJSmooth pair(1.25, 0.9375, 1.5, 2.5, true);
    double energy = 0;
    pt::Voigt stress;
    pt::run_style(pair, frame, energy, stress);
    EXPECT_NEAR(energy, 0.014363258237103313, 1e-14);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], 0.01644442212030628, 1e-14);
    EXPECT_NEAR(stress.v[0], 0.03288884424061255, 1e-14);
}
} // namespace
