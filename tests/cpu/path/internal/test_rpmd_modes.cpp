#include "atomiverse/cpu/path/internal/pimd_modes.h"
#include "atomiverse/cpu/path/internal/rpmd_modes.h"
#include <gtest/gtest.h>
#include <numbers>
using namespace ATV;
using cpu::path::internal::LocalPile;
using cpu::path::internal::PimdModes;
using cpu::path::internal::RpmdModes;

TEST(RpmdModes, AdvanceRotatesCyclicWavesAndDriftsCentroid)
{
    cpu::Frame f(1);
    f.span(kAtom_mass)[0] = 2;
    for (int p : {2, 3, 4, 5})
    {
        cpu::ReplicaSet ring(f, cpu::IdentityReplication(std::vector<double>(p)));
        for (int k = 1; k <= p / 2; ++k)
        {
            double angle = 2 * std::numbers::pi * k / p;
            for (int b = 0; b < p; ++b)
            {
                ring.frame(b).span(kAtom_x)[0] = 1 + std::cos(angle * b);
                ring.frame(b).span(kAtom_vx)[0] = .5;
            }
            RpmdModes modes(ring, 3, .2, 0, 1);
            modes.advance(0);
            double w = 6 * std::sin(angle / 2);
            for (int b = 0; b < p; ++b)
            {
                EXPECT_NEAR(ring.frame(b).span(kAtom_x)[0], 1.1 + std::cos(angle * b) * std::cos(.2 * w), 1e-13);
                EXPECT_NEAR(ring.frame(b).span(kAtom_vx)[0], .5 - w * std::cos(angle * b) * std::sin(.2 * w), 1e-13);
            }
        }
    }
}

// Ceriotti et al., JCP 133, 124104 (2010), Eqs. 26-36. A unit impulse
// on bead zero has no sine component. For the last two z components the
// innovations are draws 513 and 514 (zero based) of each mode's second
// SplitMix64/Box-Muller stream. T=.8, omega_P=3, dt=.002, tau=.04,
// seed 41, mass scale 2.5. Rows follow the real Fourier order.
TEST(RpmdModes, PileHalfStepMatchesOddAndEvenImpulseAtBatchTail)
{
    constexpr double expected[][2] = {
        {.735287759505771, .4767531649274551},       {.9059056566384022, .483608783093412},
        {-.009877883667033351, -.08478648234124643}, {.6864855197602651, .38795548421102233},
        {.8033253757598837, .3622861452922363},      {.48178912607300645, .3889164581636507},
        {-.036680314614824266, -.09824259539011279}};
    constexpr int n = 513;
    cpu::Frame frame(n);
    for (int i = 0; i < n; ++i)
        frame.span(kAtom_mass)[i] = 1 + i % 2;
    int row = 0;
    for (int p : {3, 4})
    {
        cpu::ReplicaSet ring(frame, cpu::IdentityReplication(std::vector<double>(p)));
        for (int i : {n - 2, n - 1})
            ring.frame(0).span(kAtom_vz)[i] = 1;
        RpmdModes modes(ring, 3, .002, 0, 2.5, LocalPile(p, 3ULL * n, 1., p * .8, 9., .002, .04, 41));
        modes.pile_half_step();
        for (int j = 0; j < p; ++j, ++row)
        {
            for (int i : {n - 2, n - 1})
            {
                double value = 0;
                for (int b = 0; b < p; ++b)
                    value += PimdModes::basis(b, j, p) * ring.frame(b).span(kAtom_vz)[i];
                EXPECT_NEAR(value, expected[row][i - (n - 2)], 1e-12);
            }
        }
    }
}

TEST(RpmdModes, PileHalfStepSamplesConditionalGaussianByMassAndMode)
{
    // A unit bead-zero impulse gives initial V_j = C_0j. Compare the
    // conditional moments with the OU law at five standard errors.
    constexpr int count = 8192;
    constexpr int p = 5;
    cpu::Frame frame(2 * count);
    for (int i = 0; i < 2 * count; ++i)
        frame.span(kAtom_mass)[i] = 1 + i % 2;
    cpu::ReplicaSet ring(frame, cpu::IdentityReplication(std::vector<double>(p)));
    std::fill_n(ring.frame(0).span(kAtom_vx).data(), 2 * count, 1.);
    RpmdModes modes(ring, 3, .002, 0, 2.5, LocalPile(p, 6ULL * count, 1., p * .8, 9., .002, .04, 41));
    modes.pile_half_step();
    for (int j = 0; j < p; ++j)
    {
        const double gamma = j ? 12 * std::sin(std::numbers::pi * j / p) : 1 / .04;
        const double a = std::exp(-.001 * gamma);
        const double mean = a * PimdModes::basis(0, j, p);
        for (int group : {0, 1})
        {
            const double variance = p * .8 * (1 - a * a) / (2.5 * (group + 1));
            double sum = 0;
            double squares = 0;
            for (int i = group; i < 2 * count; i += 2)
            {
                double value = 0;
                for (int b = 0; b < p; ++b)
                    value += PimdModes::basis(b, j, p) * ring.frame(b).span(kAtom_vx)[i];
                sum += value;
                squares += value * value;
            }
            EXPECT_NEAR(sum / count, mean, 5 * std::sqrt(variance / count));
            EXPECT_NEAR((squares - sum * sum / count) / (count - 1), variance,
                        5 * variance * std::sqrt(2. / (count - 1)));
        }
    }
}
