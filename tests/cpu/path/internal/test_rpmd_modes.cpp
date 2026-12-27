#include "atomiverse/cpu/path/internal/rpmd_modes.h"
#include <gtest/gtest.h>
#include <numbers>
using namespace ATV;
using cpu::path::internal::RpmdModes;

TEST(RpmdModes, AdvanceRotatesCyclicWavesAndDriftsCentroid) {
    cpu::Frame f(1);
    f.span(kAtom_mass)[0] = 2;
    for (int p : {2, 3, 4, 5}) {
        cpu::ReplicaSet ring(f,
                             cpu::IdentityReplication(std::vector<double>(p)));
        for (int k = 1; k <= p / 2; ++k) {
            double angle = 2 * std::numbers::pi * k / p;
            for (int b = 0; b < p; ++b) {
                ring.frame(b).span(kAtom_x)[0] = 1 + std::cos(angle * b);
                ring.frame(b).span(kAtom_vx)[0] = .5;
            }
            RpmdModes modes(ring, 3, .2, 0, 1);
            modes.advance(0);
            double w = 6 * std::sin(angle / 2);
            for (int b = 0; b < p; ++b) {
                EXPECT_NEAR(ring.frame(b).span(kAtom_x)[0],
                            1.1 + std::cos(angle * b) * std::cos(.2 * w),
                            1e-13);
                EXPECT_NEAR(ring.frame(b).span(kAtom_vx)[0],
                            .5 - w * std::cos(angle * b) * std::sin(.2 * w),
                            1e-13);
            }
        }
    }
}

TEST(RpmdModes, AdvanceUsesEachTrappedMassForInterleavedAtoms) {
    cpu::Frame f(3);
    auto mass = f.span(kAtom_mass);
    mass[0] = mass[2] = 2;
    mass[1] = 8;
    for (int i = 0; i < 3; ++i)
        f.span(kAtom_x)[i] = i + 1;
    cpu::ReplicaSet ring(f, cpu::IdentityReplication(std::vector<double>(5)));
    RpmdModes modes(ring, 3, .2, 8, 1);
    modes.advance(0);
    // Coincident beads excite only the centroid, with frequency sqrt(K/m).
    for (int b = 0; b < ring.size(); ++b)
        for (int i = 0; i < 3; ++i) {
            double w = std::sqrt(8 / mass[i]);
            EXPECT_NEAR(ring.frame(b).span(kAtom_x)[i],
                        (i + 1) * std::cos(.2 * w), 1e-13);
            EXPECT_NEAR(ring.frame(b).span(kAtom_vx)[i],
                        -(i + 1) * w * std::sin(.2 * w), 1e-13);
        }
}
