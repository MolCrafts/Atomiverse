/// @file tests/cuda/gpw/internal/test_periodic_d2.cu
#include "atomiverse/cpu/gpw/internal/periodic_d2.h"
#include "atomiverse/cuda/gpw/internal/periodic_d2.cuh"
#include <gtest/gtest.h>

using namespace ATV;
using ATV::cuda::gpw::internal::PeriodicD2;

TEST(PeriodicD2, RetrieveMatchesGpwCpuForDirectedPeriodicImages) {
    cpu::Frame frame(3);
    frame.box = cpu::Box::orthorhombic(5, 6, 7);
    for (int i = 0; i < 3; ++i) {
        frame.span(kAtom_atomic_number)[i] = i == 1 ? 8 : 1;
        frame.span(kAtom_x)[i] = 4.7 + i * 2.2;
        frame.span(kAtom_y)[i] = -1.3 * i;
        frame.span(kAtom_z)[i] = 1.8 * i + 0.13 * i * i;
    }
    const pw::D2 model{0.75, 38, {{1, {5, 1.9}}, {8, {24, 2.5}}}};
    const auto expected = cpu::gpw::internal::periodic_d2(frame, model);
    const auto actual = PeriodicD2(frame, model, nullptr).retrieve();
    EXPECT_NEAR(actual.energy_ha, expected.energy_ha,
                1e-9 * std::abs(expected.energy_ha));
    for (int i = 0; i < 3; ++i)
        for (int a = 0; a < 3; ++a)
            EXPECT_NEAR(actual.forces_ha_bohr[i][a],
                        expected.forces_ha_bohr[i][a],
                        1e-9 * std::abs(expected.forces_ha_bohr[i][a]));
    for (int a = 0; a < 6; ++a)
        EXPECT_NEAR(actual.virial_ha[a], expected.virial_ha[a],
                    1e-9 * std::abs(expected.virial_ha[a]));
}

TEST(PeriodicD2, RetrieveOmitsSelfForceAtInclusiveBoundary) {
    cpu::Frame frame(1);
    frame.box = cpu::Box::orthorhombic(5, 7, 8);
    frame.span(kAtom_atomic_number)[0] = 1;
    const double r = 5 * units::kAngstromInBohr;
    const auto term =
        PeriodicD2(frame, {1, r, {{1, {4, r / 2}}}}, nullptr).retrieve();
    EXPECT_NEAR(term.energy_ha, -1 / std::pow(r, 6), 1e-18);
    EXPECT_EQ(term.forces_ha_bohr[0], (std::array<double, 3>{}));
}
