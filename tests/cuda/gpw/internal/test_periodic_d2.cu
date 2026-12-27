/// @file tests/cuda/gpw/internal/test_periodic_d2.cu
#include "../../../cpu/gpw/internal/d2_helpers.h"
#include "atomiverse/cpu/gpw/internal/periodic_d2.h"
#include "atomiverse/cuda/gpw/internal/periodic_d2.cuh"
#include <gtest/gtest.h>

using namespace ATV;
using ATV::cuda::gpw::internal::PeriodicD2;

TEST(PeriodicD2, RetrieveMatchesGpwCpuForDirectedPeriodicImages) {
    for (const auto [n, cutoff] :
         {std::pair{3, 38.0}, std::pair{137, 14.0}, std::pair{137, 3.2}}) {
        SCOPED_TRACE(cutoff);
        cpu::Frame frame(n);
        frame.box = cpu::Box::orthorhombic(5, 6, 7);
        for (int i = 0; i < n; ++i) {
            frame.span(kAtom_atomic_number)[i] = i == 1 ? 8 : 1;
            frame.span(kAtom_x)[i] = 4.7 + i * 2.2 + 0.00017 * i * i;
            frame.span(kAtom_y)[i] = -1.3 * i + 0.00031 * i * i;
            frame.span(kAtom_z)[i] = 1.8 * i + 0.13 * i * i;
        }
        const pw::D2 model{0.75, cutoff, {{1, {5, 1.9}}, {8, {24, 2.5}}}};
        const auto expected = cpu::gpw::internal::periodic_d2(frame, model);
        const auto actual = PeriodicD2(frame, model, nullptr).retrieve();
        EXPECT_NEAR(actual.energy_ha, expected.energy_ha,
                    1e-9 * std::abs(expected.energy_ha));
        for (int i = 0; i < n; ++i)
            for (int a = 0; a < 3; ++a)
                EXPECT_NEAR(actual.forces_ha_bohr[i][a],
                            expected.forces_ha_bohr[i][a],
                            1e-9 * std::abs(expected.forces_ha_bohr[i][a]));
        for (int a = 0; a < 6; ++a)
            EXPECT_NEAR(actual.virial_ha[a], expected.virial_ha[a],
                        1e-9 * std::abs(expected.virial_ha[a]));
    }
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

TEST(PeriodicD2, RetrieveRejectsNonfinitePairAmongFiniteTiles) {
    cpu::Frame frame(2);
    frame.box = cpu::Box::orthorhombic(5, 6, 7);
    frame.span(kAtom_atomic_number)[0] = 1;
    frame.span(kAtom_atomic_number)[1] = 8;
    frame.span(kAtom_x)[1] = 1;
    // Finite inputs overflow the O-O coefficient on a self image.
    const pw::D2 model{1, 14, {{1, {5, 1.9}}, {8, {1e200, 2.5}}}};
    PeriodicD2 term(frame, model, nullptr);
    EXPECT_THROW(term.retrieve(), std::runtime_error);
}

TEST(PeriodicD2, RetrieveIncludesTranslatedCutoffPairsOnlyThroughBoundary) {
    atv_test::check_d2_cutoff([](const auto& frame, const auto& model) {
        return PeriodicD2(frame, model, nullptr).retrieve().energy_ha;
    });
}
