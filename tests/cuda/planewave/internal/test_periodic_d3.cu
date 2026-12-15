#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/planewave/internal/periodic_d3.h"
#include "atomiverse/cuda/planewave/internal/periodic_d3.cuh"
#include <gtest/gtest.h>

using namespace ATV;
using ATV::cuda::pw::internal::PeriodicD3;

TEST(PeriodicD3, RetrieveMatchesCpuForWrappedSkewCellAndSelfImages) {
    cpu::Frame frame(3);
    Mat3 cell{};
    cell(0, 0) = 5.4;
    cell(1, 1) = 5.2;
    cell(2, 2) = 5.1;
    cell(0, 1) = .31;
    cell(0, 2) = .23;
    cell(1, 2) = .18;
    frame.box.set_cell(cell);
    const double positions[3][3] = {
        {7.95, 1.57, 1.67}, {1.43, 1.20, 1.29}, {1.09, 2.04, 1.75}};
    for (int atom = 0; atom < 3; ++atom) {
        frame.span(kAtom_atomic_number)[atom] = atom == 1 ? 8 : 1;
        frame.span(kAtom_x)[atom] = positions[atom][0];
        frame.span(kAtom_y)[atom] = positions[atom][1];
        frame.span(kAtom_z)[atom] = positions[atom][2];
    }
    for (bool anisotropic : {false, true}) {
        if (anisotropic) {
            // Distinct short-grid extents exercise all translation strides.
            cell(0, 0) = 5.8;
            cell(1, 1) = 4.6;
            cell(2, 2) = 3.4;
            frame.box.set_cell(cell);
        }
        for (auto damping : {pw::D3Damping::zero, pw::D3Damping::bj})
            for (bool atm : {false, true}) {
                cpu::pw::internal::PeriodicD3 reference(frame, damping, atm);
                PeriodicD3 device(frame, damping, atm, nullptr);
                const auto actual = device.retrieve(true, true);
                EXPECT_NEAR(actual[0], reference.energy_ha, 1e-12);
                for (int lane = 0; lane < 6; ++lane)
                    EXPECT_NEAR(actual[1 + lane], reference.virial_ha[lane], 1e-12);
                for (int atom = 0; atom < 3; ++atom)
                    for (int axis = 0; axis < 3; ++axis)
                        EXPECT_NEAR(actual[7 + 3 * atom + axis],
                                    reference.forces_ha_bohr[atom][axis], 1e-12);
            }
    }
}

TEST(PeriodicD3, RetrieveRejectsCoincidentSitesInShortGrid) {
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(6.);
    for (int atom = 0; atom < 2; ++atom) {
        frame.span(kAtom_atomic_number)[atom] = 1;
        frame.span(kAtom_x)[atom] = .75;
        frame.span(kAtom_y)[atom] = 1.;
        frame.span(kAtom_z)[atom] = 2.;
    }
    PeriodicD3 device(frame, pw::D3Damping::bj, false, nullptr);
    EXPECT_THROW(device.retrieve(true, true), std::invalid_argument);
}
