/// @file tests/cuda/planewave/internal/test_periodic_d3.cu
/// @brief Unit tests of device periodic D3 (cuda/planewave/internal/
///        periodic_d3.cuh) against the host `periodic_d3`. Suite
///        `PeriodicD3` (class `cuda::pw::internal::PeriodicD3`).
#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/system_scalars.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/planewave/internal/periodic_d3.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/planewave/internal/periodic_d3.cuh"

using namespace ATV;
using ATV::cuda::pw::internal::PeriodicD3;

namespace {
cpu::Frame skew_water(double xx, double yy, double zz) {
    cpu::Frame frame(3);
    Mat3 cell{};
    cell(0, 0) = xx;
    cell(1, 1) = yy;
    cell(2, 2) = zz;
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
    return frame;
}
} // namespace

TEST(PeriodicD3, WaitMatchesHostForWrappedSkewCellsAndSelfImages) {
    PeriodicD3 device; // one evaluator across cell shapes: buffers grow
    // Distinct short-grid extents in the second cell exercise every stride.
    for (const auto& frame :
         {skew_water(5.4, 5.2, 5.1), skew_water(5.8, 4.6, 3.4)})
        for (auto damping : {pw::D3Damping::zero, pw::D3Damping::bj})
            for (bool atm : {false, true}) {
                const pw::D3 model{damping, atm};
                const auto reference =
                    cpu::pw::internal::periodic_d3(frame, model);
                device.enqueue(frame, model, nullptr);
                const auto actual = device.wait();
                ASSERT_EQ(actual.size(), 16u);
                EXPECT_NEAR(actual[0], reference.energy_ha, 1e-12);
                for (int lane = 0; lane < 6; ++lane)
                    EXPECT_NEAR(actual[1 + lane], reference.virial_ha[lane],
                                1e-12);
                for (int atom = 0; atom < 3; ++atom)
                    for (int axis = 0; axis < 3; ++axis)
                        EXPECT_NEAR(actual[7 + 3 * atom + axis],
                                    reference.forces_ha_bohr[atom][axis],
                                    1e-12);
            }
}

TEST(PeriodicD3, WaitRejectsCoincidentSites) {
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(6.);
    for (int atom = 0; atom < 2; ++atom) {
        frame.span(kAtom_atomic_number)[atom] = 1;
        frame.span(kAtom_x)[atom] = .75;
        frame.span(kAtom_y)[atom] = 1.;
        frame.span(kAtom_z)[atom] = 2.;
    }
    PeriodicD3 device;
    device.enqueue(frame, {pw::D3Damping::bj, false}, nullptr);
    EXPECT_THROW(device.wait(), std::invalid_argument);
}

TEST(PeriodicD3, EnqueueRejectsElementWithoutReferences) {
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(5.);
    frame.span(kAtom_atomic_number)[0] = 2;
    PeriodicD3 device;
    EXPECT_THROW(device.enqueue(frame, {pw::D3Damping::bj, true}, nullptr),
                 std::invalid_argument);
}

TEST(PeriodicD3, PublishAddsOnlyTheRequestedObservables) {
    cpu::Frame frame = skew_water(5.4, 5.2, 5.1);
    const pw::D3 model{pw::D3Damping::bj, true};
    const auto reference = cpu::pw::internal::periodic_d3(frame, model);
    for (int mask = 0; mask < 8; ++mask) {
        const bool forces = mask & 1, stress = mask & 2, energy = mask & 4;
        cpu::Frame host = frame;
        for (int atom = 0; atom < 3; ++atom) {
            host.span(kAtom_tag)[atom] = atom + 1; // unique upload tags
            host.span(kAtom_fx)[atom] = 0;
            host.span(kAtom_fy)[atom] = 0;
            host.span(kAtom_fz)[atom] = 0;
        }
        cuda::Frame target = cpu::to_cuda(host);
        ASSERT_NE(target.scalars, nullptr);
        ASSERT_EQ(cudaMemset(target.scalars, 0, sizeof(SystemScalars)),
                  cudaSuccess);
        PeriodicD3 device;
        device.enqueue(frame, model, nullptr);
        device.publish(target, forces, stress, energy);
        device.wait();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        SystemScalars scalars;
        ASSERT_EQ(cudaMemcpy(&scalars, target.scalars, sizeof(scalars),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        cuda::to_cpu(target, host);
        EXPECT_NEAR(scalars.energy,
                    energy ? reference.energy_ha * units::kHartreeInEv : 0,
                    1e-10);
        for (int lane = 0; lane < 6; ++lane)
            EXPECT_NEAR(scalars.stress[lane],
                        stress ? reference.virial_ha[lane] * units::kHartreeInEv
                               : 0,
                        1e-10);
        for (int atom = 0; atom < 3; ++atom)
            EXPECT_NEAR(host.span(kAtom_fx)[atom],
                        forces ? reference.forces_ha_bohr[atom][0]
                                     * units::kHartreePerBohrInEvPerAngstrom
                               : 0,
                        1e-6);
        cuda::destroy(target);
    }
}
