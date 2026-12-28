/// @file tests/cuda/planewave/internal/test_periodic_dispersion.cu
/// @brief Unit tests of device periodic dispersion (cuda/planewave/internal/
///        periodic_dispersion.cuh) against the host `periodic_d3` and
///        `periodic_d2`. Suite `PeriodicDispersion` (class
///        `cuda::pw::internal::PeriodicDispersion`).
#include <gtest/gtest.h>

#include <span>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/system_scalars.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/planewave/internal/periodic_d2.h"
#include "atomiverse/cpu/planewave/internal/periodic_d3.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/planewave/internal/periodic_dispersion.cuh"

using namespace ATV;
using ATV::cuda::pw::internal::PeriodicDispersion;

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

/// Compare a staged device result with a host term.
void expect_matches(std::span<const double> actual,
                    const cpu::pw::internal::DispersionTerm& reference,
                    int count) {
    ASSERT_EQ(actual.size(), 7u + 3 * count);
    EXPECT_NEAR(actual[0], reference.energy_ha, 1e-12);
    for (int lane = 0; lane < 6; ++lane)
        EXPECT_NEAR(actual[1 + lane], reference.virial_ha[lane], 1e-12);
    for (int atom = 0; atom < count; ++atom)
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_NEAR(actual[7 + 3 * atom + axis],
                        reference.forces_ha_bohr[atom][axis], 1e-12);
}
} // namespace

TEST(PeriodicDispersion, WaitMatchesHostForWrappedSkewCellsAndSelfImages) {
    PeriodicDispersion device; // one evaluator across cell shapes: buffers grow
    // Distinct short-grid extents in the second cell exercise every stride.
    for (const auto& frame :
         {skew_water(5.4, 5.2, 5.1), skew_water(5.8, 4.6, 3.4)})
        for (auto damping : {pw::D3Damping::zero, pw::D3Damping::bj})
            for (bool atm : {false, true}) {
                const pw::D3 model{damping, atm};
                const auto reference =
                    cpu::pw::internal::periodic_d3(frame, model);
                device.enqueue(frame, model, nullptr);
                expect_matches(device.wait(), reference, 3);
            }
}

TEST(PeriodicDispersion, WaitMatchesHostD2ForSkewCellsAndSelfImages) {
    PeriodicDispersion device; // D3 buffers, then D2 ones, in one evaluator
    device.enqueue(skew_water(5.4, 5.2, 5.1), pw::D3{pw::D3Damping::bj, true},
                   nullptr);
    device.wait();
    cpu::Frame lone(1);
    lone.box = cpu::Box::cubic(3.);
    lone.span(kAtom_atomic_number)[0] = 8;
    // Tabulated H/O, and replaced ones with a short and a long cutoff.
    const pw::D2 models[] = {{pw::kD2PbeScale, pw::kD2DefaultCutoffBohr, {}},
                             {0.82, 9.4, {{1, {6, 2.1}}, {8, {48, 2.7}}}},
                             {0.82, 22.7, {{1, {0, 2.1}}, {8, {48, 2.7}}}}};
    for (const auto& frame :
         {skew_water(5.4, 5.2, 5.1), skew_water(5.8, 4.6, 3.4), lone})
        for (const auto& model : models) {
            device.enqueue(frame, model, nullptr);
            expect_matches(device.wait(),
                           cpu::pw::internal::periodic_d2(frame, model),
                           frame.nlocal());
        }
}

TEST(PeriodicDispersion, WaitRejectsCoincidentSites) {
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(6.);
    for (int atom = 0; atom < 2; ++atom) {
        frame.span(kAtom_atomic_number)[atom] = 1;
        frame.span(kAtom_x)[atom] = .75;
        frame.span(kAtom_y)[atom] = 1.;
        frame.span(kAtom_z)[atom] = 2.;
    }
    PeriodicDispersion device;
    device.enqueue(frame, pw::D3{pw::D3Damping::bj, false}, nullptr);
    EXPECT_THROW(device.wait(), std::invalid_argument);
    device.enqueue(frame, pw::D2{pw::kD2PbeScale, 20, {}}, nullptr);
    EXPECT_THROW(device.wait(), std::invalid_argument);
}

TEST(PeriodicDispersion, EnqueueRejectsUnsupportedElementOrNoModel) {
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(5.);
    frame.span(kAtom_atomic_number)[0] = 2; // no D3 references
    PeriodicDispersion device;
    EXPECT_THROW(
        device.enqueue(frame, pw::D3{pw::D3Damping::bj, true}, nullptr),
        std::invalid_argument);
    frame.span(kAtom_atomic_number)[0] = 87; // beyond the D2 table
    EXPECT_THROW(
        device.enqueue(frame, pw::D2{pw::kD2PbeScale, 20, {}}, nullptr),
        std::invalid_argument);
    EXPECT_THROW(device.enqueue(frame, std::monostate{}, nullptr),
                 std::logic_error);
}

TEST(PeriodicDispersion, PublishAddsOnlyTheRequestedObservables) {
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
        PeriodicDispersion device;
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
