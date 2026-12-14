#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/planewave/internal/london_sum.h"
#include "atomiverse/cpu/planewave/qe_units.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/planewave/internal/london_sum.cuh"
#include <gtest/gtest.h>

using namespace ATV;

TEST(LondonSum, PublishAddsCpuSiCTermsToDeviceFrame) {
    cpu::Frame frame(2);
    Mat3 cell{};
    const std::array lattice{Vec3{0.03, 2.17, 2.19}, Vec3{2.21, 0.01, 2.16},
                             Vec3{2.18, 2.20, -0.02}};
    for (int column = 0; column < 3; ++column)
        for (int row = 0; row < 3; ++row)
            cell(row, column) = lattice[column][row];
    frame.box.set_cell(cell);
    constexpr double bohr = cpu::pw::qe_units::angstrom_to_bohr;
    const std::array positions{Vec3{0, 0, 0}, Vec3{1.173, 1.037, 1.129} * bohr};
    const std::array<std::size_t, 2> species{0, 1};
    for (int atom = 0; atom < 2; ++atom) {
        frame.span(kAtom_atomic_number)[atom] = atom == 0 ? 14 : 6;
        frame.span(kAtom_mass)[atom] = atom == 0 ? 28.0855 : 12.011;
        frame.span(kAtom_x)[atom] = positions[atom][0] / bohr;
        frame.span(kAtom_y)[atom] = positions[atom][1] / bohr;
        frame.span(kAtom_z)[atom] = positions[atom][2] / bohr;
    }
    frame.meta.get(kEnergy) = -1;
    frame.meta.get(kStress)[3] = 0.25;
    const electronic::LondonD2 model(0.82, 17.3, {{120, 3.1}, {32, 2.6}});
    const cpu::pw::internal::LondonSum reference(model, cell * bohr, positions, species);
    auto device = cpu::to_cuda(frame);
    cuda::pw::internal::LondonSum sum(model, cell * bohr, species, device, nullptr);
    sum.publish(device, true, true, true);
    cuda::to_cpu(device, frame);
    cuda::destroy(device);
    EXPECT_NEAR(frame.meta.get(kEnergy),
                -1 + reference.energy_ha * 2 * cpu::pw::qe_units::rydberg_to_ev, 1e-12);
    for (int lane = 0; lane < 6; ++lane)
        EXPECT_NEAR(frame.meta.get(kStress)[lane], (lane == 3 ? 0.25 : 0.) +
                        reference.virial_ha[lane] * units::kHartreeInEv, 1e-12);
    const std::array forces{frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)};
    for (int atom = 0; atom < 2; ++atom)
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_NEAR(forces[axis][atom], reference.forces_au[atom][axis] *
                            units::kHartreePerBohrInEvPerAngstrom, cuda::kForceFixedResolution + 1e-12);
}

TEST(LondonSum, RetrieveMatchesCpuOnWrappedSkewCellAndSelfImages) {
    cpu::Frame frame(3);
    Mat3 cell = Mat3::identity() * 5;
    cell(0, 1) = 1.25;
    cell(1, 2) = -0.5;
    frame.box.set_cell(cell);
    constexpr double bohr = cpu::pw::qe_units::angstrom_to_bohr;
    std::array positions{Vec3{-4.75, 1, 0}, Vec3{2, 2.5, 1}, Vec3{4.5, 2, 3}};
    const std::array<std::size_t, 3> species{1, 0, 1};
    for (int atom = 0; atom < 3; ++atom) {
        frame.span(kAtom_atomic_number)[atom] = species[atom] ? 1 : 8;
        frame.span(kAtom_mass)[atom] = species[atom] ? 1 : 16;
        frame.span(kAtom_x)[atom] = positions[atom][0];
        frame.span(kAtom_y)[atom] = positions[atom][1];
        frame.span(kAtom_z)[atom] = positions[atom][2];
        positions[atom] = positions[atom] * bohr;
    }
    auto device = cpu::to_cuda(frame);
    for (double hydrogen : {6., 0.}) {
        const electronic::LondonD2 model(0.82, 33.3, {{48, 2.7}, {hydrogen, 2.1}});
        const cpu::pw::internal::LondonSum reference(model, cell * bohr, positions, species);
        cuda::pw::internal::LondonSum sum(model, cell * bohr, species, device, nullptr);
        const auto* terms = sum.retrieve(true);
        EXPECT_NEAR(terms->energy_ha, reference.energy_ha, 1e-13);
        for (int lane = 0; lane < 6; ++lane)
            EXPECT_NEAR(terms->virial_ha[lane], reference.virial_ha[lane], 1e-13);
        for (int atom = 0; atom < 3; ++atom)
            for (int axis = 0; axis < 3; ++axis)
                EXPECT_NEAR(terms[atom].force_au[axis], reference.forces_au[atom][axis], 1e-13);
    }
    cuda::destroy(device);
}
