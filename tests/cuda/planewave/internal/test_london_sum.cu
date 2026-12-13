#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/planewave/internal/london_sum.h"
#include "atomiverse/cpu/planewave/qe_units.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/planewave/internal/london_sum.cuh"
#include <gtest/gtest.h>

using namespace ATV;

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
