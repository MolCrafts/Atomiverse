#include "atomiverse/cpu/scf/kuhf.h"
#include "atomiverse/cuda/scf/kuhf.cuh"
#include <gtest/gtest.h>

using namespace ATV;

TEST(KUHF, ConstructorMatchesCpuSpinAndMeshControls) {
    cpu::scf::KUHF host{
        cpu::scf::BasisSet::STO3G, {2, 1, 1}, 3, 1, 0, 1e-12, 17};
    cuda::scf::KUHF device{host.basis,  host.k_mesh, host.n_alpha, host.n_beta,
                           host.charge, host.tol,    host.max_iter};
    EXPECT_EQ(device.k_mesh, host.k_mesh);
    EXPECT_EQ(device.n_alpha, host.n_alpha);
    EXPECT_EQ(device.n_beta, host.n_beta);
    EXPECT_EQ(device.max_iter, host.max_iter);
    EXPECT_EQ(device.tol, host.tol);
}

TEST(KUHF, ForcesRejectsUnsupportedGradient) {
    cuda::scf::KUHF device{cpu::scf::BasisSet::STO3G, {1, 1, 1}, 1, 1};
    cpu::Frame frame(2);
    EXPECT_THROW(device.forces(frame), std::runtime_error);
}

TEST(KUHF, RunRejectsInvalidMeshPopulationBeforeWriteback) {
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 1;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] =
        0;
    frame.box = cpu::Box::cubic(2.0);
    frame.meta.get(kEnergy) = 11;
    frame.meta.get(kEnergyElectronic) = 12;
    cuda::scf::KUHF device{cpu::scf::BasisSet::STO3G, {2, 1, 1}, 1, 0};
    EXPECT_THROW(device.run(frame), std::runtime_error);
    EXPECT_EQ(frame.meta.get(kEnergy), 11);
    EXPECT_EQ(frame.meta.get(kEnergyElectronic), 12);
    EXPECT_EQ(device.iterations(), 0);
}
