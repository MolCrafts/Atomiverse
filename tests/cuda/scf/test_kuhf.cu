#include "atomiverse/cpu/scf/kuhf.h"
#include "atomiverse/cuda/driver/criterion.cuh"
#include "atomiverse/cuda/scf/kuhf.cuh"
#include <gtest/gtest.h>

using namespace ATV;

TEST(KUHF, ConstructorMatchesCpuSpinAndMeshControls)
{
    cpu::scf::KUHF host{cpu::scf::BasisSet::STO3G, 3, 1, 0, 1e-12, 17};
    cuda::scf::KUHF device{host.basis(), host.n_alpha(), host.n_beta(), host.charge(), host.tol(), host.max_iter()};
    EXPECT_EQ(device.k_points(), host.k_points());
    EXPECT_EQ(device.n_alpha(), host.n_alpha());
    EXPECT_EQ(device.n_beta(), host.n_beta());
    EXPECT_EQ(device.max_iter(), host.max_iter());
    EXPECT_EQ(device.tol(), host.tol());
}

TEST(KUHF, SetKPointsRefusesAFoldedMesh)
{
    cuda::scf::KUHF device{cpu::scf::BasisSet::STO3G, 1, 1};
    const ATV::electronic::MonkhorstPack mesh{{2, 1, 1}, true, false};
    device.set_k_points(mesh);
    EXPECT_THROW(device.set_k_points({.mesh = {3, 1, 1}}), std::invalid_argument);
    EXPECT_EQ(device.k_points(), mesh);
}

TEST(KUHF, ForcesRejectsUnsupportedGradient)
{
    cuda::scf::KUHF device{cpu::scf::BasisSet::STO3G, 1, 1};
    cpu::Frame frame(2);
    EXPECT_THROW(device.calc_forces(frame), std::runtime_error);
}

TEST(KUHF, RunRejectsInvalidMeshPopulationBeforeWriteback)
{
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 1;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    frame.box = cpu::Box::cubic(2.0);
    frame.meta.get(kEnergy) = 11;
    frame.meta.get(kEnergyElectronic) = 12;
    cuda::scf::KUHF device{cpu::scf::BasisSet::STO3G, 1, 0};
    device.set_k_points({.mesh = {2, 1, 1}, .time_reversal = false});
    EXPECT_THROW(device.calc_energy(frame), std::runtime_error);
    EXPECT_EQ(frame.meta.get(kEnergy), 11);
    EXPECT_EQ(frame.meta.get(kEnergyElectronic), 12);
    EXPECT_EQ(device.iterations(), 0);
}

TEST(KUHF, RunRejectsInvalidDevicePoliciesBeforeAssembly)
{
    cpu::Frame frame(1);
    cuda::ForceConverged extra;
    cuda::scf::KUHF policies{cpu::scf::BasisSet::STO3G, 1, 0};
    policies.add_criterion_ref(extra);
    EXPECT_THROW(policies.calc_energy(frame), std::invalid_argument);

    cuda::scf::KUHF stages{cpu::scf::BasisSet::STO3G, 1, 0};
    stages.on(ATV::scf::Phase::check).add_ref(extra);
    try
    {
        stages.calc_energy(frame);
        FAIL() << "accepted a host-only stage";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_NE(std::string(error.what()).find(extra.name()), std::string::npos);
    }
}
