#include "atomiverse/cuda/scf/dftd4.cuh"
#include <cmath>
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
class D4 : public ::testing::Test
{
  public:
    cpu::Frame frame{5};
    cpu::scf::D4 cpu_method;
    ATV::cuda::scf::D4 gpu;
    static cpu::scf::internal::D4Parameters* parameters(cpu::scf::internal::D4Parameters& method) { return &method; }
    void set_both(double charge, double s9)
    {
        for (auto* method : {parameters(cpu_method), parameters(gpu)})
        {
            method->set_charge(charge);
            method->set_three_body(s9);
        }
    }
    void SetUp() override
    {
        int numbers[] = {35, 17, 6, 8, 1};
        for (int i = 0; i < 5; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = numbers[i];
            frame.span(kAtom_x)[i] = 1.3 * i;
            frame.span(kAtom_y)[i] = 0.7 * (i % 3);
            frame.span(kAtom_z)[i] = 0.3 * (i % 2);
        }
        frame.box = cpu::Box::cubic(30);
    }
};

TEST_F(D4, EnergyMatchesChargedAndNeutralCpu)
{
    for (int j = 0; j < 4; ++j)
    {
        const int damping = j / 2;
        set_both(j % 2, damping);
        frame.span(kAtom_x)[2] += 0.01;
        double ref = cpu_method.calc_energy(frame);
        EXPECT_NEAR(gpu.calc_energy(frame), ref, 1e-9 * std::abs(ref));
    }
}

TEST_F(D4, ForcesMatchCpuAfterChangingSpeciesAndDamping)
{
    for (int j = 0; j < 4; ++j)
    {
        const int damping = j / 2;
        set_both(1, damping);
        frame.span(kAtom_atomic_number)[2] = 6 + j % 2;
        for (cpu::scf::internal::D4Parameters* method : {parameters(cpu_method), parameters(gpu)})
            method->set_reference_weighting(3 + 0.1 * j, method->gc(), method->wf());
        auto ref = cpu_method.calc_forces(frame);
        auto got = gpu.calc_forces(frame);
        ASSERT_EQ(got.size(), ref.size());
        for (size_t i = 0; i < ref.size(); ++i)
        {
            for (int k = 0; k < 3; ++k)
                EXPECT_NEAR(got[i][k], ref[i][k], 1e-9 * std::abs(ref[i][k]));
        }
    }
}

TEST_F(D4, EnergyIncludesTrianglesAcrossScanBlocks)
{
    // Permute a sparse chain so forward neighbours cross the 128-lane tile.
    cpu::Frame chain(137);
    for (int i = 0; i < 137; ++i)
    {
        int j = (i * 67) % 137;
        chain.span(kAtom_atomic_number)[i] = 6 + j % 3;
        chain.span(kAtom_x)[i] = 3.2 * j;
        chain.span(kAtom_y)[i] = j % 2;
    }
    chain.box = cpu::Box::cubic(500);
    set_both(0, 1);
    double ref = cpu_method.calc_energy(chain);
    EXPECT_NEAR(gpu.calc_energy(chain), ref, 1e-9 * std::abs(ref));
}

TEST_F(D4, ForcesKeepAMoleculeAcrossTheCellFaceWhole)
{
    frame.span(kAtom_x)[0] = -0.5;
    const auto ref = gpu.calc_forces(frame);
    const double energy = gpu.calc_energy(frame);
    frame.span(kAtom_x)[0] = 29.5;
    frame.span(kAtom_image)(0, 0) = -1;
    EXPECT_NEAR(gpu.calc_energy(frame), energy, 1e-12 * std::abs(energy));
    const auto got = gpu.calc_forces(frame);
    for (size_t i = 0; i < ref.size(); ++i)
    {
        for (int k = 0; k < 3; ++k)
            EXPECT_NEAR(got[i][k], ref[i][k], 1e-12);
    }
}

TEST_F(D4, EnergyRejectsMissingReference)
{
    frame.span(kAtom_atomic_number)[1] = 95;
    EXPECT_THROW(gpu.calc_energy(frame), std::runtime_error);
}

TEST_F(D4, ForcesRejectInvalidSolve)
{
    for (int k = 0; k < 2; ++k)
    {
        frame.span(kAtom_x)[k] = 0;
        frame.span(kAtom_y)[k] = 0;
        frame.span(kAtom_z)[k] = 0;
    }
    EXPECT_THROW(gpu.calc_forces(frame), std::runtime_error);
}
} // namespace
