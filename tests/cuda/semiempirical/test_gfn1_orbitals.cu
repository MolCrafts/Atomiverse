#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "cuda/open_space_helpers.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>

namespace
{
using ATV::cuda::semiempirical::GFN1;

TEST(GFN1, ConstructorStartsColdWithoutAcceptedState)
{
    const GFN1 method;
    EXPECT_EQ(method.electronic_temperature(), 0);
    EXPECT_TRUE(method.last_orbital_energies().empty());
    EXPECT_TRUE(std::isnan(method.last_homo_lumo_gap()));
    EXPECT_TRUE(method.last_occupations().empty());
    EXPECT_EQ(method.last_electron_count(), 0);
    EXPECT_EQ(method.last_entropy(), 0);
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_EQ(method.last_scc_iterations(), 0);
}

TEST(GFN1, LastOrbitalEnergiesMatchWaterSpectrumAndIntegerFrontier)
{
    // xtb 6.8.0, neutral make_water() in angstrom, --gfn 1 --etemp T
    // --acc 0.0001 --iterations 500 --norestart --grad --json.
    // xtbout.json: orbital energies / eV and HOMO-LUMO gap / eV.
    struct Reference
    {
        double kelvin, gap;
        std::array<double, 8> levels;
    };
    constexpr Reference water[] = {
        {300,
         9.31237305,
         {-20.63884255, -16.62329414, -14.93780715, -13.61667517, -4.30430212, -1.37007988, 9.02531367, 12.55538382}},
        {10000,
         9.34284106,
         {-20.66414538, -16.64578161, -14.96753018, -13.64998271, -4.30714164, -1.37142142, 9.01363601, 12.54560730}}};
    for (const auto& ref : water)
    {
        SCOPED_TRACE(ref.kelvin);
        ATV::cpu::semiempirical::GFN1 cpu(0, 1, ref.kelvin);
        GFN1 gpu(0, 1, ref.kelvin);
        cpu.set_convergence(1e-11);
        gpu.set_convergence(cpu.tol());
        for (bool forces : {false, true})
        {
            SCOPED_TRACE(forces);
            auto frame = atv_test::semiempirical::make_water();
            auto other = frame;
            if (forces)
            {
                cpu.calc_forces(frame);
                gpu.calc_forces(other);
            }
            else
            {
                cpu.calc_energy(frame);
                gpu.calc_energy(other);
            }
            const auto levels = gpu.last_orbital_energies();
            ASSERT_EQ(levels.size(), ref.levels.size());
            ASSERT_EQ(cpu.last_orbital_energies().size(), levels.size());
            ASSERT_EQ(gpu.last_occupations().size(), levels.size());
            EXPECT_TRUE(std::ranges::is_sorted(levels));
            auto check = [](double actual, double host, double oracle) {
                EXPECT_NEAR(actual, oracle, 1e-4);
                EXPECT_NEAR(actual, host, std::max(1e-10, 1e-9 * std::abs(host)));
            };
            for (std::size_t i = 0; i < levels.size(); ++i)
                check(levels[i], cpu.last_orbital_energies()[i], ref.levels[i]);
            check(gpu.last_homo_lumo_gap(), cpu.last_homo_lumo_gap(), ref.gap);
            EXPECT_EQ(gpu.last_homo_lumo_gap(), levels[4] - levels[3]);
            if (ref.kelvin == 10000)
                EXPECT_GT(gpu.last_occupations()[4], 0.);
        }
    }
}

TEST(GFN1, LastOrbitalEnergiesUseThermalSolveAfterChargePrediction)
{
    // A 3 x 3 x 3 water cluster at 5 angstrom spacing has 216 orbitals.
    // Thermal filling changes the density relative to the integer projector.
    const auto water = atv_test::semiempirical::make_water();
    ATV::cpu::Frame frame(81);
    frame.box = ATV::cpu::Box::cubic(40.);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int atom = i % 3;
        const int molecule = i / 3;
        const int layer = molecule / 9;
        frame.span(ATV::kAtom_tag)[i] = i + 1;
        frame.span(ATV::kAtom_atomic_number)[i] = water.span(ATV::kAtom_atomic_number)[atom];
        frame.span(ATV::kAtom_mass)[i] = water.span(ATV::kAtom_mass)[atom];
        frame.span(ATV::kAtom_x)[i] = water.span(ATV::kAtom_x)[atom] + 5. * (molecule % 3);
        frame.span(ATV::kAtom_y)[i] = water.span(ATV::kAtom_y)[atom] + 5. * (molecule / 3 % 3);
        frame.span(ATV::kAtom_z)[i] = water.span(ATV::kAtom_z)[atom] + 5. * layer;
    }
    auto other = frame;
    ATV::cpu::semiempirical::GFN1 cpu(0, 1, 10000);
    GFN1 gpu(0, 1, 10000);
    cpu.set_convergence(1e-12);
    gpu.set_convergence(cpu.tol());
    cpu.calc_forces(frame);
    gpu.calc_forces(other);
    const auto levels = gpu.last_orbital_energies();
    ASSERT_EQ(levels.size(), 216);
    ASSERT_EQ(cpu.last_orbital_energies().size(), levels.size());
    ASSERT_EQ(gpu.last_occupations().size(), levels.size());
    EXPECT_GT(gpu.last_occupations()[108], 0.);
    EXPECT_LT(gpu.last_scc_residual(), gpu.tol());
    for (std::size_t i = 0; i < levels.size(); ++i)
    {
        const double expected = cpu.last_orbital_energies()[i];
        EXPECT_NEAR(levels[i], expected, std::max(1e-10, 1e-9 * std::abs(expected)));
    }
    EXPECT_NEAR(gpu.last_homo_lumo_gap(), cpu.last_homo_lumo_gap(), 1e-9 * cpu.last_homo_lumo_gap());
}

TEST(GFN1, LastHomoLumoGapNeedsBothFrontierLevels)
{
    // H2 has four spatial levels. Empty and full alpha populations have no gap.
    for (int charge : {2, -6})
    {
        GFN1 method(charge);
        auto frame = atv_test::semiempirical::make_h2();
        method.calc_energy(frame);
        EXPECT_EQ(method.last_orbital_energies().size(), 4);
        EXPECT_TRUE(std::isnan(method.last_homo_lumo_gap()));
    }
}

TEST(GFN1, LastOrbitalEnergiesClearWhenEvaluateRejectsFrameBeforeBuild)
{
    for (bool forces : {false, true})
    {
        SCOPED_TRACE(forces);
        GFN1 method;
        ATV::cuda::Evaluate evaluator(forces, false);
        evaluator.set_units("metal");
        evaluator.set_neighbor(ATV::cuda::NeighborList{2., 0.3});
        evaluator.set_evaluator_ref(method);
        auto frame = atv_test::semiempirical::make_h2();
        evaluator.run(frame);
        ASSERT_EQ(method.last_orbital_energies().size(), 4);
        ASSERT_TRUE(std::isfinite(method.last_homo_lumo_gap()));

        // Unit validation precedes component build. No SCC control changed.
        ATV::units::annotate(frame, "real");
        EXPECT_THROW(evaluator.run(frame), std::invalid_argument);
        EXPECT_TRUE(method.last_orbital_energies().empty());
        EXPECT_TRUE(std::isnan(method.last_homo_lumo_gap()));

        ATV::units::annotate(frame, "metal");
        evaluator.run(frame);
        EXPECT_EQ(method.last_orbital_energies().size(), 4);
        EXPECT_TRUE(std::isfinite(method.last_homo_lumo_gap()));
    }
}

} // namespace
