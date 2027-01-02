#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#include "cpu/semiempirical/gfn1_bond_orders_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"

namespace
{
using ATV::cuda::semiempirical::GFN1;
namespace qm = atv_test::semiempirical;

void compare_orders(ATV::cpu::Frame& frame, GFN1& method, bool forces)
{
    ATV::cpu::semiempirical::GFN1 cpu(method.charge(), method.multiplicity(), method.electronic_temperature());
    // Orders respond to first order in the density error.
    cpu.set_convergence(1e-11);
    method.set_convergence(cpu.tol());
    cpu.calc_energy(frame);
    if (forces)
    {
        method.calc_forces(frame);
    }
    else
    {
        method.calc_energy(frame);
    }
    const auto reference = cpu.last_bond_orders();
    const auto orders = method.last_bond_orders();
    const auto n = static_cast<std::size_t>(frame.nlocal());
    ASSERT_EQ(orders.size(), n * n);
    ASSERT_EQ(reference.size(), orders.size());
    for (std::size_t i = 0; i < n; ++i)
    {
        EXPECT_EQ(orders[i * n + i], 0.);
        for (std::size_t j = 0; j < n; ++j)
        {
            const auto k = i * n + j;
            EXPECT_EQ(orders[k], orders[j * n + i]);
            EXPECT_NEAR(orders[k], reference[k], std::max(1e-10, 1e-9 * std::abs(reference[k]))) << i << ", " << j;
        }
    }
}

TEST(GFN1, LastBondOrdersClearsOnRejectedEvaluateFrame)
{
    GFN1 method;
    ATV::cuda::Evaluate driver;
    driver.set_units("metal");
    driver.set_neighbor(ATV::cuda::NeighborList{2., 0.3});
    driver.set_evaluator_ref(method);
    driver.build();
    auto frame = qm::make_water();
    ATV::units::annotate(frame, "metal");
    auto wrong_units = ATV::units::convert(frame, "real");
    auto unsupported = frame;
    unsupported.span(ATV::kAtom_atomic_number)[0] = 12;
    for (auto* invalid : {&wrong_units, &unsupported})
    {
        driver.run(frame);
        ASSERT_EQ(method.last_bond_orders().size(), 9U);
        EXPECT_THROW(driver.run(*invalid), std::invalid_argument);
        EXPECT_TRUE(method.last_bond_orders().empty());
    }
    driver.run(frame);
    EXPECT_EQ(method.last_bond_orders().size(), 9U);
}

TEST(GFN1, LastBondOrdersMatchesCpuAcrossCharges)
{
    auto benzene = qm::gfn1_benzene();
    auto water = qm::make_water();
    // 216 orbitals exercise the thermal response. Benzene and water use
    // direct solves. Next-nearest H-H orders test the absolute floor.
    ATV::cpu::Frame chain(108);
    chain.box = ATV::cpu::Box::cubic(200.);
    for (int i = 0; i < chain.nlocal(); ++i)
    {
        chain.span(ATV::kAtom_tag)[i] = i + 1;
        chain.span(ATV::kAtom_atomic_number)[i] = 1;
        chain.span(ATV::kAtom_mass)[i] = 1.008;
        chain.span(ATV::kAtom_x)[i] = chain.span(ATV::kAtom_y)[i] = 0.;
        chain.span(ATV::kAtom_z)[i] = i * 1.1;
    }
    for (int charge : {-2, 0, 2})
    {
        SCOPED_TRACE(charge);
        GFN1 method(charge, 1, 300);
        compare_orders(benzene, method, false);
    }
    GFN1 hot(0, 1, 10000);
    for (const double length : {0.90, 0.96, 1.05})
    {
        SCOPED_TRACE(length);
        water.span(ATV::kAtom_x)[1] = length;
        compare_orders(water, hot, true);
    }
    GFN1 method(0, 1, 300);
    compare_orders(chain, method, false);
}

TEST(GFN1, LastBondOrdersMatchesAllBenzeneSeparations)
{
    auto frame = qm::gfn1_benzene();
    GFN1 method(0, 1, 300);
    ASSERT_NO_FATAL_FAILURE(compare_orders(frame, method, false));
    for (int i = 0; i < 12; ++i)
    {
        for (int j = 0; j < 12; ++j)
            EXPECT_NEAR(method.last_bond_orders()[i * 12 + j], qm::benzene_order(i, j), 1e-5);
    }
}

TEST(GFN1, LastBondOrdersIncludesTheSpinDensity)
{
    // Triplet oxygen has two unpaired electrons at both fillings.
    auto frame = qm::make_h2(1.21);
    frame.span(ATV::kAtom_atomic_number)[0] = frame.span(ATV::kAtom_atomic_number)[1] = 8;
    for (const double kelvin : {0., 10000.})
    {
        SCOPED_TRACE(kelvin);
        GFN1 method(0, 3, kelvin);
        compare_orders(frame, method, true);
    }
}

TEST(GFN1, LastBondOrdersUsesThermalDensityAfterGradient)
{
    auto frame = qm::make_water();
    GFN1 method(0, 1, 10000);
    ASSERT_NO_FATAL_FAILURE(compare_orders(frame, method, true));
    qm::check_thermal_water_orders(method.last_bond_orders());
    frame.span(ATV::kAtom_atomic_number)[0] = 12;
    EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
    EXPECT_TRUE(method.last_bond_orders().empty());
}

TEST(GFN1, LastBondOrdersUsesFullThermalSolveAfterResponseSteps)
{
    // 224 orbitals reach the large-matrix solver. Use a tighter shell
    // tolerance than the 1e-10 absolute bond-order floor for both backends.
    const auto water = qm::make_water();
    ATV::cpu::Frame frame(84);
    frame.box = ATV::cpu::Box::cubic(150.);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(ATV::kAtom_tag)[i] = i + 1;
        frame.span(ATV::kAtom_atomic_number)[i] = water.span(ATV::kAtom_atomic_number)[i % 3];
        frame.span(ATV::kAtom_mass)[i] = water.span(ATV::kAtom_mass)[i % 3];
        frame.span(ATV::kAtom_x)[i] = water.span(ATV::kAtom_x)[i % 3];
        frame.span(ATV::kAtom_y)[i] = water.span(ATV::kAtom_y)[i % 3];
        const int molecule = i / 3;
        frame.span(ATV::kAtom_z)[i] = 4. * molecule;
    }
    GFN1 method(0, 1, 10000);
    ASSERT_NO_FATAL_FAILURE(compare_orders(frame, method, true));
    EXPECT_LE(method.last_scc_residual(), method.tol());
    EXPECT_NEAR(method.last_electron_count(), 224., 1e-9);
    method.set_max_iter(3);
    EXPECT_THROW(method.calc_energy(frame), std::runtime_error);
    EXPECT_TRUE(method.last_bond_orders().empty());
}
} // namespace
