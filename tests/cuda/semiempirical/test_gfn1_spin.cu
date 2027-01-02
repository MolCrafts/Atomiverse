#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace ATV;
using ATV::cuda::semiempirical::GFN1;
namespace qm = atv_test::semiempirical;

TEST(GFN1, ConstructorChecksMultiplicity)
{
    EXPECT_EQ(GFN1(0, 3).multiplicity(), 3);
    EXPECT_THROW(GFN1(0, 0), std::invalid_argument);
    const GFN1 ion(1, 1, 300);
    EXPECT_EQ(ion.charge(), 1);
    EXPECT_EQ(ion.multiplicity(), 1);
    EXPECT_EQ(ion.electronic_temperature(), 300);
}

TEST(GFN1, ConstructorRejectsInvalidElectronicTemperature)
{
    EXPECT_THROW(GFN1(0, 1, -1), std::invalid_argument);
    EXPECT_THROW(GFN1(0, 1, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
    EXPECT_THROW(GFN1(0, 1, std::numeric_limits<double>::infinity()), std::invalid_argument);
}
TEST(GFN1, CalcForcesRejectsIncompatibleMultiplicity)
{
    auto frame = qm::make_h2();
    EXPECT_THROW(GFN1(0, 2).calc_forces(frame), std::invalid_argument);
    EXPECT_THROW(GFN1(0, 5).calc_forces(frame), std::invalid_argument);
    // Seven electrons leave only one hole in four spatial orbitals.
    EXPECT_THROW(GFN1(-5, 4).calc_forces(frame), std::invalid_argument);
}

void parity(double actual, double expected)
{
    EXPECT_NEAR(actual, expected, std::max(1e-10, 1e-9 * std::abs(expected)));
}

// xtb 6.8.0 --gfn 1 --uhf (multiplicity - 1) --etemp T --acc 0.0001
// --iterations 500 --norestart --grad --json. Energies in Eh and gradients
// in Eh/Bohr. S/kB from Fermi filling the JSON spectrum separately at fixed
// spin counts, checked against the reported spin sum to 5e-9 electrons.
void check_radical(cpu::Frame& frame, int multiplicity, double kelvin, double energy, double entropy,
                   std::span<const double> occ, std::span<const double> charges, std::span<const double> gradient)
{
    SCOPED_TRACE(kelvin);
    cpu::Frame reference(frame);
    cpu::semiempirical::GFN1 host(0, multiplicity, kelvin);
    host.set_convergence(1e-11);
    host.calc_forces(reference);
    GFN1 device(0, multiplicity, kelvin);
    device.set_convergence(1e-11);
    device.calc_forces(frame);
    EXPECT_NEAR(device.last_energy(), energy * units::kHartreeInEv, 1e-4);
    EXPECT_NEAR(device.last_entropy(), entropy, 1e-4);
    parity(device.last_energy(), host.last_energy());
    parity(device.last_internal_energy(), host.last_internal_energy());
    parity(device.last_entropy(), host.last_entropy());
    parity(device.last_electron_count(), host.last_electron_count());
    ASSERT_EQ(device.last_occupations().size(), occ.size());
    ASSERT_EQ(host.last_occupations().size(), occ.size());
    for (std::size_t j = 0; j < occ.size(); ++j)
    {
        SCOPED_TRACE(j);
        EXPECT_NEAR(device.last_occupations()[j], occ[j], 1e-4);
        parity(device.last_occupations()[j], host.last_occupations()[j]);
    }
    ASSERT_EQ(device.last_charges().size(), charges.size());
    ASSERT_EQ(host.last_charges().size(), charges.size());
    ASSERT_EQ(gradient.size(), 3 * charges.size());
    for (std::size_t i = 0; i < charges.size(); ++i)
    {
        SCOPED_TRACE(i);
        EXPECT_NEAR(device.last_charges()[i], charges[i], 1e-4);
        parity(device.last_charges()[i], host.last_charges()[i]);
        std::size_t k = 3 * i;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            EXPECT_NEAR(frame.span(key)[i], -gradient[k] * units::kHartreePerBohrInEvPerAngstrom, 1e-3);
            parity(frame.span(key)[i], reference.span(key)[i]);
            ++k;
        }
    }
}

TEST(GFN1, CalcForcesMatchesDoubletMethyl)
{
    cpu::Frame frame(4);
    frame.box = cpu::Box::cubic(20.);
    constexpr double xyz[][3] = {{0, 0, 0}, {1.08, 0.04, 0.05}, {-0.56, 0.94, -0.07}, {-0.51, -0.91, 0.06}};
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i ? 1 : 6;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = i ? 1.008 : 12.011;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    for (double t : {0., 300.})
    {
        check_radical(frame, 2, t, -3.630640166773, 0., std::array<double, 10>{2, 2, 2, 1},
                      std::array{-0.11895535, 0.03905834, 0.03744164, 0.04245537},
                      std::array{-0.00827056808, -0.03161014974, 0.00160709468, 0.00573041699, 0.00091420364,
                                 0.00031885660, -0.00713918581, 0.01244443968, -0.00080847575, 0.00967933690,
                                 0.01825150642, -0.00111747553});
    }
    check_radical(frame, 2, 10000., -3.639388514581, 1.0356292931,
                  std::array{1.99682108, 1.95107953, 1.94591779, 1.07874471, 0.02172260, 0.00291236, 0.00280187,
                             0.00000004, 0.00000001, 0.},
                  std::array{-0.13683663, 0.04517806, 0.04408258, 0.04757599},
                  std::array{-0.00818846877, -0.03097384667, 0.00191067609, 0.00484631814, 0.00073931465, 0.00018492155,
                             -0.00667530767, 0.01151344033, -0.00084329746, 0.01001745829, 0.01872109170,
                             -0.00125230018});
}

TEST(GFN1, CalcForcesMatchesTripletOxygen)
{
    auto frame = qm::make_h2(1.21);
    frame.span(kAtom_atomic_number)[0] = frame.span(kAtom_atomic_number)[1] = 8;
    frame.span(kAtom_mass)[0] = frame.span(kAtom_mass)[1] = 15.999;
    constexpr std::array<double, 2> charges{};
    for (double t : {0., 300.})
    {
        check_radical(frame, 3, t, -9.117703916421, 0., std::array<double, 8>{2, 2, 2, 2, 2, 1, 1, 0}, charges,
                      std::array{-0.00481279261, 0., 0., 0.00481279261, 0., 0.});
    }
    check_radical(
        frame, 3, 10000., -9.122062282275, 0.6102284531,
        std::array{1.99998937, 1.99916732, 1.98783355, 1.98783355, 1.95750618, 1.03382608, 1.03382608, 0.00001787},
        charges, std::array{0.00996724030, 0., 0., -0.00996724030, 0., 0.});
}

TEST(GFN1, CalcForcesChecksTheFullThermalSpectrumOfAWaterClusterIon)
{
    // The 224-orbital water chain exercises the dense solver after Cholesky
    // orthogonalization. Remove an electron to form a doublet.
    const auto water = qm::make_water();
    cpu::Frame frame(84);
    frame.box = cpu::Box::cubic(150.);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = water.span(kAtom_atomic_number)[i % 3];
        frame.span(kAtom_mass)[i] = water.span(kAtom_mass)[i % 3];
        frame.span(kAtom_x)[i] = water.span(kAtom_x)[i % 3];
        frame.span(kAtom_y)[i] = water.span(kAtom_y)[i % 3];
        const int molecule = i / 3;
        frame.span(kAtom_z)[i] = 4. * molecule;
    }
    cpu::Frame reference(frame);
    cpu::semiempirical::GFN1 host(1, 2, 10000.);
    host.set_convergence(1e-11);
    host.calc_forces(reference);
    GFN1 device(1, 2, 10000.);
    device.set_convergence(1e-11);
    device.calc_forces(frame);
    EXPECT_LT(device.last_scc_residual(), device.tol());
    EXPECT_NEAR(device.last_electron_count(), 223., 1e-9);
    parity(device.last_energy(), host.last_energy());
    parity(device.last_entropy(), host.last_entropy());
    ASSERT_EQ(device.last_occupations().size(), host.last_occupations().size());
    for (std::size_t j = 0; j < host.last_occupations().size(); ++j)
        parity(device.last_occupations()[j], host.last_occupations()[j]);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        parity(device.last_charges()[i], host.last_charges()[i]);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            parity(frame.span(key)[i], reference.span(key)[i]);
    }
    device.set_max_iter(2);
    EXPECT_THROW(device.calc_forces(frame), std::runtime_error);
}
} // namespace
