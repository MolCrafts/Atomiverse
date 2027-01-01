/// @file tests/cpu/semiempirical/test_gfn2_thermal.cpp
/// @brief GFN2 electronic temperature, occupations and free energy.

#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN2, ConstructorChecksElectronicTemperature)
{
    EXPECT_EQ(GFN2{}.electronic_temperature(), 0.);
    for (double kelvin : {-1., std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
        EXPECT_THROW((GFN2{0, 1, DftbBoundary::cluster, 0., kelvin}), std::invalid_argument);
    EXPECT_THROW((GFN2{0, 1, DftbBoundary::lattice, 0., 300.}), std::invalid_argument);
    EXPECT_THROW((GFN2{0, 1, DftbBoundary::cluster, 1., 300.}), std::invalid_argument);
    EXPECT_THROW((GFN2{0, 3, DftbBoundary::cluster, 0., 300.}), std::invalid_argument);
}

TEST(GFN2, CalcForcesUsesThermalDensityAndFreeEnergyOnNarrowGapChain)
{
    // xtb 6.8.0 (103e542), neutral H4 singlet, XYZ [Å] below, gap 0.359 eV at 0 K.
    // --gfn 2 --grad --etemp T --acc 0.0005 --iterations 250 --norestart --parallel 1 --json
    // SCC thresholds 1e-8 e and 5e-10 Eh. Total energy [Eh] from stdout, gradient [Eh/Bohr],
    // partial charges and fractional occupation [e] from xtbout.json. Its eight decimal
    // places give S/kB to within 1e-5 from -2 sum[p ln p + (1-p) ln(1-p)], p = f/2.
    // Bond orders (1,0) (2,0) (2,1) (3,0) (3,1) (3,2) from tblite 0.8.0 at accuracy 1e-4.
    constexpr double xyz[][3] = {{0, 0, 0}, {2.15, 0, 0}, {2.90, 0.03, 0}, {5., 0.04, 0.02}};
    struct Reference
    {
        double kelvin, free_energy, entropy;
        double occupations[4], charges[4], gradient[4][3], orders[6];
    };
    constexpr Reference cases[] = {
        {0.,
         -1.788365430881,
         0.,
         {2., 2., 0., 0.},
         {-0.04112046, 0.04010698, 0.03984656, -0.03883308},
         {{-0.01304518949, 0.00003955534, 0.00000087847},
          {0.05016744655, 0.00122529367, 0.00002828597},
          {-0.05026956875, -0.00128936622, -0.00016569219},
          {0.01314731168, 0.00002451721, 0.00013652775}},
         {0.128573125356, 0.010156634080, 0.859580636794, 0.859579345642, 0.010237667945, 0.128674981239}},
        {300.,
         -1.788369122260,
         0.0308050494,
         {2., 1.99805952, 0.00194048, 0.},
         {-0.04109820, 0.04008544, 0.03982281, -0.03881005},
         {{-0.01302619542, 0.00003953296, 0.00000087653},
          {0.05013272647, 0.00122479761, 0.00002827461},
          {-0.05023540610, -0.00128877657, -0.00016549657},
          {0.01312887506, 0.00002444600, 0.00013634543}},
         {0.128346948664, 0.010140231794, 0.859670974247, 0.856075594541, 0.010223565496, 0.128471492538}},
        {10000.,
         -1.865175500660,
         2.9962880254,
         {1.94556803, 1.13813240, 0.91629955, 0.00000002},
         {-0.04639683, 0.04613207, 0.04547351, -0.04520875},
         {{-0.00302634952, 0.00002936776, 0.00000012972},
          {0.03541379158, 0.00109650991, 0.00002301038},
          {-0.03565564860, -0.00111092897, -0.00006266301},
          {0.00326820655, -0.00001494870, 0.00003952290}},
         {0.035673347304, 0.001409231627, 0.870955702846, 0.005109592345, 0.001710166957, 0.041038289869}}};
    cpu::Frame frame(4);
    frame.box = cpu::Box::cubic(20.);
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = static_cast<StorageReal>(xyz[i][0]);
        frame.span(kAtom_y)[i] = static_cast<StorageReal>(xyz[i][1]);
        frame.span(kAtom_z)[i] = static_cast<StorageReal>(xyz[i][2]);
    }
    for (const auto& ref : cases)
    {
        SCOPED_TRACE(ref.kelvin);
        GFN2 method{0, 1, DftbBoundary::cluster, 0., ref.kelvin};
        method.set_max_iter(250);
        method.calc_forces(frame);
        ASSERT_EQ(method.last_occupations().size(), 4u);
        EXPECT_NEAR(method.last_electron_count(), 4., 1e-12);
        EXPECT_NEAR(method.last_entropy(), ref.entropy, 1e-5);
        EXPECT_NEAR(method.last_energy(), ref.free_energy * units::kHartreeInEv, 1e-4);
        const double ts = ref.kelvin * 3.166808578545117e-6 * ref.entropy * units::kHartreeInEv;
        EXPECT_NEAR(method.last_internal_energy() - method.last_energy(), ts, 1e-4);
        const auto orders = method.last_bond_orders();
        ASSERT_EQ(orders.size(), 16U);
        for (int i = 0, pair = 0; i < 4; ++i)
        {
            for (int j = 0; j < i; ++j)
                EXPECT_NEAR(orders[4 * i + j], ref.orders[pair++], 1e-5) << i << ", " << j;
        }
        for (int i = 0; i < 4; ++i)
        {
            EXPECT_NEAR(method.last_occupations()[i], ref.occupations[i], 1e-5);
            EXPECT_NEAR(method.last_charges()[i], ref.charges[i], 1e-4);
            int axis = 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                const double force = -ref.gradient[i][axis++] * units::kHartreePerBohrInEvPerAngstrom;
                EXPECT_NEAR(frame.span(key)[i], force, 1e-3);
            }
        }
    }
}

TEST(GFN2, CalcEnergyRespectsChargeAndInvalidatesThermalResults)
{
    auto frame = qm::make_h2();
    GFN2 ion{-2, 1, DftbBoundary::cluster, 0., 10000.};
    ion.calc_energy(frame);
    EXPECT_EQ(ion.last_electron_count(), 4.);
    EXPECT_EQ(ion.last_entropy(), 0.);
    ion.set_electric_field({0., 0., 0.001});
    EXPECT_TRUE(ion.last_occupations().empty());
    EXPECT_TRUE(std::isnan(ion.last_internal_energy()));
}
