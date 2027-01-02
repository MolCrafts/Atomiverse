/// @file tests/cpu/semiempirical/test_gfn2_thermal.cpp
/// @brief GFN2 electronic temperature, occupations and free energy.

#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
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
    EXPECT_NO_THROW((GFN2{0, 1, DftbBoundary::lattice, 0., 300.}));
    EXPECT_THROW((GFN2{1, 1, DftbBoundary::lattice, 0., 300.}), std::invalid_argument);
    EXPECT_THROW((GFN2{0, 3, DftbBoundary::lattice, 0., 300.}), std::invalid_argument);
    EXPECT_THROW((GFN2{0, 1, DftbBoundary::lattice, 1., 300.}), std::invalid_argument);
    EXPECT_NO_THROW((GFN2{0, 1, DftbBoundary::cluster, 1., 300.}));
    EXPECT_NO_THROW((GFN2{0, 3, DftbBoundary::cluster, 0., 300.}));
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

TEST(GFN2, CalcForcesConservesThermalSpinPopulations)
{
    // xtb 6.8.0 (103e542), neutral H3 doublet and H4 triplet, first n positions [Å].
    // --gfn 2 --uhf n-2 --etemp T --grad --acc 0.0005 --iterations 250 --norestart --parallel 1 --json
    // SCC targets 1e-8 e and 5e-10 Eh. TOTAL ENERGY [Eh], gradient [Eh/Bohr], JSON charges [e].
    // Bisect each chemical potential on the JSON spectrum [eV] for n-1 alpha and one beta.
    // Their sum matches JSON fractional occupation. Eight decimal places in the levels
    // suffice for 1e-5 e and 1e-5 k_B in -sum[f ln f + (1-f) ln(1-f)] over both spins.
    constexpr double xyz[][3] = {{0, 0, 0}, {2.45, .18, 0}, {4.93, -.03, .1}, {7.38, .09, -.14}};
    struct Reference
    {
        int n;
        double kelvin, energy, entropy;
        double alpha[4], beta[4], charges[4], gradient[4][3];
    };
    constexpr Reference cases[] = {{3,
                                    300.,
                                    -1.223440946271,
                                    0.00051348848,
                                    {1., .99999771866, .00000228134},
                                    {.99998106655, .00001893345, 0.},
                                    {-.00679444, .01562560, -.00883116},
                                    {{-.02019335239, -.00151299815, .00000749735},
                                     {.00185109272, .00309522258, -.00075451125},
                                     {.01834225967, -.00158222443, .00074701390}}},
                                   {3,
                                    10000.,
                                    -1.305612592221,
                                    3.59362172454,
                                    {.81373861933, .68680817280, .49945320787},
                                    {.49189807663, .32702762825, .18107429512},
                                    {-.00211353, .00499456, -.00288103},
                                    {{-.00398046002, -.00029397342, .00000039047},
                                     {.00041807000, .00059714034, -.00014442098},
                                     {.00356239003, -.00030316693, .00014403051}}},
                                   {4,
                                    300.,
                                    -1.622450677270,
                                    .01395015418,
                                    {1., 1., .99992372314, .00007627686},
                                    {.99924592396, .00075407604, 0., 0.},
                                    {-.00859636, .00907511, .00846378, -.00894253},
                                    {{-.01186699963, -.00088859737, .00000361300},
                                     {-.00740554598, .00254997857, -.00079841014},
                                     {.00799570731, -.00222677213, .00191374884},
                                     {.01127683830, .00056539093, -.00111895170}}},
                                   {4,
                                    10000.,
                                    -1.720983934001,
                                    4.21332919461,
                                    {.88329347249, .82684909902, .70953333477, .58032409372},
                                    {.40632559390, .30159533123, .18093099638, .11114807848},
                                    {-.00227997, .00242430, .00225716, -.00240150},
                                    {{-.00270620308, -.00019935330, .00000004982},
                                     {.00015263501, .00041647799, -.00010354947},
                                     {-.00007126234, -.00034606369, .00036111578},
                                     {.00262483040, .00012893900, -.00025761614}}}};
    for (const auto& ref : cases)
    {
        SCOPED_TRACE(ref.n);
        SCOPED_TRACE(ref.kelvin);
        cpu::Frame frame(ref.n);
        frame.box = cpu::Box::cubic(20.);
        for (int i = 0; i < ref.n; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = 1;
            frame.span(kAtom_x)[i] = static_cast<StorageReal>(xyz[i][0]);
            frame.span(kAtom_y)[i] = static_cast<StorageReal>(xyz[i][1]);
            frame.span(kAtom_z)[i] = static_cast<StorageReal>(xyz[i][2]);
        }
        GFN2 method{0, ref.n - 1, DftbBoundary::cluster, 0., ref.kelvin};
        method.set_convergence(1e-8);
        method.set_max_iter(250);
        method.calc_forces(frame);
        const auto alpha = method.last_alpha_occupations();
        const auto beta = method.last_beta_occupations();
        ASSERT_EQ(alpha.size(), static_cast<std::size_t>(ref.n));
        ASSERT_EQ(beta.size(), alpha.size());
        EXPECT_NEAR(std::accumulate(alpha.begin(), alpha.end(), 0.), ref.n - 1., 1e-12);
        EXPECT_NEAR(std::accumulate(beta.begin(), beta.end(), 0.), 1., 1e-12);
        EXPECT_NEAR(method.last_entropy(), ref.entropy, 1e-5);
        EXPECT_NEAR(method.last_energy(), ref.energy * units::kHartreeInEv, 1e-4);
        const double ts = ref.kelvin * 3.166808578545117e-6 * ref.entropy * units::kHartreeInEv;
        EXPECT_NEAR(method.last_internal_energy() - method.last_energy(), ts, 1e-4);
        for (int i = 0; i < ref.n; ++i)
        {
            EXPECT_NEAR(alpha[i], ref.alpha[i], 1e-5);
            EXPECT_NEAR(beta[i], ref.beta[i], 1e-5);
            EXPECT_EQ(method.last_occupations()[i], alpha[i] + beta[i]);
            EXPECT_NEAR(method.last_charges()[i], ref.charges[i], 1e-4);
            int axis = 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                EXPECT_NEAR(frame.span(key)[i], -ref.gradient[i][axis++] * units::kHartreePerBohrInEvPerAngstrom, 1e-3);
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

TEST(GFN2, CalcForcesKeepsIntegerLimitWithSpinPolarization)
{
    auto frame = qm::make_h2(1.2);
    GFN2 cold{1, 2, DftbBoundary::cluster, 1.};
    cold.calc_forces(frame);
    const double force = frame.span(kAtom_fx)[0];
    for (double temperature : {0.1, 1.})
    {
        // H2+ has an empty beta channel and a gap much larger than k_B T.
        GFN2 method{1, 2, DftbBoundary::cluster, 1., temperature};
        method.calc_forces(frame);
        EXPECT_NEAR(method.last_energy(), cold.last_energy(), 1e-4);
        EXPECT_NEAR(frame.span(kAtom_fx)[0], force, 1e-3);
        EXPECT_EQ(method.last_entropy(), 0.);
        EXPECT_EQ(method.last_alpha_occupations()[0], 1.);
        EXPECT_EQ(method.last_alpha_occupations()[1], 0.);
        EXPECT_EQ(method.last_beta_occupations()[0], 0.);
        EXPECT_EQ(method.last_beta_occupations()[1], 0.);
    }
}

TEST(GFN2, CalcStressUsesThermalDensityAtGamma)
{
    // tblite 0.8.0 Calculator("GFN2-xTB"), neutral singlet H4, all axes periodic.
    // Cell and Cartesian positions below in Å, 1.8897261245650618 Bohr/Å.
    // temperature = 3000 K * 3.166808578545117e-6 Eh/K, accuracy 5e-5
    // (1e-9 e), max-iter 250, mixer-damping 0.4. Frontier gap 0.086 eV.
    // energy [eV], orbital-occupations and charges [e], -gradient [eV/Å],
    // -virial / volume [eV/Å³], using 27.211386245988 eV/Eh.
    // S/k_B = -2 sum[p ln p + (1-p) ln(1-p)] with p = f/2, U = energy + TS.
    constexpr double xyz[][3] = {{1., 2., 2.}, {3.15, 2., 2.}, {3.90, 2.03, 2.}, {6., 2.04, 2.02}};
    constexpr double occupations[] = {1.999956732273, 1.082690874053, 0.917352393674, 0.};
    constexpr double charges[] = {-0.030156531561, 0.029140088718, 0.027719101495, -0.026702658652};
    constexpr double forces[][3] = {{0.235968217619, -0.002062632605, -0.000299582266},
                                    {-1.699251504545, -0.050626648146, -0.001156030747},
                                    {1.719674342991, 0.051576246696, 0.003595442124},
                                    {-0.256391056065, 0.001113034056, -0.002139829111}};
    constexpr double stress[] = {0.001369261263, -0.000029787678, -0.000035359484,
                                 0.000144021381, -0.000017782356, 0.000000072094};
    cpu::Frame frame(4);
    frame.box = cpu::Box(Mat3::diagonal(8., 6., 6.));
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = static_cast<StorageReal>(xyz[i][0]);
        frame.span(kAtom_y)[i] = static_cast<StorageReal>(xyz[i][1]);
        frame.span(kAtom_z)[i] = static_cast<StorageReal>(xyz[i][2]);
    }
    GFN2 method{0, 1, DftbBoundary::lattice, 0., 3000.};
    method.set_convergence(1e-9);
    method.set_max_iter(250);
    method.calc_forces(frame);
    for (int i = 0; i < 4; ++i)
    {
        int axis = 0;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            EXPECT_NEAR(frame.span(key)[i], forces[i][axis++], 1e-3);
    }
    const auto tensor = method.calc_stress(frame);
    for (std::size_t k = 0; k < tensor.size(); ++k)
        EXPECT_NEAR(tensor[k], stress[k], 1e-4);
    EXPECT_NEAR(method.last_energy(), -49.021757640594, 1e-4);
    EXPECT_NEAR(method.last_internal_energy(), -48.308394942495, 1e-4);
    EXPECT_NEAR(method.last_entropy(), 2.759412720021, 1e-5);
    EXPECT_NEAR(method.last_electron_count(), 4., 1e-9);
    ASSERT_EQ(method.last_occupations().size(), 4u);
    ASSERT_EQ(method.last_charges().size(), 4u);
    for (int i = 0; i < 4; ++i)
    {
        EXPECT_NEAR(method.last_occupations()[i], occupations[i], 1e-5);
        EXPECT_NEAR(method.last_charges()[i], charges[i], 1e-4);
    }
}

TEST(GFN2, CalcEnergySharesDegenerateLatticeLevelsAtLowTemperature)
{
    // The two equivalent H sites are 15 Å apart, beyond the orbital overlap
    // range. Two electrons in four degenerate spin states give S/k_B = 4 ln 2.
    auto frame = qm::make_h2(15.);
    frame.box = cpu::Box::cubic(30.);
    GFN2 method{0, 1, DftbBoundary::lattice, 0., 0.1};
    method.calc_energy(frame);
    EXPECT_NEAR(method.last_electron_count(), 2., 1e-9);
    EXPECT_NEAR(method.last_entropy(), 4. * std::log(2.), 1e-5);
}
