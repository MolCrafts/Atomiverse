/// @file tests/cpu/semiempirical/test_gfn0.cpp
/// @brief Unit tests of `cpu::semiempirical::GFN0` (cpu/semiempirical/gfn0.h):
///        the unsupported-element refusal, the water energy and the analytic
///        forces of `launch()`. Table pins: basis_data/test_gfn0_tables.cpp.

#include <algorithm>
#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN0, LaunchRejectsUnsupportedElement)
{
    GFN0 gfn0;
    cpu::Frame neon(1);
    neon.span(kAtom_atomic_number)[0] = 10;
    cpu::Context ctx;
    gfn0.build({ctx, neon});
    qm::expect_throw_has<std::runtime_error>([&] { gfn0.launch({ctx, neon, 0, 0}); }, {"unsupported element Z=10"});
}

TEST(GFN0, LaunchGivesFiniteNegativeWaterEnergy)
{
    auto f = qm::make_water();
    cpu::Context ctx;
    GFN0 gfn0;
    gfn0.build({ctx, f});
    gfn0.launch({ctx, f, 0, 0});
    EXPECT_TRUE(std::isfinite(gfn0.last_energy()));
    EXPECT_LT(gfn0.last_energy(), 0.0);
    // xTB 6.8.0, h2o_gfn0_offeq_grad, xtbout.json partial charges.
    EXPECT_NEAR(f.span(kAtom_charge)[0], -0.70179664, 1e-7);
}

TEST(GFN0, LaunchRetainsDispersionBeyondOrbitalOverlap)
{
    auto f = qm::make_h2(25.0);
    cpu::Context ctx;
    GFN0 method;
    method.build({ctx, f});
    method.launch({ctx, f, 0, 0});
    // At 47 bohr even diffuse H overlaps vanish, inside the 60 bohr D4 cutoff.
    EXPECT_GT(f.span(kAtom_fx)[0], 0);
    EXPECT_LT(f.span(kAtom_fx)[1], 0);
}

TEST(GFN0, LaunchReplacesChargesWithConstrainedEEQ)
{
    auto f = qm::make_water();
    cpu::Context ctx;
    GFN0 gfn0{2};
    gfn0.build({ctx, f});
    for (bool forces : {false, true})
    {
        auto q = f.span(kAtom_charge);
        std::fill_n(q.data(), 3, 99);
        gfn0.launch({ctx, f, 0, 0, forces});
        EXPECT_NEAR(q[0] + q[1] + q[2], 2.0, 1e-6);
    }
}

TEST(GFN0, LaunchRejectsInvalidOccupation)
{
    auto f = qm::make_water();
    cpu::Context ctx;
    for (int charge : {1, 8, -10})
    {
        GFN0 gfn0{charge};
        gfn0.build({ctx, f});
        qm::expect_throw_has<std::runtime_error>([&] { gfn0.launch({ctx, f, 0, 0}); },
                                                 {charge == -10 ? "basis" : "electron count"});
    }
}

TEST(GFN0, LaunchClearsResponseAfterGeometryAndForceChanges)
{
    cpu::Context ctx;
    GFN0 method;
    auto water = qm::make_water();
    method.build({ctx, water});
    method.launch({ctx, water, 0, 0});

    auto stretched = qm::make_stretched_water();
    method.launch({ctx, stretched, 0, 1, false});
    EXPECT_EQ(stretched.span(kAtom_fx)[1], 0);
    const double energy = method.last_energy();
    method.launch({ctx, stretched, 0, 2});
    EXPECT_DOUBLE_EQ(method.last_energy(), energy);

    auto reference = qm::make_stretched_water();
    GFN0 fresh;
    fresh.build({ctx, reference});
    fresh.launch({ctx, reference, 0, 0});
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < 3; ++i)
            EXPECT_EQ(stretched.span(key)[i], reference.span(key)[i]);
    }
}

TEST(GFN0, BuildResizesResponseForLargerFrame)
{
    cpu::Context ctx;
    GFN0 method;
    auto hydrogen = qm::make_h2();
    auto water = qm::make_water();
    method.build({ctx, hydrogen});
    EXPECT_THROW(method.launch({ctx, water, 0, 0}), std::logic_error);
    method.build({ctx, water});
    method.launch({ctx, water, 0, 0});
    EXPECT_NEAR(water.span(kAtom_charge)[0], -0.70179664, 1e-7);
}

TEST(GFN0, ConstructorValidatesMultiplicity)
{
    EXPECT_EQ(GFN0().multiplicity(), 1);
    const GFN0 cation(1, 2);
    EXPECT_EQ(cation.charge(), 1);
    EXPECT_EQ(cation.multiplicity(), 2);
    EXPECT_THROW(GFN0(0, 0), std::invalid_argument);
    EXPECT_THROW(GFN0(0, std::numeric_limits<int>::min()), std::invalid_argument);
}

TEST(GFN0, LaunchRejectsIncompatibleSpinAndExtremeCharge)
{
    auto water = qm::make_water();
    cpu::Context ctx;
    for (int multiplicity : {2, 11, std::numeric_limits<int>::max()})
    {
        GFN0 method(0, multiplicity);
        method.build({ctx, water});
        qm::expect_throw_has<std::runtime_error>([&] { method.launch({ctx, water, 0, 0}); }, {"electron count"});
    }
    GFN0 excess(std::numeric_limits<int>::min(), 3);
    excess.build({ctx, water});
    qm::expect_throw_has<std::runtime_error>([&] { excess.launch({ctx, water, 0, 0}); }, {"basis"});
}

TEST(GFN0, LaunchGivesOneElectronEnergyAndForce)
{
    // xTB 6.8.0, H2+ along x at 0.74 Å, --gfn 0 --uhf 1 --chrg 1 --etemp 0 --grad --acc 1.0.
    // gradient: SCF energy [Eh] and first H x derivative [Eh/bohr]. No paired columns.
    auto f = qm::make_h2();
    cpu::Context ctx;
    GFN0 ion(1, 2);
    ion.build({ctx, f});
    ion.launch({ctx, f, 0, 0});
    EXPECT_NEAR(ion.last_energy(), 1.01505561114 * 27.211386245988, 1e-4);
    EXPECT_NEAR(f.span(kAtom_fx)[0], -0.15112284222461 * 27.211386245988 * 1.8897261245650618, 1e-3);
}

TEST(GFN0, LaunchReusesBasisForPhosphineSulfideDoublet)
{
    // xtb 6.8.0, coordinates below in Å, --gfn 0 --grad --chrg 1 --uhf 1 --etemp 0 --acc 1.
    // gradient SCF energy and negative P z derivative, in eV and eV/Å.
    auto f = qm::make_ch4();
    cpu::Context ctx;
    GFN0 ion(1, 2);
    ion.build({ctx, f});
    ion.launch({ctx, f, 0, 0, false});
    // Same atom count as methane, now 24 orbitals (> 4 per atom).
    f.span(kAtom_atomic_number)[0] = 15;
    f.span(kAtom_atomic_number)[1] = 16;
    constexpr double xyz[][3] = {
        {0, 0, 0}, {0.12, -0.08, 1.94}, {1.31, 0.03, -0.53}, {-0.62, 1.18, -0.44}, {-0.71, -1.11, -0.48}};
    for (int i = 0; i < 5; ++i)
    {
        f.span(kAtom_x)[i] = static_cast<StorageReal>(xyz[i][0]);
        f.span(kAtom_y)[i] = static_cast<StorageReal>(xyz[i][1]);
        f.span(kAtom_z)[i] = static_cast<StorageReal>(xyz[i][2]);
    }
    ion.launch({ctx, f, 0, 1});
    EXPECT_NEAR(ion.last_energy(), -151.5273209708051, 1e-4);
    EXPECT_NEAR(f.span(kAtom_fz)[0], -0.38278442051096573, 1e-3);
}

TEST(GFN0, LaunchMatchesHalogenEnergiesChargesAndForces)
{
    // xTB 6.8.0 (103e542), XYZ below in Å. Neutral singlets and a +1 doublet.
    // --gfn 0 --grad --json --chrg Q --uhf (M-1) --etemp 0 --acc 1.0 --norestart
    // TOTAL ENERGY [Eh], xtbout.json partial charges [e], gradient derivatives [Eh/bohr].
    struct Reference
    {
        int electrons, orbitals;
        double energy;
        double charges[5];
        double gradient[5][3];
    };
    constexpr Reference hf = {8,
                              6,
                              -4.415918309743,
                              {0.28039264, -0.28039264},
                              {{-0.053295284392647, -0.0059821237583585, 0.0032629765954682},
                               {0.053295284392647, 0.0059821237583585, -0.0032629765954682}}};
    constexpr Reference ch3cl = {14,
                                 19,
                                 -8.068409362914,
                                 {-0.20817215, -0.18626174, 0.13375412, 0.12923349, 0.13144627},
                                 {{-0.0015887149790453, -0.0039493575380058, -0.0043985110017929},
                                  {0.0034155512430351, 0.00060184185715908, 0.018169558610421},
                                  {0.0056190686076317, 0.0069338496084232, -0.00092104988485296},
                                  {0.0015526691741324, -0.0018611513599664, -0.0055851192614772},
                                  {-0.0089985740457539, -0.0017251825676101, -0.0072648784622981}}};
    constexpr Reference ch2fcl = {20,
                                  21,
                                  -11.366358272167,
                                  {0.21295955, -0.15688477, -0.20622515, 0.07793711, 0.07221326},
                                  {{-0.04370694850679, -0.008426033829409, 0.0026499632673409},
                                   {0.0013156958379907, 0.00064468371257962, 0.026204881212092},
                                   {0.068185000809932, 0.010149436281501, -0.01953873432337},
                                   {-0.0072071656459385, -0.0013242896133744, -0.0041198898877658},
                                   {-0.018586582495194, -0.0010437965512969, -0.005196220268297}}};
    constexpr Reference cation = {19,
                                  21,
                                  -9.492408679879,
                                  {0.39548565, 0.21694263, -0.08401038, 0.23558722, 0.23599489},
                                  {{-0.076082762633941, -0.0052077467535329, -0.0074443617388289},
                                   {0.0026635308157257, -0.00019303977242705, 0.031822955280249},
                                   {0.088698985468438, 0.0095376918472084, -0.024432883377373},
                                   {-0.0034633789954417, -0.010238244230585, 7.6583191669371e-05},
                                   {-0.011816374654781, 0.0061013389093369, -2.2293355716034e-05}}};

    cpu::Context ctx;
    auto check = [&](GFN0& method, cpu::Frame& frame, const Reference& ref) {
        SCOPED_TRACE(ref.electrons);
        const int n = frame.nlocal();
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            std::fill_n(frame.span(key).data(), n, 0.);
        for (bool forces : {false, true})
        {
            SCOPED_TRACE(forces);
            auto q = frame.span(kAtom_charge);
            std::fill_n(q.data(), n, 99.);
            frame.meta.get(kEnergy) = 0.;
            method.launch({ctx, frame, 0, 0, forces});
            EXPECT_NEAR(frame.meta.get(kEnergy), ref.energy * units::kHartreeInEv, 1e-4);
            EXPECT_NEAR(method.last_electron_count(), ref.electrons, 1e-12);
            EXPECT_EQ(method.last_occupations().size(), static_cast<std::size_t>(ref.orbitals));
            double total = 0;
            for (int i = 0; i < n; ++i)
            {
                SCOPED_TRACE(i);
                EXPECT_NEAR(q[i], ref.charges[i], 1e-4);
                total += q[i];
                int axis = 0;
                for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                {
                    const double force = -ref.gradient[i][axis++] * units::kHartreePerBohrInEvPerAngstrom;
                    EXPECT_NEAR(frame.span(key)[i], forces ? force : 0., 1e-3);
                }
            }
            EXPECT_NEAR(total, method.charge(), 1e-6);
        }
    };

    GFN0 neutral;
    auto diatomic = qm::make_h2(0.98);
    diatomic.span(kAtom_atomic_number)[1] = 9;
    diatomic.span(kAtom_y)[1] = 0.11;
    diatomic.span(kAtom_z)[1] = -0.06;
    neutral.build({ctx, diatomic});
    check(neutral, diatomic, hf);

    auto frame = qm::make_ch4();
    frame.span(kAtom_atomic_number)[1] = 17;
    constexpr double xyz[][3] = {
        {0, 0, 0}, {0.08, -0.06, 1.83}, {1.03, 0.06, -0.37}, {-0.50, 0.91, -0.33}, {-0.57, -0.84, -0.42}};
    for (int i = 0; i < 5; ++i)
    {
        int axis = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            frame.span(key)[i] = static_cast<StorageReal>(xyz[i][axis++]);
    }
    neutral.build({ctx, frame});
    check(neutral, frame, ch3cl);

    // Substitute F without rebuilding. The basis grows from 19 to 21 orbitals.
    frame.span(kAtom_atomic_number)[2] = 9;
    frame.span(kAtom_x)[2] = 1.36;
    frame.span(kAtom_y)[2] = 0.09;
    frame.span(kAtom_z)[2] = -0.47;
    check(neutral, frame, ch2fcl);
    GFN0 ion(1, 2);
    ion.build({ctx, frame});
    check(ion, frame, cation);
}

TEST(GFN0, ConstructorValidatesElectronicTemperature)
{
    EXPECT_EQ(GFN0().electronic_temperature(), 0.);
    for (double t : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(GFN0(0, 1, t), std::invalid_argument);
}

TEST(GFN0, CalcEnergyKeepsSpinAndClearsThermalResultsAfterFailure)
{
    auto hydrogen = qm::make_h2(3.);
    GFN0 ion(1, 2, 4000);
    ion.calc_energy(hydrogen);
    ASSERT_EQ(ion.last_occupations().size(), 4u);
    EXPECT_NEAR(ion.last_electron_count(), 1., 1e-12);
    EXPECT_GT(ion.last_entropy(), 0);
    EXPECT_LT(ion.last_occupations()[0], 1.);
    EXPECT_GT(ion.last_occupations()[1], 0.);
    EXPECT_LT(ion.last_energy(), ion.last_internal_energy());

    cpu::Frame neon(1);
    neon.span(kAtom_atomic_number)[0] = 10;
    qm::expect_throw_has<std::runtime_error>([&] { ion.calc_energy(neon); }, {"unsupported element Z=10"});
    EXPECT_TRUE(ion.last_occupations().empty());
    EXPECT_TRUE(std::isnan(ion.last_internal_energy()));
    EXPECT_EQ(ion.last_entropy(), 0.);
}

TEST(GFN0, LaunchGivesFractionalOccupationsAndFreeEnergyGradient)
{
    // xtb 6.8.0 (103e542), distorted singlet cyclobutadiene in Å below, gap 0.36282 eV.
    // --gfn 0 --etemp T --grad --json --acc 1.0. Total energy [Eh] from stdout,
    // Cartesian derivatives [Eh/bohr] from gradient, charges and occupations [e] from xtbout.json.
    // S/kB = -2 sum[p ln p + (1-p) ln(1-p)] for p = f/2 from each printed occupation f.
    // U = F + TS, with the fitted kB = 3.166808578545117e-6 Eh/K.
    // Eight decimals of f give < 1e-5 kB rounding uncertainty including the tails.
    constexpr double xyz[][3] = {{0.73, 0.71, 0.02}, {-0.73, 0.71, 0}, {-0.73, -0.71, 0}, {0.73, -0.71, 0},
                                 {1.51, 1.47, 0},    {-1.51, 1.47, 0}, {-1.51, -1.47, 0}, {1.51, -1.47, 0}};
    constexpr double charge[] = {-0.08093649, -0.08090873, -0.08095835, -0.08090887,
                                 0.08092525,  0.08092434,  0.08093859,  0.08092427};
    struct Reference
    {
        double kelvin, energy, entropy, internal;
        double occupations[24];
        double gradient[8][3];
    };
    constexpr Reference cases[] = {
        {1200,
         -10.480553575874,
         1.67342062,
         -10.47419430,
         {2, 2, 2, 2, 2, 2, 2, 2, 2, 1.70499180, 0.29500820},
         {{-0.05290930028, 0.04465227855, 0.00221418040},
          {0.05280836453, 0.04475178721, -0.00042769453},
          {0.05283750863, -0.04471133571, 0.00053144648},
          {-0.05280064661, -0.04475992069, -0.00177717761},
          {0.00779819437, 0.00578156920, -0.00068661633},
          {-0.00773709651, 0.00571906056, -0.00001227414},
          {-0.00773596631, -0.00571715771, 0.00017284349},
          {0.00773894218, -0.00571628141, -0.00001470777}}},
        {4000,
         -10.501653769274,
         2.64215570,
         -10.46818496,
         {2, 1.99999999, 1.99999999, 1.99999991, 1.99999987, 1.99998277, 1.99995778, 1.99990425, 1.99985079, 1.25738622,
          0.74291315, 0.00000522, 0.00000003, 0.00000001, 0.00000001},
         {{-0.01509108232, 0.00344544792, 0.00206342559},
          {0.01501844224, 0.00351520492, -0.00087760045},
          {0.01501697466, -0.00350711647, 0.00053115901},
          {-0.01500982595, -0.00351905463, -0.00118776343},
          {0.00780067798, 0.00578113585, -0.00065488476},
          {-0.00773671959, 0.00571938760, -0.00003122765},
          {-0.00773760947, -0.00571800357, 0.00016196738},
          {0.00773914244, -0.00571700162, -0.00000507569}}}};
    cpu::Context ctx;
    cpu::Frame frame(8);
    frame.box = cpu::Box::cubic(20.);
    for (int i = 0; i < 8; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = i < 4 ? 6 : 1;
        int axis = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            frame.span(key)[i] = static_cast<StorageReal>(xyz[i][axis++]);
    }
    for (const auto& ref : cases)
    {
        SCOPED_TRACE(ref.kelvin);
        GFN0 method(0, 1, ref.kelvin);
        method.build({ctx, frame});
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            std::fill_n(frame.span(key).data(), 8, 0.);
        method.launch({ctx, frame, 0, 0, true});
        ASSERT_EQ(method.last_occupations().size(), 24u);
        for (int i = 0; i < 24; ++i)
            EXPECT_NEAR(method.last_occupations()[i], ref.occupations[i], 1e-5);
        EXPECT_NEAR(method.last_entropy(), ref.entropy, 1e-5);
        EXPECT_NEAR(method.last_internal_energy(), ref.internal * units::kHartreeInEv, 1e-4);
        EXPECT_NEAR(method.last_electron_count(), 20., 1e-12);
        EXPECT_NEAR(method.last_energy(), ref.energy * units::kHartreeInEv, 1e-4);
        for (int i = 0; i < 8; ++i)
        {
            EXPECT_NEAR(frame.span(kAtom_charge)[i], charge[i], 1e-4);
            int axis = 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                const double force = -ref.gradient[i][axis++] * units::kHartreePerBohrInEvPerAngstrom;
                EXPECT_NEAR(frame.span(key)[i], force, 1e-3);
            }
        }
    }

    // Same geometry, xtb 6.8.0 --gfn 0 --chrg 1 --uhf 1 --etemp 4000 --acc 1 --grad --json.
    // The two different Fermi levels in this doublet change both frontier occupations.
    GFN0 cation(1, 2, 4000);
    cation.build({ctx, frame});
    cation.launch({ctx, frame, 0, 0, false});
    ASSERT_EQ(cation.last_occupations().size(), 24u);
    EXPECT_NEAR(cation.last_occupations()[9], 0.64247839, 1e-5);
    EXPECT_NEAR(cation.last_occupations()[10], 0.37582777, 1e-5);
    EXPECT_NEAR(cation.last_energy(), -8.764896919753 * units::kHartreeInEv, 1e-4);
}
