/// @file tests/cpu/semiempirical/test_gfn0.cpp
/// @brief Unit tests of `cpu::semiempirical::GFN0` (cpu/semiempirical/gfn0.h):
///        the unsupported-element refusal, the water energy and the analytic
///        forces of `launch()`. Table pins: basis_data/test_gfn0_tables.cpp.

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "atomiverse/cpu/units/frame.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(GFN0, LaunchRejectsUnsupportedElement)
{
    GFN0 gfn0;
    cpu::Frame neon(1);
    neon.span(kAtom_tag)[0] = 1;
    neon.span(kAtom_atomic_number)[0] = 10;
    neon.box = {};
    cpu::FramePairs pairs(neon, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    gfn0.build({ctx, neon});
    qm::expect_throw_has<std::runtime_error>([&] { gfn0.launch({ctx, neon, 0, 0}); }, {"unsupported element Z=10"});
}

TEST(GFN0, LaunchGivesFiniteNegativeWaterEnergy)
{
    auto f = qm::make_water();
    f.box = {};
    cpu::FramePairs pairs(f, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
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
    f.box = {};
    cpu::FramePairs pairs(f, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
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
    f.box = {};
    cpu::FramePairs pairs(f, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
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
    f.box = {};
    cpu::FramePairs pairs(f, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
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
    GFN0 method;
    auto water = qm::make_water();
    water.box = {};
    cpu::FramePairs pairs(water, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
    method.build({ctx, water});
    method.launch({ctx, water, 0, 0});

    auto stretched = qm::make_stretched_water();
    stretched.box = {};
    cpu::FramePairs moved(stretched, 22., cpu::NeighborListMode::Full);
    method.launch({moved.context().runtime, stretched, 0, 1, false});
    EXPECT_EQ(stretched.span(kAtom_fx)[1], 0);
    const double energy = method.last_energy();
    method.launch({moved.context().runtime, stretched, 0, 2});
    EXPECT_DOUBLE_EQ(method.last_energy(), energy);

    auto reference = qm::make_stretched_water();
    reference.box = stretched.box;
    GFN0 fresh;
    fresh.calc_forces(reference);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < 3; ++i)
            EXPECT_EQ(stretched.span(key)[i], reference.span(key)[i]);
    }
}

TEST(GFN0, BuildResizesResponseForLargerFrame)
{
    GFN0 method;
    auto hydrogen = qm::make_h2();
    auto water = qm::make_water();
    hydrogen.box = {};
    cpu::FramePairs initial(hydrogen, 22., cpu::NeighborListMode::Full);
    method.build({initial.context().runtime, hydrogen});
    water.box = {};
    cpu::FramePairs pairs(water, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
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
    water.box = {};
    cpu::FramePairs pairs(water, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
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
    f.box = {};
    cpu::FramePairs pairs(f, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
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
    f.box = {};
    cpu::FramePairs pairs(f, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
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
    cpu::FramePairs moved(f, 22., cpu::NeighborListMode::Full);
    ion.launch({moved.context().runtime, f, 0, 1});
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

    auto check = [](GFN0& method, cpu::Frame& frame, const Reference& ref, bool rebuild = true) {
        SCOPED_TRACE(ref.electrons);
        frame.box = {};
        cpu::FramePairs pairs(frame, 22., cpu::NeighborListMode::Full);
        auto& ctx = pairs.context().runtime;
        if (rebuild)
            method.build({ctx, frame});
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
    check(neutral, frame, ch3cl);

    // Refresh the list but reuse the method after substituting F. The basis grows from 19 to 21 orbitals.
    frame.span(kAtom_atomic_number)[2] = 9;
    frame.span(kAtom_x)[2] = 1.36;
    frame.span(kAtom_y)[2] = 0.09;
    frame.span(kAtom_z)[2] = -0.47;
    check(neutral, frame, ch2fcl, false);
    GFN0 ion(1, 2);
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
    neon.span(kAtom_tag)[0] = 1;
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
    cpu::Frame frame(8);
    for (int i = 0; i < 8; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = i < 4 ? 6 : 1;
        int axis = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            frame.span(key)[i] = static_cast<StorageReal>(xyz[i][axis++]);
    }
    frame.box = {};
    cpu::FramePairs pairs(frame, 22., cpu::NeighborListMode::Full);
    auto& ctx = pairs.context().runtime;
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

TEST(GFN0, BuildRequiresFullCoverageIndependentOfSkin)
{
    auto f = qm::make_water();
    cpu::Context bare;
    GFN0 method;
    EXPECT_DOUBLE_EQ(method.neighbor_cutoff(), 40. * units::kBohrInAngstrom);
    EXPECT_EQ(method.as_neighbor_consumer()->neighbor_list_mode(), cpu::NeighborListMode::Full);
    EXPECT_THROW(method.build({bare, f}), std::invalid_argument);
    cpu::FramePairs half(f, 22., cpu::NeighborListMode::Half);
    EXPECT_THROW(method.build({half.context().runtime, f}), std::invalid_argument);
    cpu::Evaluate missing;
    missing.set_evaluator_ref(method);
    EXPECT_THROW(missing.build(), std::runtime_error);

    cpu::Evaluate short_list;
    short_list.set_units("metal");
    short_list.set_neighbor(cpu::NeighborList<>{20., 5.});
    short_list.set_evaluator_ref(method);
    qm::expect_throw_has<std::runtime_error>(
        [&] {
            short_list.build();
            short_list.run(f);
        },
        {"cutoff"});
}

TEST(GFN0, LaunchRejectsBrokenViewsAndDropsResults)
{
    auto f = qm::make_water();
    f.box = {};
    GFN0 method;
    cpu::NeighborList<> provider(method.neighbor_cutoff(), .3);
    cpu::FramePairs pairs(f, provider);
    auto& ctx = pairs.context().runtime;
    method.build({ctx, f});
    const auto* full = ctx.md.full_pair_list;
    ASSERT_NE(full, nullptr);
    method.launch({ctx, f, 0, 0, false});
    ASSERT_EQ(method.last_charges().size(), 3u);
    ctx.md.full_pair_list = nullptr;
    ctx.md.pair_list = full;
    EXPECT_THROW(method.launch({ctx, f}), std::invalid_argument);
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_TRUE(method.last_occupations().empty());
    EXPECT_TRUE(std::isnan(method.last_energy()));
    ctx.md.pair_list = nullptr;
    ctx.md.full_pair_list = full;
    ctx.md.neighbor_skin = 0.;
    EXPECT_THROW(method.launch({ctx, f}), std::invalid_argument);
    ctx.md.neighbor_skin = 5.;
    auto rejects = [&](auto corrupt) {
        auto view = *full;
        corrupt(view);
        ctx.md.full_pair_list = &view;
        EXPECT_THROW(method.launch({ctx, f}), std::invalid_argument);
        ctx.md.full_pair_list = full;
    };
    rejects([](auto& list) { list.cutoff = 20.; });
    rejects([](auto& list) { list.cutoff = std::numeric_limits<double>::infinity(); });
    rejects([](auto& list) { list.cutoff = std::numeric_limits<double>::quiet_NaN(); });
    rejects([](auto& list) { --list.inum; });
    rejects([](auto& list) { --list.n_rows; });
    rejects([](auto& list) { list.ilist[0] = list.ilist[1]; });
    rejects([](auto& list) { list.firstneigh[0] = -1; });
    rejects([](auto& list) { list.numneigh[1] = std::numeric_limits<int>::max(); });
    rejects([](auto& list) { list.neighbors.clear(); });
    rejects([](auto& list) { list.neighbors[0] = 3; });
    f.grow(4);
    f.set_nghost(1);
    int owner[] = {0, 1, 2, 3};
    ctx.md.image_owner = owner;
    ctx.md.image_owner_rows = 3;
    rejects([](auto& list) { list.neighbors[0] = 3; });
    ctx.md.image_owner_rows = 4;
    rejects([](auto& list) { list.neighbors[0] = 3; });
    owner[3] = 1;
    method.launch({ctx, f});
    EXPECT_NEAR(method.last_charges()[0], -.70179664, 1.e-7);
}

TEST(GFN0, LaunchFollowsTagsAfterPermutingSpeciesAndRebuilding)
{
    auto f = qm::make_stretched_water();
    f.box = {};
    cpu::FramePairs original(f, 22., cpu::NeighborListMode::Full);
    GFN0 method;
    method.build({original.context().runtime, f});
    method.launch({original.context().runtime, f});
    const auto reference = f;
    const double energy = method.last_energy();
    const TagInt order[] = {3, 1, 2};
    ASSERT_TRUE(f.restore_import_order(order, 3));
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        std::fill_n(f.span(key).data(), 3, 0.);
    cpu::FramePairs moved(f, 22., cpu::NeighborListMode::Full);
    for (bool forces : {false, true})
    {
        method.launch({moved.context().runtime, f, 0, 1, forces});
        EXPECT_NEAR(method.last_energy(), energy, 1.e-9);
        ASSERT_EQ(method.last_charges().size(), 3u);
        for (int i = 0; i < 3; ++i)
        {
            const int old = static_cast<int>(f.span(kAtom_tag)[i]) - 1;
            EXPECT_EQ(f.span(kAtom_atomic_number)[i], reference.span(kAtom_atomic_number)[old]);
            EXPECT_NEAR(method.last_charges()[i], reference.span(kAtom_charge)[old], 1.e-10);
            EXPECT_NEAR(f.span(kAtom_charge)[i], method.last_charges()[i], 1.e-10);
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                EXPECT_NEAR(f.span(key)[i], forces ? reference.span(key)[old] : 0., 1.e-8);
        }
    }
}

TEST(GFN0, LaunchUsesProviderLengthsAcrossTheCellFace)
{
    auto water = qm::make_water();
    units::annotate(water, "metal");
    auto nano = units::convert(water, "nano");
    GFN0 method;
    cpu::Evaluate eval;
    eval.set_units("nano");
    cpu::NeighborList<> list(2.2, .03);
    list.forbid_row_reordering();
    eval.set_neighbor_ref(list);
    eval.set_evaluator_ref(method);
    eval.build();
    eval.run(nano);
    const auto result = units::convert(nano, "metal");
    EXPECT_NEAR(result.meta.get(kEnergy), -4.366816418333 * units::kHartreeInEv, 1.e-4);
    EXPECT_NEAR(result.span(kAtom_fx)[0], .01787203357, 1.e-3);
    EXPECT_NEAR(result.span(kAtom_charge)[0], -.70179664, 1.e-7);
}

TEST(GFN0, EvaluateRefreshesThePrivateModelWithAShortParentList)
{
    auto parent = qm::make_ch4();
    cpu::FramePairs mm(parent, 2., cpu::NeighborListMode::Half);
    auto& ctx = mm.context().runtime;
    auto region = qm::make_h2(25.);
    region.box = {};
    GFN0 method;
    method.prepare({ctx, region});
    method.evaluate({ctx, region, 0, 0, false});
    region = qm::make_h2();
    region.box = {};
    method.evaluate({ctx, region});
    auto alone = qm::make_h2();
    GFN0 reference;
    reference.calc_forces(alone);
    EXPECT_NEAR(method.last_energy(), reference.last_energy(), 1.e-9);
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_NEAR(region.span(kAtom_fx)[i], alone.span(kAtom_fx)[i], 1.e-8);
        EXPECT_NEAR(region.span(kAtom_charge)[i], alone.span(kAtom_charge)[i], 1.e-9);
    }
}

TEST(GFN0, CalcForcesIncludesTheShortRangeBondResponse)
{
    // xTB 6.8.0, formamide_gfn0_offeq_grad, positions [Å] below.
    // --gfn 0 --chrg 0 --uhf 0 --acc 1.0 --grad --json at 300 K.
    // TOTAL ENERGY includes -0.024625101177 Eh of short-range correction.
    // xtbout.json partial charges [e] and signed gradient [Eh/Bohr].
    constexpr int species[] = {6, 8, 7, 1, 1, 1};
    constexpr double xyz[][3] = {{.01, .02, -.03},  {1.23, .03, .02},   {-.65, 1.19, .04},
                                 {-.52, -.93, .05}, {-.10, 2.02, -.12}, {-1.64, 1.17, .11}};
    constexpr double q[] = {.72139041, -.47056149, -1.23218023, .03062679, .49682307, .45390145};
    constexpr double gradient[][3] = {{-2.8876981519702E-02, -1.0560476738410E-02, -1.8461066498439E-02},
                                      {2.7231898984196E-03, 4.1967239337382E-03, 8.9341325611376E-03},
                                      {-2.2995788537880E-03, 2.1118113793939E-02, 8.0284140599141E-03},
                                      {1.1757944082767E-02, -6.4409386235659E-03, 3.9827315582854E-03},
                                      {1.0072485771231E-02, 3.6461938630276E-03, -4.3197905995576E-03},
                                      {6.6229406210723E-03, -1.1959616228729E-02, 1.8355789186598E-03}};
    cpu::Frame f(6);
    for (int i = 0; i < 6; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_atomic_number)[i] = species[i];
        int axis = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            f.span(key)[i] = xyz[i][axis++];
    }
    GFN0 method(0, 1, 300.);
    method.calc_forces(f);
    EXPECT_NEAR(method.last_energy(), -9.981047570876 * units::kHartreeInEv, 1.e-4);
    const auto charges = method.last_charges();
    ASSERT_EQ(charges.size(), 6u);
    EXPECT_NEAR(std::accumulate(charges.begin(), charges.end(), 0.), 0., 1.e-10);
    for (int i = 0; i < 6; ++i)
        EXPECT_NEAR(charges[i], q[i], 1.e-7);
    int axis = 0;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        const auto force = f.span(key);
        EXPECT_NEAR(std::accumulate(force.data(), force.data() + 6, 0.), 0., 1.e-9);
        for (int i = 0; i < 6; ++i)
            EXPECT_NEAR(force[i], -gradient[i][axis] * units::kHartreePerBohrInEvPerAngstrom, 1.e-3);
        ++axis;
    }
    // Displace the carbon along C=O. A central difference cancels the first-order step error.
    const double force = f.span(kAtom_fx)[0];
    constexpr double h = 1.e-5; // Å
    f.span(kAtom_x)[0] += h;
    const double plus = method.calc_energy(f).energy_ha;
    f.span(kAtom_x)[0] -= 2 * h;
    const double minus = method.calc_energy(f).energy_ha;
    EXPECT_NEAR(force, (minus - plus) * units::kHartreeInEv / (2 * h), 1.e-6);
}
