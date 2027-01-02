/// @file tests/cpu/semiempirical/test_gfn0_elements.cpp
/// @brief GFN0 species changes, basis sizes and element-specific results.

#include <algorithm>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"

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
    // xtb 6.8.0 (103e542), same XYZ as CH3Cl with Br or I at atom 2, neutral singlets.
    // --gfn 0 --grad --json --etemp 300 --norestart. Same output fields and units as above.
    constexpr Reference ch3br = {14,
                                 19,
                                 -7.432636804897,
                                 {-0.15187838, -0.23103601, 0.13032499, 0.12529426, 0.12729514},
                                 {{5.0644897599889e-04, -5.0005234367228e-03, 3.6814638867869e-02},
                                  {8.2392726415490e-04, 2.9257622622059e-03, -4.5607750966468e-02},
                                  {4.9764909422962e-03, 6.3562941277660e-03, 6.8970781763291e-03},
                                  {1.9880679394641e-03, -2.7925223988420e-03, 1.7094923903836e-03},
                                  {-8.2949351219141e-03, -1.4890105544070e-03, 1.8654153188633e-04}}};
    constexpr Reference ch3i = {14,
                                19,
                                -7.245884853125,
                                {-0.23424155, -0.13742929, 0.12672539, 0.12176053, 0.12318491},
                                {{7.3550320603040e-03, -9.4594298272358e-03, 1.8653172723876e-01},
                                 {-6.6993981062527e-03, 9.1379982424233e-03, -2.2494959889123e-01},
                                 {3.0815978570730e-03, 5.5599029550434e-03, 1.7220053904488e-02},
                                 {3.0706430382605e-03, -4.9129826860029e-03, 1.1256771408337e-02},
                                 {-6.8078748493848e-03, -3.2548868422796e-04, 9.9410463396483e-03}}};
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
        SCOPED_TRACE(frame.span(kAtom_atomic_number)[1]);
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
    constexpr double xyz[][3] = {
        {0, 0, 0}, {0.08, -0.06, 1.83}, {1.03, 0.06, -0.37}, {-0.50, 0.91, -0.33}, {-0.57, -0.84, -0.42}};
    for (int i = 0; i < 5; ++i)
    {
        int axis = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            frame.span(key)[i] = static_cast<StorageReal>(xyz[i][axis++]);
    }
    // Change only the element. The 19-orbital basis must refresh even though its size stays fixed.
    GFN0 warm(0, 1, 300);
    frame.span(kAtom_atomic_number)[1] = 35;
    check(warm, frame, ch3br);
    frame.span(kAtom_atomic_number)[1] = 53;
    check(warm, frame, ch3i, false);

    frame.span(kAtom_atomic_number)[1] = 17;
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
