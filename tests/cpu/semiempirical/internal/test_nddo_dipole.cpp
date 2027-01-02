/// @file tests/cpu/semiempirical/internal/test_nddo_dipole.cpp
/// @brief NDDO molecular dipoles from independent, fixed densities.
#include <array>
#include <vector>

#include <gtest/gtest.h>

#include "../qm_molecule_helpers.h"
#include "atomiverse/cpu/semiempirical/internal/nddo_dipole.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;
using Method = ATV::semiempirical::SemiEmpiricalMethod;
using Moment = std::array<double, 3>;

struct Site
{
    int number;
    StorageReal x, y, z;
};

struct Pin
{
    Method method;
    const std::vector<Site>& sites;
    std::vector<double> diagonal;
    std::vector<double> sp;
    Moment point;
    Moment sum;
    double norm;
};

TEST(NddoDipole, NddoDipoleReproducesPointChargesAndTotalFromPackedDensity)
{
    // OpenMOPAC 23.2.5, commit b8e7e3a61c of this repository,
    // tools/tb_oracle/inputs/mopac/{live,mndo-pm3}-23.2.5/.
    // inputs/<method>-{water,co,ammonia}.mop, 1SCF GRADIENTS XYZ
    // AUX(PRECISION=9) PRECISE SCFCRT=1.D-12 DISP. In outputs/*.aux.txt
    // keep TOTAL_DENSITY_MATRIX diagonal and on-site (s,px/py/pz) [e]
    // and DIPOLE:DEBYE. POINT-CHG. and SUM [D] are from *.out.txt.
    const std::vector<Site> water{{8, 0, 0, 0}, {1, .96, 0, 0}, {1, -.24, .93, .1}};
    const std::vector<Site> co{{6, .1, -.2, .3}, {8, .95, .4, .9}};
    const std::vector<Site> ammonia{{7, .1, -.1, .05}, {1, 1.05, .05, .27}, {1, -.34, .78, .36}, {1, -.25, -.81, .59}};
    const Pin pins[] = {
        {Method::AM1,
         water,
         {1.862286410954, 1.2425709891222, 1.288704072269, 1.9917759749364, 0.8076942054068, 0.8069683473116},
         {-0.1859639615272, -0.2364157102601, -0.0254210441143},
         {0.664, 0.862, 0.093},
         {1.136, 1.462, 0.157},
         1.85790844406324},
        {Method::AM1,
         co,
         {1.8408975070241, 0.7239215124992, 0.6074262976599, 0.6074262976493, 1.9002034598846, 1.4057523533244,
          1.4571862859837, 1.4571862859749},
         {-0.2885321699987, -0.203669767055, -0.2036697670522, 0.1865735322564, 0.1316989639466, 0.1316989639475},
         {-0.9, -0.635, -0.635},
         {-0.165, -0.116, -0.116},
         0.232557280328575},
        {Method::AM1,
         ammonia,
         {1.5975142662109, 1.0832968853955, 1.0780198043639, 1.6037823625974, 0.88094892471, 0.8827951989475,
          0.8736425577747},
         {-0.0574701613189, -0.061750202599, -0.3783873842261},
         {0.083, 0.15, 0.628},
         {0.271, 0.352, 1.866},
         1.91772050432204},
        {Method::RM1,
         water,
         {1.8332350611366, 1.2476241140578, 1.2988533642214, 1.9918933213574, 0.8145204495205, 0.8138736897062},
         {-0.2016763033295, -0.2565514305449, -0.0275861753278},
         {0.641, 0.831, 0.089},
         {1.142, 1.469, 0.158},
         1.8669733218095},
        {Method::RM1,
         co,
         {1.8164700868492, 0.7280297288151, 0.6036733027424, 0.6036733027319, 1.8967952376334, 1.4155860792281,
          1.4678861310042, 1.4678861309957},
         {-0.3069520860745, -0.2166720607554, -0.2166720607523, 0.1886242161712, 0.1331465055335, 0.1331465055344},
         {-1.013, -0.715, -0.715},
         {-0.238, -0.168, -0.168},
         0.336945342608505},
        {Method::RM1,
         ammonia,
         {1.5812091954293, 1.0952348655959, 1.0906722762704, 1.6633251842976, 0.8586752971856, 0.860627173648,
          0.8502560075732},
         {-0.0535609778907, -0.0580936683783, -0.3524705620119},
         {0.099, 0.18, 0.745},
         {0.275, 0.372, 1.909},
         1.96445984790462},
        {Method::MNDO,
         water,
         {1.8257047852858, 1.2121943737627, 1.2883211609956, 1.9917715477047, 0.8412135498268, 0.8407945824244},
         {-0.2017759565796, -0.2565921066339, -0.0275905491008},
         {0.549, 0.711, 0.076},
         {1.097, 1.408, 0.151},
         1.79170713063981},
        {Method::MNDO,
         co,
         {1.8248999031895, 0.7243430502019, 0.6031958963497, 0.6031958963397, 1.8776650682185, 1.4246322067808,
          1.4710339894641, 1.4710339894558},
         {-0.3012877262784, -0.212673689135, -0.2126736891324, 0.2022423416357, 0.1427592999791, 0.1427592999801},
         {-0.998, -0.704, -0.704},
         {-0.311, -0.219, -0.219},
         0.438858904406421},
        {Method::MNDO,
         ammonia,
         {1.6171811408347, 1.0362653029352, 1.0323629041952, 1.5602036709678, 0.9196744226571, 0.9216007601098,
          0.9127117983002},
         {-0.0591175896621, -0.0622397253962, -0.3899008544615},
         {0.054, 0.092, 0.428},
         {0.246, 0.294, 1.696},
         1.73918341076408},
        {Method::PM3,
         water,
         {1.7741334351976, 1.2638376904193, 1.3204714279086, 1.9921432700646, 0.8246881250386, 0.8247260513712},
         {-0.2286156960961, -0.2909529217037, -0.0312852603988},
         {0.606, 0.783, 0.084},
         {1.081, 1.387, 0.149},
         1.76519153101069},
        {Method::PM3,
         co,
         {1.8510709574746, 0.7140674670418, 0.6063059279025, 0.606305927893, 1.8556483388966, 1.4328270275232,
          1.4668871766382, 1.4668871766302},
         {-0.2827658788783, -0.1995994439115, -0.199599443909, 0.2142389331157, 0.1512274822006, 0.1512274822019},
         {-0.907, -0.641, -0.641},
         {-0.155, -0.109, -0.109},
         0.218549164606291},
        {Method::PM3,
         ammonia,
         {1.4267270072653, 0.9933133059722, 0.9887605425497, 1.5744774197806, 1.0067207372368, 1.0090273345311,
          1.0009736526643},
         {-0.0696545051107, -0.0804980709437, -0.4664668451288},
         {-0.01, -0.04, -0.023},
         {0.223, 0.229, 1.537},
         1.5694765059516},
    };
    for (const auto& pin : pins)
    {
        SCOPED_TRACE(ATV::semiempirical::nddo_method_name(pin.method));
        SCOPED_TRACE(pin.sites.size());
        cpu::Frame frame(static_cast<int>(pin.sites.size()));
        auto x = frame.span(kAtom_x);
        auto y = frame.span(kAtom_y);
        auto z = frame.span(kAtom_z);
        for (std::size_t a = 0; a < pin.sites.size(); ++a)
        {
            const auto& site = pin.sites[a];
            frame.span(kAtom_atomic_number)[a] = site.number;
            x[a] = site.x;
            y[a] = site.y;
            z[a] = site.z;
        }
        const NDDOSystem system(frame, 0, 1, pin.method);
        const int n = system.n_orbitals;
        ASSERT_EQ(pin.diagonal.size(), static_cast<std::size_t>(n));
        std::vector<double> density(n * (n + 1) / 2);
        for (int i = 0; i < n; ++i)
            density[packed_index(i, i)] = pin.diagonal[i];
        std::vector<double> charges(pin.sites.size());
        atomic_charges_from_packed_density(system, density, charges);
        // Negative control: leave only the s-p entries out.
        const auto point = cpu::semiempirical::internal::nddo_dipole(system, density, charges, x, y, z);
        std::size_t k = 0;
        for (const auto& atom : system.atoms)
        {
            for (int p = atom.first_ao + 1; p <= atom.last_ao; ++p)
                density[packed_index(p, atom.first_ao)] = pin.sp.at(k++);
        }
        ASSERT_EQ(k, pin.sp.size());
        ATV::semiempirical::NDDOResult result;
        result.dipole_debye = cpu::semiempirical::internal::nddo_dipole(system, density, charges, x, y, z);
        // OUT prints 0.001 D steps. AUX retains the unrounded norm.
        for (int j = 0; j < 3; ++j)
        {
            EXPECT_NEAR(point[j], pin.point[j], 6e-4);
            EXPECT_NEAR((*result.dipole_debye)[j], pin.sum[j], 6e-4);
        }
        const auto norm = result.dipole_norm_debye();
        ASSERT_TRUE(norm.has_value());
        EXPECT_NEAR(*norm, pin.norm, 1e-5);
        EXPECT_GT(std::hypot(point[0] - pin.sum[0], point[1] - pin.sum[1], point[2] - pin.sum[2]), .75);
    }
}

TEST(NddoDipole, NddoDipoleDistinguishesNeutralHydrogenPairFromMissingResult)
{
    auto frame = atv_test::semiempirical::make_h2();
    const NDDOSystem system(frame, 0, 1);
    const std::vector<double> density{1, 1, 1};
    std::array<double, 2> charges{};
    atomic_charges_from_packed_density(system, density, charges);
    ATV::semiempirical::NDDOResult result;
    EXPECT_FALSE(result.dipole_norm_debye());
    result.dipole_debye = cpu::semiempirical::internal::nddo_dipole(system, density, charges, frame.span(kAtom_x),
                                                                    frame.span(kAtom_y), frame.span(kAtom_z));
    EXPECT_EQ(result.dipole_debye.value(), Moment{});
    EXPECT_EQ(result.dipole_norm_debye(), 0.);
}
} // namespace
