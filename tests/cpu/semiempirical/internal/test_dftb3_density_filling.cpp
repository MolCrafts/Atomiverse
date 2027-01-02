/// @file tests/cpu/semiempirical/internal/test_dftb3_density_filling.cpp
/// @brief Molecular 3ob Fermi occupations at zero and finite temperatures.

#include <array>
#include <numeric>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "cpu/semiempirical/internal/dftb3_density_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_test::semiempirical::dftb3;

namespace qm = atv_test::semiempirical;

// DFTB+ 26.1 results.tag, isolated 3ob-3-1 H(s) O(sp), 0 K, SCC 1e-10 e,
// ThirdOrderFull, DampXH 4, H/O derivatives -0.1857/-0.1575 Ha. One shift
// with the negative of gross_atomic_charges [e]. Compare eigenvalues
// (27.211386245988 eV/Ha) and filling [e] for both eight-electron molecules.
// Coordinates in Å times 1.8897261245650618 for Bohr input.
TEST(Dftb3Density, CopyOrbitalEnergiesIncludesVirtualLevelsOfWaterAndHydroxide)
{
    auto check = [](cpu::Frame& frame, int charge, const std::vector<double>& excess,
                    const std::vector<double>& reference_ev) {
        SCOPED_TRACE(charge);
        const DFTB3 method(DftbSkSet::ThreeOb, charge);
        cpu::semiempirical::internal::Dftb3Density density(frame, method, false);
        density.prepare_geometry(frame, method, basis_data::k3obHubbardDerivsHa);
        density.shift(excess);
        density.diagonalize();
        std::vector<double> levels;
        const auto gap = density.copy_orbital_energies(levels);
        const auto filling = density.occupations();
        ASSERT_EQ(levels.size(), reference_ev.size());
        ASSERT_EQ(filling.size(), levels.size());
        for (std::size_t i = 0; i < levels.size(); ++i)
        {
            EXPECT_NEAR(levels[i], reference_ev[i], 1e-5) << "orbital " << i;
            EXPECT_NEAR(filling[i], i < 4 ? 2. : 0., 1e-6) << "orbital " << i;
        }
        ASSERT_TRUE(gap);
        EXPECT_NEAR(*gap, reference_ev[4] - reference_ev[3], 1e-5);
    };
    // O at the origin, H at (.96, 0, 0) and (-.24, .93, 0) Å.
    auto water = qm::make_water();
    check(water, 0, {.708592705569579, -.354333528923179, -.354259176646397},
          {-23.71511947932277, -11.566215176119101, -9.346752110359377, -7.973224647418237, 10.574903596670557,
           16.04263381024633});
    auto hydroxide = qm::make_h2(.97);
    hydroxide.span(kAtom_atomic_number)[0] = 8;
    check(hydroxide, -1, {1.38404103894618, -.384041038946176},
          {-13.671433614258664, -.4996378688688927, 1.712403012003875, 1.7124030120038776, 22.44642271859464});
}

// DFTB+ 26.1 results.tag, isolated 3ob-3-1 H(s) O(sp), ThirdOrderFull,
// DampXH 4, H/O derivatives -0.1857/-0.1575 Ha, SCC 1e-10 e, Fermi k_B T in Ha.
// One density update from the reference gross charges. Units as for the mesh pins.
// Internal energy = 2 extrapolated0_energy - mermin_energy.
TEST(Dftb3Density, PopulationsUseThermalDensityForPolarMolecule)
{
    const DensityResult cold{-110.722190495745,
                             {-.703461959231, .353554036475, .349907922756},
                             {{.749113544646, 2.176550561287, .227920615126},
                              {-.920878408740, -.338247111326, -.008888086820},
                              {.171764864094, -1.838303449961, -.219032528306}}};
    const DensityResult hot{-110.722417644410,
                            {-.703388288182, .353527556872, .349860731310},
                            {{.747327349747, 2.171515585873, .227395127792},
                             {-.918594981457, -.337539515311, -.008881267463},
                             {.171267631710, -1.833976070562, -.218513860330}}};
    for (double temperature : {0., 300., 10000.})
    {
        SCOPED_TRACE(temperature);
        auto frame = qm::make_water();
        units::annotate(frame, "electronic");
        constexpr double xyz[3][3] = {{0., 0., 0.}, {.98, .02, -.03}, {-.26, .96, .12}};
        for (int a = 0; a < 3; ++a)
        {
            frame.span(kAtom_x)[a] = xyz[a][0];
            frame.span(kAtom_y)[a] = xyz[a][1];
            frame.span(kAtom_z)[a] = xyz[a][2];
        }
        const auto& pin = temperature == 10000. ? hot : cold;
        DFTB3 method(DftbSkSet::ThreeOb, temperature);
        cpu::semiempirical::internal::Dftb3Density density(frame, method, true);
        apply_density_map(frame, method, density, pin, true, false, nullptr, nullptr, std::nullopt,
                          temperature == 10000. ? -110.719941708018 : cold.energy);
        pin.expect_energy_and_charges(frame);
        pin.expect_forces(frame);
    }
}

// DFTB+ 26.1 results.tag, isolated 3ob-3-1 H(s), C/O(sp), ThirdOrderFull,
// DampXH 4, published derivatives, SCC 1e-10 e, Fermi 0 K. Coordinates in
// Angstrom times 1.8897261245650618 for Bohr input. Neutral charges are
// stationary by symmetry. Check a single density update without mixing.
TEST(Dftb3Density, DiagonalizeSharesOnlyTheDegenerateFrontierAtZeroTemperature)
{
    const DFTB3 method(DftbSkSet::ThreeOb, 0.);
    auto check = [&](cpu::Frame& frame, const std::vector<double>& filling, double free_ev, double fx, double fy) {
        units::annotate(frame, "electronic");
        cpu::semiempirical::internal::Dftb3Density density(frame, method, true);
        const double repulsion = density.prepare_geometry(frame, method, basis_data::k3obHubbardDerivsHa);
        const std::vector<double> neutral(frame.nlocal());
        std::vector<double> next(neutral.size());
        density.shift(neutral);
        density.diagonalize();
        const auto occ = density.occupations();
        ASSERT_EQ(occ.size(), filling.size());
        for (std::size_t i = 0; i < occ.size(); ++i)
        {
            EXPECT_NEAR(occ[i], filling[i], 1e-5) << "orbital " << i;
        }
        EXPECT_LT(density.populations(neutral, next), 1e-5);
        EXPECT_NEAR(density.energy_ev(next, repulsion).total, free_ev, 1e-5);
        density.publish(frame, next, true, false, nullptr);
        EXPECT_NEAR(frame.span(kAtom_fx)[0], fx, 1e-4);
        EXPECT_NEAR(frame.span(kAtom_fy)[0], fy, 1e-4);
    };

    auto hydrogen = qm::make_h2(12.);
    check(hydrogen, {1., 1.}, -12.985296040154, 0., 0.);
    auto oxygen = qm::make_h2(1.21);
    oxygen.span(kAtom_atomic_number)[0] = oxygen.span(kAtom_atomic_number)[1] = 8;
    check(oxygen, {2., 2., 2., 2., 2., 1., 1., 0.}, -175.475033774800, -.060395580574, 0.);
    cpu::Frame carbon(1);
    carbon.span(kAtom_atomic_number)[0] = 6;
    carbon.span(kAtom_x)[0] = carbon.span(kAtom_y)[0] = carbon.span(kAtom_z)[0] = 0.;
    check(carbon, {2., .666666668348, .666666668348, .666666668348}, -38.054952141418, 0., 0.);

    // Distort the square along y to lift the twofold degeneracy.
    cpu::Frame h4(4);
    for (int i = 0; i < 4; ++i)
    {
        h4.span(kAtom_atomic_number)[i] = 1;
        h4.span(kAtom_x)[i] = i < 2 ? 0. : 1.;
        h4.span(kAtom_y)[i] = i % 2 ? 1. : 0.;
        h4.span(kAtom_z)[i] = 0.;
    }
    check(h4, {2., 1., 1., 0.}, -28.755446546099, -2.783496135387, -2.783496135387);
    h4.span(kAtom_y)[1] = h4.span(kAtom_y)[3] = 1.01;
    check(h4, {2., 2., 0., 0.}, -28.952940017667, 4.432254352338, -9.706102471322);
}

// DFTB+ 26.1, 3ob-3-1, neutral NH2 doublet and CH2 triplet. One charge
// and spin update from the external fixed point (charges.dat shell spins).
// Positions below in angstrom times 1.8897261245650618 for Bohr input.
// ThirdOrderFull, DampXH 4, HubbardDerivs H/C/N = -.1857/-.1492/-.1535 Ha,
// Collinear spin, RelaxTotalSpin=No, PBE W(H) = -.072 Ha, atomic N Wpp = -.026 Ha,
// shell C (ss,sp,ps,pp) = (-.031,-.025,-.025,-.023) Ha. SCC 1e-10 e.
// Fermi width k_B T in Ha. results.tag filling, gross_atomic_charges and
// gross_atomic_spins [e], forces [Ha/Bohr], mermin_energy [Ha] and
// E = 2 extrapolated0_energy - mermin_energy [Ha], S/k_B = (E-F)/(k_B T).
TEST(Dftb3Density, DiagonalizeConservesBothSpinCountsAtFiniteTemperature)
{
    struct Radical
    {
        int z, multiplicity;
        double free_ha, internal_ha, entropy;
        std::array<double, 6> alpha, beta;
        std::array<double, 3> charges, moments;
        std::vector<double> shell_spin;
        std::array<std::array<double, 3>, 3> forces;
    };
    const Radical pins[]{{7,
                          2,
                          -3.07487156627707,
                          -3.03270842595597,
                          1.33140666807127,
                          {.999999999869107, .999997700406061, .999957659661580, .999850332869798, .188855409471368e-3,
                           .545178398203847e-5},
                          {.999998777765952, .986716209404505, .684367705349173, .328917265765902, .403522208187790e-7,
                           .136224778354424e-8},
                          {-.497498894382339, .251768994276827, .245729900105511},
                          {1.05844554802138, -.0280478514600144, -.0303976965613642},
                          {1.05844554802138, -.0280478514600144, -.0303976965613642},
                          {{{.00274932567111789, .0455590283024839, .00639374016502509},
                            {-.0306657371682326, .000874592317634405, .000324759562671115},
                            {.0279164114971147, -.0464336206201183, -.00671849972769621}}}},
                         {6,
                          3,
                          -2.30350676478169,
                          -2.27590154814429,
                          .871703796839662,
                          {.999999998516083, .999998203304594, .999971822281280, .999896550346878, .129244016648379e-3,
                           .418153451643593e-5},
                          {.999665534826423, .862956802279725, .113591003045932, .237866583097358e-1,
                           .148161957301170e-8, .565642506732204e-10},
                          {-.390256247217985, .197979210214575, .192277037003408},
                          {2.00853546674884, -.00458289158234481, -.00395257516649877},
                          {.13817056405339434, 1.8703649026955651, -.004582891582245452, -.003952575166715322},
                          {{{-.0149015285684103, .0187095557989410, .00273111806336676},
                            {.0157904822244851, -.00624301573754946, -.000982466309525344},
                            {-.000888953656074873, -.0124665400613915, -.00174865175384142}}}}};
    for (const auto& pin : pins)
    {
        SCOPED_TRACE(pin.z);
        auto frame = qm::make_water();
        frame.box = cpu::Box{};
        frame.span(kAtom_atomic_number)[0] = pin.z;
        frame.span(kAtom_x)[1] = 1.07;
        frame.span(kAtom_y)[1] = .05;
        frame.span(kAtom_x)[2] = -.53;
        frame.span(kAtom_y)[2] = .97;
        frame.span(kAtom_z)[2] = .14;
        DFTB3 method{DftbSkSet::ThreeOb, 0, pin.multiplicity, 10000.};
        method.set_spin(basis_data::kDftbSpinConstantsPbeHa, pin.z == 6);
        cpu::semiempirical::internal::Dftb3Density density(frame, method, true);
        cpu::FramePairs pairs(frame, 3., cpu::NeighborListMode::Full);
        const auto* list = pairs.context().runtime.md.full_pair_list;
        const double rep = density.prepare_geometry(frame, method, basis_data::k3obHubbardDerivsHa, nullptr, list);
        std::vector<double> input;
        input.reserve(density.population_count());
        for (double q : pin.charges)
            input.push_back(-q);
        input.insert(input.end(), pin.shell_spin.begin(), pin.shell_spin.end());
        ASSERT_EQ(input.size(), density.population_count());
        density.shift(input);
        density.diagonalize();
        const auto alpha = density.occupations();
        const auto beta = density.beta_occupations();
        ASSERT_EQ(alpha.size(), pin.alpha.size());
        ASSERT_EQ(beta.size(), pin.beta.size());
        EXPECT_NEAR(std::accumulate(alpha.begin(), alpha.end(), 0.), 4., 1e-12);
        EXPECT_NEAR(std::accumulate(beta.begin(), beta.end(), 0.), 5. - pin.multiplicity, 1e-12);
        for (std::size_t i = 0; i < alpha.size(); ++i)
        {
            EXPECT_NEAR(alpha[i], pin.alpha[i], 1e-5) << i;
            EXPECT_NEAR(beta[i], pin.beta[i], 1e-5) << i;
        }
        std::vector<double> next(input.size());
        std::vector<double> moments;
        EXPECT_LT(density.populations(input, next), 1e-4);
        const double magnetic = density.spin_energy(next, moments);
        next.resize(pin.charges.size());
        const auto energy = density.energy_ev(next, rep);
        EXPECT_NEAR(energy.total + magnetic, pin.free_ha * units::kHartreeInEv, 1e-4);
        EXPECT_NEAR(energy.internal + magnetic, pin.internal_ha * units::kHartreeInEv, 1e-4);
        EXPECT_NEAR(energy.entropy, pin.entropy, 1e-5);
        density.publish(frame, next, true, false, nullptr, nullptr, list);
        for (std::size_t i = 0; i < pin.charges.size(); ++i)
        {
            EXPECT_NEAR(frame.span(kAtom_charge)[i], pin.charges[i], 1e-4);
            EXPECT_NEAR(moments[i], pin.moments[i], 1e-4);
            std::size_t axis = 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                EXPECT_NEAR(frame.span(key)[i], pin.forces[i][axis] * units::kHartreePerBohrInEvPerAngstrom, 1e-3);
                ++axis;
            }
        }
    }
}
