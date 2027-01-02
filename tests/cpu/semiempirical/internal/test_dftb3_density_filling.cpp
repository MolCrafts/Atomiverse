/// @file tests/cpu/semiempirical/internal/test_dftb3_density_filling.cpp
/// @brief Molecular 3ob Fermi occupations at zero and finite temperatures.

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
