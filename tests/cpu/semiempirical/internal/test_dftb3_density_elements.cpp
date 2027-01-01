/// @brief One full third-order update with phosphorus and sulfur d orbitals.
#include <array>
#include <vector>

#include <gtest/gtest.h>

#include "cpu/semiempirical/internal/dftb3_density_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_test::semiempirical::dftb3;

// DFTB+ 26.1 results.tag, 3ob-3-1, ThirdOrderFull, Damping 4, 0 K,
// neutral, Broyden 0.65, SCC 1e-10 e. H(s), C/O(p), P/S(d), U' [Ha]
// H -.1857, C -.1492, O -.1575, P -.14, S -.11. Coordinates below in
// Angstrom times 1.8897261245650618 Bohr/Angstrom. Convert mermin_energy,
// gross_atomic_charges, forces and stress using 27.211386245988 eV/Ha.
// At stationarity the derivative of total energy under a common scale
// on all U' equals E3. Central differences at 1 +/- 1e-4 and half that
// step agree to 1e-6 eV. Allow 1e-5 eV and 1e-5 e for SCC and printing,
// 1e-4 eV/Angstrom and 1e-5 eV/Angstrom^3 for the SK derivative stencil.
TEST(Dftb3Density, PopulationsAndForcesMatchPhosphorusAndSulfur)
{
    using Triple = std::array<double, 3>;
    auto rotate = [](const Triple& r) -> Triple {
        const auto& [x, y, z] = r;
        return {(x + 2 * y + 2 * z) / 3, (2 * x + y - 2 * z) / 3, (-2 * x + 2 * y - z) / 3};
    };
    auto check = [&](const std::vector<int>& species, std::vector<Triple> xyz, double cubic, DensityResult pin,
                     const std::array<double, 9>& tensor = {}, int points = 0) {
        SCOPED_TRACE(pin.energy);
        cpu::Frame frame(static_cast<int>(species.size()));
        units::annotate(frame, "electronic");
        if (points)
            frame.box = cpu::Box(Mat3::diagonal(13., 14., 15.) * units::kBohrInAngstrom);
        for (int orientation = 0; orientation < (points ? 1 : 2); ++orientation)
        {
            SCOPED_TRACE(orientation);
            for (std::size_t a = 0; a < species.size(); ++a)
            {
                if (orientation)
                {
                    xyz[a] = rotate(xyz[a]);
                    pin.forces[a] = rotate(pin.forces[a]);
                }
                frame.span(kAtom_atomic_number)[a] = species[a];
                frame.span(kAtom_tag)[a] = static_cast<TagInt>(a + 1);
                frame.span(kAtom_x)[a] = xyz[a][0];
                frame.span(kAtom_y)[a] = xyz[a][1];
                frame.span(kAtom_z)[a] = xyz[a][2];
            }
            std::array<double, 6> stress{};
            update_density(frame, electronic::MonkhorstPack{{points ? points : 1, 1, 1}}, pin, true, nullptr,
                           points ? &stress : nullptr, points ? DftbBoundary::lattice : DftbBoundary::cluster, 0,
                           DftbThirdOrder::full, cubic);
            pin.expect_energy_and_charges(frame);
            pin.expect_forces(frame);
            if (points)
            {
                constexpr int voigt[]{0, 3, 4, 3, 1, 5, 4, 5, 2};
                for (int i = 0; i < 9; ++i)
                    EXPECT_NEAR(stress[voigt[i]], tensor[i], 1e-5);
            }
        }
    };
    // Phosphine, dimethyl sulfide and O,O,O-trihydrogen phosphorothioate.
    check({15, 1, 1, 1}, {{0, 0, 0}, {0, 0, 1.43}, {1.41, 0.02, -0.13}, {-0.16, 1.38, -0.17}}, -0.00011485383311083,
          {-79.386620195533,
           {-0.10207694526239, 0.031698613659814, 0.033120808522877, 0.0372575230797},
           {{0.079016243598827, -0.37931999668509, 0.2615070490877},
            {-0.051334177761752, 0.024141808384846, -0.19312027795755},
            {0.088153571297107, -0.064497830963741, -0.0484825896991},
            {-0.11583563713418, 0.41967601926399, -0.01990418143105}}});
    check({6, 16, 6, 1, 1, 1, 1, 1, 1},
          {{1.81, 0.03, -0.06},
           {0, 0, 0},
           {-0.32, 1.79, 0.02},
           {2.19, 1.01, 0.23},
           {2.13, -0.67, 0.71},
           {2.14, -0.28, -1.05},
           {0.62, 2.32, 0.12},
           {-0.87, 2.02, 0.93},
           {-0.91, 1.96, -0.89}},
          -0.0033434400847909,
          {-220.60109630645,
           {-0.18916180053564, -0.13513579704417, -0.19613893396891, 0.085449218159966, 0.082388223743193,
            0.086658715418083, 0.091542403672634, 0.082381580303146, 0.092016390251709},
           {{0.16299130914325, -0.46736079777329, 0.47334049794007},
            {-0.17954630797849, -0.20511316726051, 0.12868992234785},
            {-0.61716116975723, -0.32356471736268, 0.1175187557405},
            {0.0090437084613067, -0.06465735959263, -0.27326535885177},
            {0.41078748472565, -0.13291821858565, -0.26062105176049},
            {0.31465725017256, 0.084067216745619, 0.10485362401161},
            {-0.01229916696143, 0.20453076675406, -0.51455321538682},
            {-0.36189767203994, 0.15670468276698, -0.18047012119397},
            {0.27342456423432, 0.74831159430809, 0.40450694715301}}});
    check({8, 15, 16, 8, 8, 1, 1, 1},
          {{1.43, 0.68, 0.02},
           {0, 0, 0},
           {0.04, -1.04, 1.57},
           {-1.44, 0.72, -0.04},
           {0.03, -0.91, -1.31},
           {1.37, 1.64, 0.15},
           {-1.69, 1.2, 0.76},
           {0.13, -1.87, -1.15}},
          -0.056130368477625,
          {-418.01590690087,
           {-0.48333419596674, 1.1366152469222, -0.72963715798864, -0.51951629324737, -0.53686294649476,
            0.35845014211981, 0.38020539341112, 0.39407981124438},
           {{-0.84797339186593, 2.4440682544344, -1.0919750453244},
            {-0.43843660168598, -2.5413997659746, 0.37054303231764},
            {-0.29913458126482, -1.3497219354232, 1.9047310459498},
            {1.2822910754919, 0.93657994361684, -0.93336251402253},
            {-0.16704312420473, 0.19952986697425, 0.043090827406474},
            {0.77817121993722, -0.19188789647949, -0.059174036694324},
            {-0.19383094902168, -0.091088459169346, -0.018114370686675},
            {-0.11404364738596, 0.59391999202123, -0.21573893894603}}});
    // The last molecule in a 13 x 14 x 15 Bohr cell at Gamma and at (+/-1/4, 0, 0).
    check({8, 15, 16, 8, 8, 1, 1, 1},
          {{1.43, 0.68, 0.02},
           {0, 0, 0},
           {0.04, -1.04, 1.57},
           {-1.44, 0.72, -0.04},
           {0.03, -0.91, -1.31},
           {1.37, 1.64, 0.15},
           {-1.69, 1.2, 0.76},
           {0.13, -1.87, -1.15}},
          -0.051845854045496,
          {-418.05762972382,
           {-0.48347124038777, 1.1407469244932, -0.74945741452994, -0.51428512567075, -0.52357601396563,
            0.36099852545441, 0.38274280626086, 0.38630153834557},
           {{-0.87045116450453, 2.3959297227966, -1.036959311553},
            {-0.52077349531286, -2.3317213108471, 0.076989993835566},
            {-0.26907716686963, -1.5326983224384, 1.9906639257074},
            {1.3840480132208, 0.86349465991059, -0.90260214283797},
            {-0.16246329717277, 0.17563216751515, 0.21696128926856},
            {0.75728082621123, -0.17181567137057, -0.05294200456888},
            {-0.1971954746649, -0.070337150278985, 0.0030421419883794},
            {-0.12136824090735, 0.67151590471274, -0.29515389184007}}},
          {-0.0042613547080192, 0.0050442024570103, -0.00046575317691221, 0.0050442024039208, 0.0047400187610154,
           -0.0084031924126062, -0.00046575322561953, -0.0084031923382387, 0.0078410119768063},
          1);
    check({8, 15, 16, 8, 8, 1, 1, 1},
          {{1.43, 0.68, 0.02},
           {0, 0, 0},
           {0.04, -1.04, 1.57},
           {-1.44, 0.72, -0.04},
           {0.03, -0.91, -1.31},
           {1.37, 1.64, 0.15},
           {-1.69, 1.2, 0.76},
           {0.13, -1.87, -1.15}},
          -0.051865487193936,
          {-418.05941130844,
           {-0.48342066100291, 1.1406860674441, -0.74948697738068, -0.51423044466261, -0.52358893175036,
            0.36100349799755, 0.38273919326863, 0.38629825608629},
           {{-0.86361480278957, 2.3962177571329, -1.0371522720008},
            {-0.5207010265797, -2.3313003983046, 0.076914834770486},
            {-0.26897883601497, -1.532688271619, 1.9904433387021},
            {1.3792395185182, 0.86369811768982, -0.90263662066375},
            {-0.16254305099968, 0.17537123323004, 0.21718679939957},
            {0.75708978747613, -0.17182878641654, -0.052849643826699},
            {-0.19924228194047, -0.070753433784528, 0.0032613952262523},
            {-0.12124930766997, 0.67128378207191, -0.29516783160713}}},
          {-0.0043507532054699, 0.0050402893710663, -0.00046852569910449, 0.0050402893161535, 0.0047414432333245,
           -0.0084024235809979, -0.00046852575010255, -0.0084024235066353, 0.0078399482281798},
          2);
}

TEST(Dftb3Density, PrepareGeometryRequiresPeriodicImagesForDShells)
{
    cpu::Frame frame(1);
    units::annotate(frame, "electronic");
    frame.span(kAtom_atomic_number)[0] = 16;
    frame.box = cpu::Box::cubic(7.);
    DFTB3 method{DftbSkSet::ThreeOb, DftbBoundary::lattice};
    cpu::semiempirical::internal::Dftb3Density density(frame, method, false);
    EXPECT_THROW(density.prepare_geometry(frame, method, basis_data::k3obHubbardDerivsHa), std::runtime_error);
}
