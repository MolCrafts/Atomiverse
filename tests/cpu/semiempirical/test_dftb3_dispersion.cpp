/// @file tests/cpu/semiempirical/test_dftb3_dispersion.cpp
#include <algorithm>
#include <array>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <optional>
#include <vector>

#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_density.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_dispersion.h"
#include "atomiverse/cpu/units/frame.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace
{
// DFTB+ 26.1, 3ob-3-1, ThirdOrderFull, HCorrection Damping exponent 4,
// published Hubbard derivatives, neutral 0 K, SCC 1e-10 e, Gamma, Ewald 1e-13.
// DftD3 BeckeJohnson (s6, s8, a1, a2) = (1, .5883, .5719, 3.6017 Bohr),
// Cutoff = CutoffCN = 22 Bohr, Threebody No then Yes. Stacked uracil
// first isolated then periodic. Input in Å times 1.8897261245650618.
// results.tag mermin_energy and forces minus the undispersed values
// (27.211386245988 eV/Ha) and gross_atomic_charges (unchanged).
struct Pin
{
    double energy;
    std::array<double, 24> charges;
    std::array<std::array<double, 3>, 24> forces;
    void read(atv_test::Reference& in) { in(energy, charges, forces); }
};

void check_stack(bool periodic, bool atm, const Pin& pin)
{
    cpu::Frame frame(24);
    units::annotate(frame, "electronic");
    if (periodic)
        frame.box = cpu::Box(Mat3::diagonal(7.5, 6.63, 7.07));
    constexpr int species[]{7, 6, 7, 6, 6, 6, 8, 8, 1, 1, 1, 1};
    constexpr double xy[][2]{{1.36, 0},    {.69, 1.20},  {-.68, 1.19}, {-1.4, .01},   {-.64, -1.22},  {.70, -1.17},
                             {1.30, 2.25}, {-2.62, .03}, {2.37, .02},  {-1.17, 2.08}, {-1.21, -2.15}, {1.28, -2.08}};
    for (int i = 0; i < 24; ++i)
    {
        const int layer = i / 12;
        frame.span(kAtom_atomic_number)[i] = species[i % 12];
        frame.span(kAtom_x)[i] = 3.5 + .55 * layer + (1 - 2 * layer) * xy[i % 12][0];
        frame.span(kAtom_y)[i] = 3. + .25 * layer + (1 - 2 * layer) * xy[i % 12][1];
        frame.span(kAtom_z)[i] = 1.42 + 3.36 * layer;
    }
    DFTB3 method(DftbSkSet::ThreeOb, periodic ? DftbBoundary::lattice : DftbBoundary::cluster);
    const double lattice_reach = method.neighbor_cutoff();
    method.set_dispersion(DftbD3{periodic, atm, 22 * units::kBohrInAngstrom});
    const double reach = std::max(lattice_reach, method.neighbor_cutoff());
    cpu::FramePairs rows(frame, reach + .1, cpu::NeighborListMode::Full);
    std::optional<internal::DftbImages> images;
    if (periodic)
        images.emplace(rows.context(), reach, units::kAngstromInBohr);
    const auto* list = images ? &*images : nullptr;
    internal::Dftb3Density density(frame, method, true);
    const double rep = density.prepare_geometry(frame, method, basis_data::k3obHubbardDerivsHa, list);
    // One charge update at the independent fixed point.
    std::vector<double> q(24);
    std::vector<double> next(24);
    std::ranges::transform(pin.charges, q.begin(), std::negate{});
    density.shift(q);
    density.diagonalize();
    EXPECT_LT(density.populations(q, next), 1e-5);
    const auto bare = density.energy_ev(next, rep);
    std::array<double, 6> bare_stress{};
    density.publish(frame, next, true, false, list, periodic ? &bare_stress : nullptr);
    const cpu::Frame initial(frame);
    density.apply_dispersion(rows.context(), true);
    EXPECT_LT(density.populations(q, next), 1e-5);
    const auto corrected = density.energy_ev(next, rep);
    EXPECT_NEAR(corrected.total - bare.total, pin.energy, 1e-5);
    EXPECT_EQ(corrected.second, bare.second);
    EXPECT_EQ(corrected.third, bare.third);
    std::array<double, 6> stress{};
    density.publish(frame, next, true, false, list, periodic ? &stress : nullptr);
    if (periodic)
    {
        // DFTB+ 26.1 results.tag stress increments for the crystal above.
        // Ha/Bohr^3 to eV/Å³, tensor components xx, yy, zz, xy, xz, yz.
        constexpr double delta[2][6]{
            {-.00261697119966, -.00300943127200, -.00476953013164, .00003081239710, -.00002408295763, -.00000381795939},
            {-.00245789656261, -.00280397384277, -.00460422872415, .00003021312603, -.00002392919405,
             -.00000339458909}};
        for (std::size_t i = 0; i < stress.size(); ++i)
        {
            EXPECT_NEAR(stress[i] - bare_stress[i], delta[atm][i], 1e-5) << i;
            EXPECT_NEAR(frame.meta.get(kStress)[i], stress[i] * frame.box.volume(), 1e-12);
        }
    }
    for (int i = 0; i < 24; ++i)
    {
        EXPECT_EQ(initial.span(kAtom_charge)[i], frame.span(kAtom_charge)[i]);
        EXPECT_NEAR(frame.span(kAtom_charge)[i], pin.charges[i], 1e-5);
        int axis = 0;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            EXPECT_NEAR(frame.span(key)[i] - initial.span(key)[i], pin.forces[i][axis], 1e-4) << i << " axis " << axis;
            ++axis;
        }
    }
}
} // namespace

TEST(Dftb3Density, ApplyDispersionMatchesUracilStackAndCrystal)
{
    const auto pins = atv_test::Reference::load<std::array<Pin, 4>>("dftb3_d3");
    check_stack(false, false, pins[0]);
    check_stack(false, true, pins[1]);
    check_stack(true, false, pins[2]);
    check_stack(true, true, pins[3]);
}

TEST(Dftb3Dispersion, EvaluateIncludesSelfImagesAtCutoff)
{
    // DFTB+ 26.1, 3ob-3-1, neutral H2 at Gamma, ThirdOrderFull, H derivative
    // -0.1857 Ha, damping exponent 4, SCC 1e-10 e, Ewald 1e-13. Orthorhombic
    // cell (7, 16, 18) Bohr, H atoms on x at shift and shift + 1.375 Bohr.
    // DftD3 BJ parameters as above, Cutoff = CutoffCN. Differences in
    // results.tag mermin_energy [eV] and forces [eV/A] from the bare crystal.
    // Both images at +/-7 Bohr belong to the sum even after translation.
    constexpr double b = units::kAngstromInBohr;
    constexpr std::array species{1, 1};
    for (double shift : {0., .75})
    {
        auto frame = atv_test::semiempirical::make_h2();
        frame.box = cpu::Box(Mat3::diagonal(7 / b, 16 / b, 18 / b));
        frame.span(kAtom_x)[0] = shift / b;
        frame.span(kAtom_x)[1] = (shift + 1.375) / b;
        cpu::FramePairs rows(frame, 7.1 / b, cpu::NeighborListMode::Full);
        for (double cutoff : {6.999999, 7., 7.000001})
        {
            for (bool atm : {false, true})
            {
                SCOPED_TRACE(::testing::Message() << "shift " << shift << " cutoff " << cutoff << " ATM " << atm);
                internal::Dftb3Dispersion d3(frame, DftbD3{true, atm, cutoff / b}, 1.);
                const auto& correction = d3.evaluate(rows.context(), species, true);
                const double energy = cutoff < 7 ? -0.00509579461049 : (atm ? -0.00642501105414 : -0.00642342072449);
                const double fx = cutoff < 7 ? -0.00346406594358 : (atm ? -0.00389581680022 : -0.00389119958896);
                EXPECT_NEAR(correction.energy * units::kHartreeInEv, energy, 1e-5);
                EXPECT_NEAR(correction.forces[0][0] * units::kHartreePerBohrInEvPerAngstrom, fx, 1e-4);
                EXPECT_NEAR(correction.forces[1][0] * units::kHartreePerBohrInEvPerAngstrom, -fx, 1e-4);
            }
        }
    }
}

TEST(DFTB3, CalcForcesKeepsSelfImagesOnCellFace)
{
    // The same DFTB+ 26.1 H2 crystal as above. The standalone calculation
    // constructs its own list. An atom at x = 0 must have the same two
    // self-images at 7 Bohr as one translated into the cell.
    constexpr double b = units::kAngstromInBohr;
    DFTB3 method(DftbSkSet::ThreeOb, DftbBoundary::lattice);
    method.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    method.set_convergence(1e-10);
    method.set_max_iter(1); // Symmetry fixes the H2 charges at zero.
    auto frame = atv_test::semiempirical::make_h2();
    units::annotate(frame, "electronic");
    frame.box = cpu::Box(Mat3::diagonal(7 / b, 16 / b, 18 / b));
    for (double cutoff : {6.999999, 7., 7.000001})
    {
        for (bool atm : {false, true})
        {
            SCOPED_TRACE(::testing::Message() << "cutoff " << cutoff << " ATM " << atm);
            method.set_dispersion(DftbD3{true, atm, cutoff / b});
            const auto evaluate = [&](double shift) {
                frame.span(kAtom_x)[0] = shift / b;
                frame.span(kAtom_x)[1] = (shift + 1.375) / b;
                method.calc_forces(frame);
                return std::array{method.last_energy(), frame.span(kAtom_fx)[0], frame.span(kAtom_fx)[1]};
            };
            const auto inside = evaluate(.75);
            const auto face = evaluate(0.);
            EXPECT_NEAR(face[0], inside[0], 1e-5);
            EXPECT_NEAR(face[1], inside[1], 1e-4);
            EXPECT_NEAR(face[2], inside[2], 1e-4);
        }
    }
}

TEST(DFTB3, CalcStressIncludesDispersionAndPreservesForces)
{
    // DFTB+ 26.1 results.tag stress increments [eV/Å³], same 3ob and
    // BJ parameters as above, Cutoff = CutoffCN = 13 Bohr. Gamma H2
    // with positions and lattice vectors in Bohr. Symmetry fixes q = 0.
    constexpr double delta[2][6]{
        {-.00062288927656, -.00060935634518, -.00040847045804, .00009742804880, .00007816034567, .00004789703687},
        {-.00060571984862, -.00059292383732, -.00038677989630, .00010014798649, .00008066917141, .00004930266538}};
    auto frame = atv_test::semiempirical::make_h2();
    units::annotate(frame, "electronic");
    auto cell = Mat3::diagonal(5.5, 6.5, 7.5);
    cell(0, 1) = 1.3;
    cell(0, 2) = -1.6;
    cell(1, 2) = 2.2;
    frame.box = cpu::Box(cell * units::kBohrInAngstrom);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_x)[i] = (.25 + i) * units::kBohrInAngstrom;
        frame.span(kAtom_y)[i] = (.50 + .8 * i) * units::kBohrInAngstrom;
        frame.span(kAtom_z)[i] = (.75 + .6 * i) * units::kBohrInAngstrom;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            frame.span(key)[i] = 42. + i;
    }
    DFTB3 method(DftbSkSet::ThreeOb, DftbBoundary::lattice);
    method.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    method.set_convergence(1e-10);
    method.set_max_iter(1);
    const auto bare = method.calc_stress(frame);
    for (bool atm : {false, true})
    {
        method.set_dispersion(DftbD3{true, atm, 13 * units::kBohrInAngstrom});
        const auto stress = method.calc_stress(frame);
        for (std::size_t i = 0; i < stress.size(); ++i)
        {
            EXPECT_NEAR(stress[i] - bare[i], delta[atm][i], 1e-5) << i;
            EXPECT_NEAR(frame.meta.get(kStress)[i], stress[i] * frame.box.volume(), 1e-12);
        }
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            EXPECT_EQ(frame.span(key)[0], 42.);
            EXPECT_EQ(frame.span(key)[1], 43.);
        }
    }
}

TEST(DFTB3, SetDispersionValidatesBoundaryAndDamping)
{
    DFTB3 mixed(DftbSkSet::MioSketch);
    EXPECT_THROW(mixed.set_dispersion(DftbD3{true}), std::invalid_argument);
    DFTB3 method(DftbSkSet::ThreeOb);
    EXPECT_THROW(method.set_dispersion(DftbD3{true}), std::invalid_argument);
    EXPECT_THROW(method.set_dispersion(DftbD3{.cutoff = 0}), std::invalid_argument);
    EXPECT_THROW(method.set_dispersion(DftbD3{.a2 = std::numeric_limits<double>::infinity()}), std::invalid_argument);
    method.set_dispersion(DftbD3{});
    auto frame = atv_test::semiempirical::make_water();
    internal::Dftb3Density density(frame, method, true);
    cpu::Context ctx;
    EXPECT_THROW(density.apply_dispersion({ctx, frame}, true), std::runtime_error);
    method.set_dispersion(std::nullopt);
    EXPECT_EQ(method.as_neighbor_consumer(), nullptr);
}
