/// @file tests/cpu/semiempirical/test_dftb3_dispersion.cpp
#include <algorithm>
#include <array>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <vector>

#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_density.h"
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
    method.set_dispersion(DftbD3{periodic, atm, 22 * units::kBohrInAngstrom});
    cpu::FramePairs rows(frame, method.neighbor_cutoff() + .1, cpu::NeighborListMode::Full);
    internal::Dftb3Density density(frame, method, true);
    const double rep = density.prepare_geometry(frame, method, basis_data::k3obHubbardDerivsHa);
    // One charge update at the independent fixed point.
    std::vector<double> q(24);
    std::vector<double> next(24);
    std::ranges::transform(pin.charges, q.begin(), std::negate{});
    density.shift(q);
    density.diagonalize();
    EXPECT_LT(density.populations(q, next), 1e-5);
    const auto bare = density.energy_ev(next, rep);
    density.publish(frame, next, true, false, nullptr);
    const cpu::Frame initial(frame);
    density.apply_dispersion(rows.context(), true);
    EXPECT_LT(density.populations(q, next), 1e-5);
    const auto corrected = density.energy_ev(next, rep);
    EXPECT_NEAR(corrected.total - bare.total, pin.energy, 1e-5);
    EXPECT_EQ(corrected.second, bare.second);
    EXPECT_EQ(corrected.third, bare.third);
    density.publish(frame, next, true, false, nullptr);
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
