/// @file tests/cpu/semiempirical/test_dftb2_onsite.cpp
#include "../../../src/cpu/semiempirical/dftb2_onsite.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/frame.h"
#include "support/reference.h"
#include <algorithm>
#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace ATV::cpu::semiempirical;
using ATV::cpu::linalg::RealMatrix;
using internal::dftb2::OnsiteBlocks;

// A single N atom. With K_sp=2 and K_pp=3 Ha the neutral populations
// are (2,1,1,1) and T_ij=K_ij B_ij off the diagonal.
struct NitrogenBlock
{
    const std::array<int, 2> offsets{0, 4};
    OnsiteBlocks blocks;
    std::array<double, 1> dq{};
    RealMatrix density = RealMatrix::from_shape({4, 4});
    RealMatrix overlap = RealMatrix::from_shape({4, 4});

    NitrogenBlock()
    {
        const DftbOnsiteIntegral nitrogen{7, {0, 1, 1, 1}, {0, 1, 1, 2}};
        blocks.prepare(std::array{7}, std::span{&nitrogen, 1});
        blocks.seed(dq);
        density.fill(0.);
        overlap.fill(0.);
        for (int i = 0; i < 4; ++i)
        {
            density(i, i) = i == 0 ? 2. : 1.;
            overlap(i, i) = 1.;
        }
    }
};

TEST(OnsiteBlocks, PrepareCountsPackedWaterPopulations)
{
    OnsiteBlocks blocks;
    const DftbOnsiteIntegral oxygen{8, {0, 1, 1, 1}, {0, 1, 1, 2}};
    const DftbOnsiteIntegral hydrogen{1, {0}, {0}};
    blocks.prepare(std::array{8, 1, 1}, std::array{oxygen, hydrogen});
    // One symmetric 4-by-4 block and two scalars.
    EXPECT_EQ(blocks.packed_size(), 12U);
}

TEST(OnsiteBlocks, PopulationsBoundsAtomicChargeLoss)
{
    NitrogenBlock atom;
    // The s and p changes partly cancel. The net change is -1/2 - 1/4 + 1/8.
    atom.density(0, 0) = 1.5;
    atom.density(1, 1) = 0.75;
    atom.density(2, 2) = 1.125;
    EXPECT_DOUBLE_EQ(atom.blocks.populations(atom.density, atom.overlap, atom.offsets), 0.625);
}

TEST(OnsiteBlocks, PopulationsDetectsCoherenceWithUnchangedTrace)
{
    NitrogenBlock atom;
    // PS_sp = 1/2, SP_sp = 1/4, so the symmetrized population is 3/8.
    atom.overlap(0, 1) = atom.overlap(1, 0) = 0.25;
    EXPECT_DOUBLE_EQ(atom.blocks.populations(atom.density, atom.overlap, atom.offsets), 0.375);
    atom.blocks.update(atom.dq, nullptr);
    EXPECT_DOUBLE_EQ(atom.dq[0], 0.);
}

TEST(OnsiteBlocks, EnergyRemovesSphericalShell)
{
    NitrogenBlock atom;
    atom.density(1, 1) = atom.density(2, 2) = atom.density(3, 3) = 1.25;
    EXPECT_DOUBLE_EQ(atom.blocks.populations(atom.density, atom.overlap, atom.offsets), 0.75);
    atom.blocks.update(atom.dq, nullptr);
    EXPECT_DOUBLE_EQ(atom.dq[0], 0.75);
    EXPECT_DOUBLE_EQ(atom.blocks.energy(), 0.);
}

TEST(OnsiteBlocks, EnergyCountsBothOffDiagonalEntries)
{
    NitrogenBlock atom;
    // p deviations (+1/2,0,-1/2) give 3/4 Ha. The sp and pp
    // coherences add 2*(1/4)^2 + 3*(1/2)^2 Ha.
    atom.density(1, 1) = 1.5;
    atom.density(3, 3) = 0.5;
    atom.density(0, 2) = atom.density(2, 0) = 0.25;
    atom.density(1, 2) = atom.density(2, 1) = 0.5;
    atom.blocks.populations(atom.density, atom.overlap, atom.offsets);
    atom.blocks.update(atom.dq, nullptr);
    EXPECT_NEAR(atom.blocks.energy(), 1.625 * ATV::units::kHartreeInEv, 1e-12);
}

TEST(OnsiteBlocks, EnergyProjectsFractionalPopulationsAtFixedCharge)
{
    NitrogenBlock atom;
    // Transfer 3/8 e from s to p. The p mean is 9/8 e, with deviations
    // (+1/4, 0, -1/4) and sp coherence 1/8 e. The trace stays at 5 e.
    atom.density(0, 0) = 1.625;
    atom.density(1, 1) = 1.375;
    atom.density(2, 2) = 1.125;
    atom.density(3, 3) = 0.875;
    atom.density(0, 2) = atom.density(2, 0) = 0.125;
    EXPECT_DOUBLE_EQ(atom.blocks.populations(atom.density, atom.overlap, atom.offsets), 0.375);
    atom.blocks.update(atom.dq, nullptr);
    EXPECT_DOUBLE_EQ(atom.dq[0], 0.);
    // 3*(1/4)^2 + 2*(1/8)^2 Ha. A charge-only seed loses both contributions.
    EXPECT_NEAR(atom.blocks.energy(), 0.21875 * ATV::units::kHartreeInEv, 1e-12);
    atom.blocks.seed(atom.dq);
    EXPECT_DOUBLE_EQ(atom.blocks.energy(), 0.);
}

TEST(OnsiteBlocks, AddShiftContractsBothEndpoints)
{
    NitrogenBlock atom;
    atom.density(0, 1) = atom.density(1, 0) = 0.25;
    atom.blocks.populations(atom.density, atom.overlap, atom.offsets);
    atom.blocks.update(atom.dq, nullptr);
    auto target = atom.overlap;
    target.fill(0.);
    atom.blocks.add_shift(atom.overlap, atom.offsets, 0.5, target);
    const double t = 0.5 * ATV::units::kHartreeInEv;
    EXPECT_DOUBLE_EQ(target(0, 1), t);
    EXPECT_DOUBLE_EQ(target(1, 0), t);
    // Per spin -{T,P}/4 has sp = -3T_sp/4 and ss = -T_sp/8.
    target.fill(0.);
    atom.blocks.add_shift(atom.density, atom.offsets, -0.25, target);
    EXPECT_DOUBLE_EQ(target(0, 1), -0.75 * t);
    EXPECT_DOUBLE_EQ(target(0, 0), -t / 8);
}

TEST(OnsiteBlocks, EnergyResolvesSpinAtFixedTotalDensity)
{
    NitrogenBlock atom;
    const DftbOnsiteIntegral nitrogen{7, {0, 1, 1, 1}, {0, 1, 1, 2}};
    atom.blocks.prepare(std::array{7}, std::span{&nitrogen, 1}, {}, false, true, true);
    std::array<double, 3> sites{}; // excess, s spin, p spin
    atom.blocks.seed(sites);
    auto& alpha = atom.density;
    for (int i = 0; i < 4; ++i)
        alpha(i, i) *= 0.5;
    auto beta = alpha;
    alpha(1, 1) += 0.25;
    beta(1, 1) -= 0.25;
    alpha(2, 2) += 0.25;
    beta(2, 2) -= 0.25;
    // Total density is spherical. Spin changes by (1/2, 1/2, 0) e.
    EXPECT_DOUBLE_EQ(atom.blocks.populations(alpha, atom.overlap, atom.offsets, &beta), 1.);
    atom.blocks.update(sites, nullptr);
    EXPECT_EQ(sites, (std::array<double, 3>{0., 0., 1.}));
    // Projected spin (1/6, 1/6, -1/3) e with K_pp = -1 Ha.
    EXPECT_NEAR(atom.blocks.energy(), -ATV::units::kHartreeInEv / 12, 1e-12);
    for (bool down : {false, true})
    {
        auto shift = atom.overlap;
        shift.fill(0.);
        atom.blocks.add_shift(atom.overlap, atom.offsets, 0.5, shift, down);
        EXPECT_NEAR(shift(3, 3), (down ? -1. : 1.) * ATV::units::kHartreeInEv / 3, 1e-12);
    }
}

TEST(DFTB2, SetOnsiteCorrectionKeepsTableOnMove)
{
    DFTB2 model{DftbSkSet::MioSketch, DftbBoundary::cluster};
    model.set_onsite_correction(std::vector<DftbOnsiteIntegral>{{1, {0}, {0}}});
    DFTB2 moved{std::move(model)};
    ASSERT_TRUE(moved.onsite_correction());
    EXPECT_EQ(moved.onsite_correction()->at(0).z, 1);
    EXPECT_FALSE(moved.provides_system_stress());
    moved.set_onsite_correction(std::nullopt);
    EXPECT_TRUE(moved.provides_system_stress());
}

using Integrals = std::vector<DftbOnsiteIntegral>;

TEST(DFTB2, SetOnsiteCorrectionRejectsInvalidRowsBeforeReplacement)
{
    const DftbOnsiteIntegral hydrogen{1, {0}, {0}};
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    method.set_onsite_correction(Integrals{hydrogen});
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const auto& bad : std::vector<Integrals>{{},
                                                  {hydrogen, hydrogen},
                                                  {{2, {0}, {0}}},
                                                  {{1, {1}, {0}}},
                                                  {{1, {0}, {}}},
                                                  {{8, {0, 1, 1, 0}, {0, 1, 2, 0}}},
                                                  {{7, {0, 1, 1, nan}, {0, 0, 0, 0}}},
                                                  {{6, {0, 0, 0}, {0, 0, 0, 0}}}})
    {
        EXPECT_THROW(method.set_onsite_correction(bad), std::invalid_argument);
        ASSERT_TRUE(method.onsite_correction());
        ASSERT_EQ(method.onsite_correction()->size(), 1U);
        EXPECT_EQ(method.onsite_correction()->front().z, 1);
        EXPECT_EQ(method.onsite_correction()->front().uu_ha, hydrogen.uu_ha);
        EXPECT_EQ(method.onsite_correction()->front().ud_ha, hydrogen.ud_ha);
    }
}

TEST(DFTB2, SetOnsiteCorrectionRejectsIncompatibleReferences)
{
    const Integrals rows{{1, {0}, {0}}};
    DFTB2 charged{DftbSkSet::MioSketch, DftbBoundary::lattice, 1};
    DFTB2 thermal{DftbSkSet::MioSketch, DftbBoundary::lattice, 0, 1, 300};
    DFTB2 spin{DftbSkSet::MioSketch, DftbBoundary::lattice, 0, 3};
    DFTB2 threeob{DftbSkSet::ThreeOb, DftbBoundary::cluster};
    DFTB2 triplet{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 3};
    DFTB2 hot_triplet{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 3, 20000};
    EXPECT_NO_THROW(triplet.set_onsite_correction(rows));
    for (auto* method : {&charged, &thermal, &spin, &threeob, &hot_triplet})
        EXPECT_THROW(method->set_onsite_correction(rows), std::invalid_argument);
}

TEST(DFTB2, SetOnsiteCorrectionRequiresGammaInEitherOrder)
{
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::lattice};
    const Integrals rows{{1, {0}, {0}}};
    const ATV::electronic::MonkhorstPack mesh{.mesh = {3, 1, 1}};
    method.set_k_points(mesh);
    EXPECT_THROW(method.set_onsite_correction(rows), std::invalid_argument);
    EXPECT_FALSE(method.onsite_correction());
    method.set_k_points({});
    method.set_onsite_correction(rows);
    EXPECT_THROW(method.set_k_points(mesh), std::invalid_argument);
    const ATV::electronic::MonkhorstPack shifted{.offsets = std::array{1, 0, 0}};
    EXPECT_THROW(method.set_k_points(shifted), std::invalid_argument);
    EXPECT_TRUE(method.k_points().is_gamma_only());
    EXPECT_TRUE(method.onsite_correction());
    EXPECT_TRUE(method.provides_system_stress());
    EXPECT_NE(method.as_neighbor_consumer(), nullptr);
    method.set_onsite_correction(std::nullopt);
    method.set_k_points(mesh);
    EXPECT_EQ(method.k_points(), mesh);
}

TEST(DFTB2, SetOnsiteCorrectionAllowsThermalSinglet)
{
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 1, 20000};
    const Integrals rows{{1, {0}, {0}}};
    method.set_shell_resolved_scc(true);
    EXPECT_THROW(method.set_onsite_correction(rows), std::invalid_argument);
    method.set_shell_resolved_scc(false);
    method.set_onsite_correction(rows);
    ASSERT_TRUE(method.onsite_correction());
    EXPECT_THROW(method.set_shell_resolved_scc(true), std::invalid_argument);
    EXPECT_FALSE(method.provides_system_stress());
    method.set_onsite_correction(std::nullopt);
    EXPECT_FALSE(method.onsite_correction());
    EXPECT_EQ(method.electronic_temperature(), 20000.);
}

TEST(DFTB2, SetOnsiteCorrectionRejectsRangeSeparationAndPeriodicDispersionInEitherOrder)
{
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    const Integrals rows{{1, {0}, {0}}};
    const DftbD3 periodic{.periodic = true};
    method.set_dispersion(periodic);
    EXPECT_THROW(method.set_onsite_correction(rows), std::invalid_argument);
    method.set_dispersion(std::nullopt);
    method.set_range_separation(.3);
    EXPECT_THROW(method.set_onsite_correction(rows), std::invalid_argument);
    method.set_range_separation(std::nullopt);
    method.set_onsite_correction(rows);
    EXPECT_THROW(method.set_dispersion(periodic), std::invalid_argument);
    EXPECT_THROW(method.set_range_separation(.3), std::invalid_argument);
}

using Vector = std::array<double, 3>;
// DFTB+ 26.1, parser 12, neutral mio-1-1, N/O=p. Collinear spin,
// W_N=-0.026 Ha, W_O=-0.028 Ha, Fermi 0 K, atomic SCC 1e-10 e,
// OnSiteCorrection off then on with the PBE tables below. Coordinates
// in angstrom times 1.8897261245650618 for Bohr. detailed.out gross charges
// and up minus down populations [e], results.tag extrapolated0_energy [eV] and forces [eV/angstrom]
// converted with 27.211386245988 eV/Ha.
TEST(DFTB2, CalcForcesOnsiteDoubletAndTriplet)
{
    using namespace ATV;
    const Integrals rows{{7, {0, .06816, .06816, -.00879}, {0, .12770, .12770, .03246}},
                         {8, {0, .08672, .08672, -.00523}, {0, .14969, .14969, .03834}}};
    struct Pin
    {
        double energy;
        std::array<double, 2> charges, spins;
        Vector force_first;
    };
    const auto check = [&](int z, int multiplicity, const Pin& off, const Pin& on) {
        SCOPED_TRACE(multiplicity);
        cpu::Frame frame(2);
        frame.box = cpu::Box::cubic(20.);
        frame.span(kAtom_atomic_number)[0] = z;
        frame.span(kAtom_atomic_number)[1] = 8;
        frame.span(kAtom_x)[1] = .4;
        frame.span(kAtom_y)[1] = -.8;
        frame.span(kAtom_z)[1] = .8;
        DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, multiplicity};
        method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
        method.set_convergence(1e-10);
        method.set_max_iter(300);
        double baseline = 0;
        for (const Pin* pin : {&off, &on})
        {
            SCOPED_TRACE(pin == &on);
            if (pin == &on)
                method.set_onsite_correction(rows);
            method.calc_forces(frame);
            EXPECT_NEAR(method.last_energy(), pin->energy, 1e-5);
            if (pin == &off)
            {
                baseline = method.last_energy();
            }
            else
            {
                EXPECT_NEAR(method.last_energy() - baseline, on.energy - off.energy, 1e-5);
            }
            ASSERT_EQ(method.last_mulliken_spin().size(), 2U);
            for (int i = 0; i < 2; ++i)
            {
                EXPECT_NEAR(frame.span(kAtom_charge)[i], pin->charges[i], 1e-5);
                EXPECT_NEAR(method.last_mulliken_spin()[i], pin->spins[i], 1e-5);
                int axis = 0;
                for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                {
                    const double sign = i == 0 ? 1. : -1.;
                    EXPECT_NEAR(frame.span(key)[i], sign * pin->force_first[axis], 1e-4);
                    ++axis;
                }
            }
        }
    };
    check(7, 2,
          {-152.8374071863, {.01289663, -.01289663}, {.68108323, .31891677}, {1.652042916, -3.304085954, 3.304085954}},
          {-150.6475378837, {.01159456, -.01159456}, {.67611120, .32388880}, {.384395973, -.768791993, .768791996}});
    check(8, 3, {-176.9958921912, {0., 0.}, {1., 1.}, {-.432162889, .864325687, -.864325687}},
          {-174.9761852984, {0., 0.}, {1., 1.}, {-2.153347567, 4.306695049, -4.306695049}});
}

struct OnsiteResult
{
    double energy;
    std::vector<double> charges;
    std::vector<Vector> forces;
    void read(atv_test::Reference& in) { in(energy, charges, forces); }
};

// DFTB+ 26.1 parser 12, neutral mio-1-1 clusters, H=s, C/O=p, atomic gamma,
// Fermi 0 K, SCC 1e-11 e, 300 cycles. Coordinates in Å times 1.8897261245650618
// for Bohr. Water then acrolein, each without and with OnSiteCorrection (Ha).
// results.tag extrapolated0_energy (eV), gross_atomic_charges (e), forces
// (eV/Å), using 27.211386245988 eV/Ha. SCC 1e-12 changed forces by <3e-11 eV/Å.
TEST(DFTB2, CalcForcesWithOnsiteCorrection)
{
    using namespace ATV;
    const Integrals rows{{1, {0}, {0}},
                         {6, {0, 0.04973, 0.04973, -0.01203}, {0, 0.10512, 0.10512, 0.02643}},
                         {8, {0, 0.08672, 0.08672, -0.00523}, {0, 0.14969, 0.14969, 0.03834}}};
    auto [water, acrolein] = atv_test::Reference::load<std::array<std::array<OnsiteResult, 2>, 2>>("dftb2_onsite");
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    method.set_convergence(1e-11);
    method.set_max_iter(300);
    const auto check = [&](const std::vector<int>& species, const std::vector<Vector>& xyz,
                           const std::array<OnsiteResult, 2>& pins) {
        const auto n = species.size();
        ASSERT_EQ(xyz.size(), n);
        cpu::Frame frame(static_cast<int>(n));
        frame.box = cpu::Box::cubic(20.);
        for (std::size_t i = 0; i < n; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = species[i];
            frame.span(kAtom_x)[i] = xyz[i][0];
            frame.span(kAtom_y)[i] = xyz[i][1];
            frame.span(kAtom_z)[i] = xyz[i][2];
        }
        std::array<OnsiteResult, 2> results{};
        for (std::size_t state = 0; state < results.size(); ++state)
        {
            method.set_onsite_correction(state == 0 ? std::nullopt : std::optional{rows});
            method.calc_forces(frame);
            EXPECT_LE(method.last_scc_residual(), method.tol());
            EXPECT_NEAR(frame.meta.get(kEnergy), pins[state].energy, 1e-5);
            const auto charges = method.last_charges();
            ASSERT_EQ(charges.size(), n);
            auto& result = results[state];
            result.energy = method.last_energy();
            result.charges.assign(charges.begin(), charges.end());
            for (std::size_t i = 0; i < n; ++i)
            {
                EXPECT_NEAR(frame.span(kAtom_charge)[i], pins[state].charges.at(i), 1e-5);
                result.forces.push_back({frame.span(kAtom_fx)[i], frame.span(kAtom_fy)[i], frame.span(kAtom_fz)[i]});
            }
        }
        const auto compare = [](double off, double on, double ref_off, double ref_on, double tol) {
            EXPECT_NEAR(off, ref_off, tol);
            EXPECT_NEAR(on, ref_on, tol);
            EXPECT_NEAR(on - off, ref_on - ref_off, tol);
        };
        const auto& [off, on] = results;
        compare(off.energy, on.energy, pins[0].energy, pins[1].energy, 1e-5);
        for (std::size_t i = 0; i < n; ++i)
        {
            compare(off.charges[i], on.charges[i], pins[0].charges.at(i), pins[1].charges.at(i), 1e-5);
            for (int k = 0; k < 3; ++k)
                compare(off.forces[i][k], on.forces[i][k], pins[0].forces.at(i)[k], pins[1].forces.at(i)[k], 1e-4);
        }
    };
    check({8, 1, 1}, {{0, 0, 0}, {0.757, 0, 0.586}, {-0.742, 0.062, 0.612}}, water);
    std::vector<int> z{8, 6, 1, 6, 1, 6, 1, 1};
    std::vector<Vector> xyz{{-0.62, 1.04, 0.05}, {0, 0, 0},           {-0.55, -0.95, 0},   {1.46, 0, 0},
                            {1.98, 0.95, 0},     {2.14, -1.16, 0.14}, {3.22, -1.16, 0.21}, {1.59, -2.09, 0.25}};
    check(z, xyz, acrolein);

    // Reverse the atom order and rotate both coordinates and the reference forces.
    const auto rotate = [](Vector v) {
        const auto [x, y, z0] = v;
        return Vector{(x + 2 * y - 2 * z0) / 3, (2 * x + y + 2 * z0) / 3, (2 * x - 2 * y - z0) / 3};
    };
    std::ranges::reverse(z);
    std::ranges::reverse(xyz);
    std::ranges::transform(xyz, xyz.begin(), rotate);
    for (auto& pin : acrolein)
    {
        std::ranges::reverse(pin.charges);
        std::ranges::reverse(pin.forces);
        std::ranges::transform(pin.forces, pin.forces.begin(), rotate);
    }
    check(z, xyz, acrolein);
}
} // namespace
