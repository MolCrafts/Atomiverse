/// @file tests/cpu/observe/test_widom.cpp
/// @brief Unit tests of `cpu::Widom` (cpu/observe/widom.h): Widom test-particle
///        insertion on fixed hosts.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/widom.h"
#ifdef ATV_HAS_MC
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/units/frame.h"
#endif

using namespace ATV;

namespace
{

cpu::Frame empty_box(double L)
{
    cpu::Frame f(0);
    f.box = cpu::Box::cubic(L);
    return f;
}

cpu::Frame one_atom_at_origin(double L)
{
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_mass)[0] = 1.0;
    f.span(kAtom_tag)[0] = 1;
    f.box = cpu::Box::cubic(L);
    return f;
}

} // namespace

TEST(Widom, SampleGivesZeroExcessChemicalPotentialForEmptyHost)
{
    cpu::Widom w(300.0, 0.5, 3.0, 8.0, /*n_trials=*/2000, /*seed=*/42);
    auto host = empty_box(20.0);
    w.sample(host);
    EXPECT_EQ(w.n_insertions(), 2000);
    EXPECT_EQ(w.boltzmann_avg(), 1.0);
    EXPECT_EQ(w.mu_ex(), 0.0);
}

TEST(Widom, SampleMatchesHardSphereFreeVolume)
{
    // One sphere of diameter σ at origin; L > 2σ so exclusion ball fits.
    const double sigma = 2.0;
    const double L = 10.0;
    const double T = 300.0;
    const double kT = units::UnitSystem::lj().boltzmann_constant() * T;
    const double V_ex = 4.0 / 3.0 * units::pi * sigma * sigma * sigma;
    const double V = L * L * L;
    const double P_insert = 1.0 - V_ex / V;
    const double mu_ref = -kT * std::log(P_insert);

    cpu::Widom w(T, sigma, /*n_trials=*/200000, /*seed=*/7, cpu::WidomPotential::hard_sphere);
    auto host = one_atom_at_origin(L);
    w.sample(host);

    EXPECT_EQ(w.n_insertions(), 200000);
    // Monte Carlo free-volume; statistical noise ~ 1/sqrt(N).
    EXPECT_NEAR(w.boltzmann_avg(), P_insert, 0.01);
    EXPECT_NEAR(w.mu_ex(), mu_ref, 0.002 * kT);
}

TEST(Widom, MuExIsNanWhenEveryInsertionOverlaps)
{
    // Host fills space: one HS in a box smaller than the exclusion diameter
    // is wrong (PBC self-overlap). Use many host atoms densely instead:
    // tiny box, one HS diameter larger than box diagonal → almost all overlap.
    // Simpler: empty is fine; force all-overlap by sampling HS with host atom
    // and diameter > box so every random site is within σ of the host under
    // min-image when L < σ.
    const double sigma = 5.0;
    const double L = 4.0; // L < σ → every point is within σ of origin under PBC
    cpu::Widom w(300.0, sigma, 5000, 1, cpu::WidomPotential::hard_sphere);
    w.sample(one_atom_at_origin(L));
    EXPECT_EQ(w.n_insertions(), 5000);
    EXPECT_EQ(w.boltzmann_avg(), 0.0);
    EXPECT_TRUE(std::isnan(w.mu_ex()));
}

TEST(Widom, SampleBatchedPeriodicSitesMatchIndividualInsertions)
{
    // Four bins along each edge. Shift alternate hosts by a full period.
    cpu::Frame host(64);
    host.box = cpu::Box::cubic(8.0);
    for (int i = 0; i < 64; ++i)
    {
        const int layer = i / 16;
        host.span(kAtom_x)[i] = 2 * (i % 4) - 8 * (i % 2);
        host.span(kAtom_y)[i] = 2 * (i / 4 % 4);
        host.span(kAtom_z)[i] = 2 * layer;
    }
    cpu::Widom batch(1., 1., 1., 2., 128, 42);
    cpu::Widom direct(1., 1., 1., 2., 1, 42);
    batch.sample(host);
    for (int i = 0; i < 128; ++i)
        direct.sample(host);
    EXPECT_EQ(batch.n_insertions(), direct.n_insertions());
    EXPECT_NEAR(batch.boltzmann_avg(), direct.boltzmann_avg(), 1e-14);
    EXPECT_NEAR(batch.mu_ex(), direct.mu_ex(), 1e-14);
}

#ifdef ATV_HAS_MC
TEST(Widom, ConstructorRetainsExplicitProbeRows)
{
    const cpu::Widom w(1.25, 0, {{3, 0, 1., .875, 2.}, {0, 9, .5, .75}}, 2.5);
    EXPECT_EQ(w.probe_type(), 0);
    const auto& rows = w.coeffs();
    ASSERT_EQ(rows.size(), 2u);
    EXPECT_EQ(rows[0].type_i, 3);
    EXPECT_EQ(rows[0].type_j, 0);
    EXPECT_EQ(rows[0].cutoff, 2.);
    EXPECT_EQ(rows[1].type_j, 9);
    EXPECT_FALSE(rows[1].cutoff.has_value());
}

TEST(Widom, TypedPropertiesRejectScalarInteraction)
{
    const cpu::Widom w(1., 1., 1., 2.5);
    EXPECT_THROW((void)w.probe_type(), std::logic_error);
    EXPECT_THROW((void)w.coeffs(), std::logic_error);
}

TEST(Widom, SampleTypedProbeVisitsOneImagePerHost)
{
    // L=3, x_site=6 and x_host=1: both distances 1 and 2 are in range.
    // Only r=sigma=1 contributes. U = -U(2.5), F_x = -24 epsilon / sigma.
    auto host = one_atom_at_origin(3);
    host.span(kAtom_x)[0] = 1;
    host.span(kAtom_type)[0] = 1000000000;
    auto sites = one_atom_at_origin(3);
    sites.span(kAtom_x)[0] = 6;
    units::annotate(host, "lj");
    units::annotate(sites, "lj");
    cpu::Widom w(1.25, 9, {{1000000000, 9, 1, 1, 2.5}}, 2.);
    w.set_neighbor(cpu::NeighborList<>{2.5, 0.3});
    w.sample(host, sites);
    ASSERT_EQ(w.trial_energies().size(), 1u);
    constexpr double energy = 0.016316891136;
    EXPECT_NEAR(w.trial_energies()[0], energy, energy * 1e-8);
    EXPECT_NEAR(w.mu_ex(), energy, energy * 1e-8);
    EXPECT_NEAR(w.trial_forces()[0][0], -24., 24e-8);
    EXPECT_EQ(w.trial_forces()[0][1], 0.);
    EXPECT_EQ(w.trial_forces()[0][2], 0.);
    EXPECT_EQ(sites.span(kAtom_x)[0], 6.);
    EXPECT_EQ(host.span(kAtom_x)[0], 1.);
}

TEST(Widom, SampleIgnoresAnIdealCoincidenceInAMixture)
{
    cpu::Frame host(2);
    host.box = cpu::Box::cubic(8.);
    host.span(kAtom_type)[0] = 3;
    host.span(kAtom_type)[1] = 0;
    host.span(kAtom_x)[1] = 1;
    auto sites = one_atom_at_origin(8);
    units::annotate(host, "lj");
    units::annotate(sites, "lj");
    cpu::Widom w(1., 9, {{9, 3, 0., 1.}, {9, 0, .5, 1.}}, 2.5);
    w.set_neighbor(cpu::NeighborList<>{2.5});
    w.sample(host, sites);
    // Only the second atom contributes, at r=sigma.
    EXPECT_NEAR(w.mu_ex(), .008158445568, .008158445568e-8);
    EXPECT_NEAR(w.trial_forces()[0][0], -12., 12e-8);
}

TEST(Widom, BuildRejectsTypedObserver)
{
    cpu::Widom w(1., 9, {{9, 0, 1., 1.}}, 2.5);
    auto frame = one_atom_at_origin(8);
    cpu::Context runtime;
    EXPECT_THROW(w.build({runtime, frame}), std::invalid_argument);
}

TEST(Widom, ScalarPropertiesRejectTypedInteraction)
{
    const cpu::Widom w(1., 9, {{9, 0, 1., 1.}}, 2.5);
    EXPECT_THROW((void)w.sigma(), std::logic_error);
    EXPECT_THROW((void)w.epsilon(), std::logic_error);
}
#endif
