/// @file tests/cpu/multiscale/internal/test_embedded_step.cpp
/// @brief An insulated brick with a known unresolved kinetic mode.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "atomiverse/cpu/finite_element/brick_mesh.h"
#include "atomiverse/cpu/multiscale/elastic_solid.h"
#include "atomiverse/cpu/multiscale/internal/embedded_step.h"
#include "atomiverse/cpu/multiscale/internal/thermal_patch.h"
#include "atomiverse/cpu/units/frame.h"

namespace
{
using namespace ATV;
using cpu::multiscale::internal::EmbeddedSite;
using cpu::multiscale::internal::EmbeddedStep;
using cpu::multiscale::internal::kAtomThermal;
namespace fem = cpu::fem;
constexpr bool narrow = !std::is_same_v<StorageReal, double> || !std::is_same_v<WorkReal, double>;
constexpr auto heat = fem::Conduction::kUnknowns[0];
constexpr double speed = 1. / 1024, dt = .5, capacity = 1. / 65536, conductance = .0003;
const double mass = units::UnitSystem::electronic().kinetic_energy(63.546);
const std::array free_mass{mass, mass, mass, mass};

// The two free-site layers have H = I/2 and H = I. Opposite checkerboard
// velocities in the ratio -2:1 give H^T v = 0 and zero linear and angular
// momenta. All sites are beyond the cutoff. The lost kinetic energy is 10 m v².
std::array<EmbeddedSite, 8> snapshot()
{
    std::array<EmbeddedSite, 8> sites;
    for (int a = 0; a < 8; ++a)
    {
        const Vec3 p{16. * (a % 2), 16. * (a / 2 % 2), a < 4 ? 8. : 16.};
        const double sign = a % 4 == 0 || a % 4 == 3 ? 1 : -1;
        sites[a] = {7 - a, p, p, {0, 0, (a < 4 ? -2 : 1) * sign * speed}};
    }
    return sites;
}

cpu::Frame slab()
{
    cpu::Frame frame(4);
    units::annotate(frame, "electronic");
    frame.block("atoms").insert("thermal", {ColDType::Int, 1, ColGroup::Core, 0, kColMigrate});
    for (int a = 0; a < 4; ++a)
    {
        frame.span(kAtom_tag)[a] = 11 - a;
        frame.span(kAtom_type)[a] = 0;
        frame.span(kAtom_atomic_number)[a] = 29;
        frame.span(kAtom_mass)[a] = 63.546;
        frame.span(kAtomThermal)[a] = 1;
        frame.span(kAtom_x)[a] = a % 2 ? 13 : 3;
        frame.span(kAtom_y)[a] = a < 2 ? 3 : 13;
        frame.span(kAtom_z)[a] = 32;
        frame.span(kAtom_vz)[a] = a == 0 || a == 3 ? speed : -speed;
    }
    fem::add_brick_mesh(frame, fem::LinearHexahedron{}, {1, 1, 1}, {0, 0, 0}, {16, 16, 16});
    const auto insert = [&](const auto& key) { frame.block("nodes").insert(key.key, {.dtype = key.dtype}); };
    insert(heat.value);
    insert(heat.load);
    insert(heat.held);
    for (const auto& key : cpu::kNodeVelocity)
        insert(key);
    for (const auto& field : fem::Elasticity::kUnknowns)
    {
        insert(field.value);
        insert(field.load);
        insert(field.held);
        for (int a = 0; a < 4; ++a)
            frame.span(field.held)[a] = 1;
    }
    constexpr std::array order{0, 1, 3, 2, 4, 5, 7, 6};
    for (int a = 0; a < 8; ++a)
    {
        for (int d = 0; d < 3; ++d)
            frame.span(fem::kNodePosition[d])[a] = 16 * ((a >> d) & 1);
        frame.span(fem::kElementNodes)(0, a) = order[a];
        frame.span(heat.value)[a] = 300;
    }
    return frame;
}

TEST(EmbeddedStep, ConstructorConvertsOnlyUnresolvedKineticEnergyToHeat)
{
    auto frame = slab();
    const auto sites = snapshot();
    if constexpr (narrow)
    {
        EXPECT_THROW(EmbeddedStep(frame, sites, free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405,
                                  capacity, .00025, conductance, dt),
                     std::invalid_argument);
        return;
    }
    EmbeddedStep step(frame, sites, free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405, capacity, .00025,
                      conductance, dt);
    EXPECT_EQ(frame.meta.get(kStep), 0);
    EXPECT_NEAR(frame.meta.get(kKinetic), 2 * mass * speed * speed, 1e-15);
    const auto& initial = step.accepted();
    EXPECT_EQ(initial.dissipation, 0);
    EXPECT_EQ(initial.heat, 0);
    EXPECT_EQ(initial.potential, 0);
    for (int a = 0; a < 8; ++a)
    {
        EXPECT_NEAR(frame.span(heat.value)[a], 10 * mass * speed * speed / (4096 * capacity), 1e-13);
        EXPECT_NEAR(initial.values.node_velocity[a].norm(), 0., 1e-17);
    }
}

TEST(EmbeddedStep, ConstructorRejectsAmbiguousSitesOrAnInvalidProjectionBeforePublishing)
{
    auto frame = slab();
    for (TagInt bad : {-1, 0, 11})
    {
        auto sites = snapshot();
        sites[0].tag = bad;
        EXPECT_THROW(EmbeddedStep(frame, sites, free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405,
                                  capacity, .00025, conductance, dt),
                     std::invalid_argument);
    }
    auto sites = snapshot();
    for (auto& site : sites)
        site.velocity = Vec3::zeros();
    EXPECT_THROW(EmbeddedStep(frame, sites, free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405, capacity,
                              .00025, conductance, dt),
                 std::invalid_argument);
    EXPECT_EQ(frame.meta.get(kKinetic), 0);
    EXPECT_EQ(frame.span(heat.value)[0], 300);
}

TEST(EmbeddedStep, TrialDriftsForFourIntervalsAndExchangesHeatOnce)
{
    auto frame = slab();
    if constexpr (narrow)
    {
        EXPECT_THROW(EmbeddedStep(frame, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405,
                                  capacity, .00025, conductance, dt),
                     std::invalid_argument);
        return;
    }
    EmbeddedStep step(frame, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405, capacity,
                      .00025, conductance, dt);
    const auto attempt = step.trial(frame);
    const auto& trial = step.candidate(attempt);
    // Equal quarter weights and equal top capacities reduce the heat exchange
    // to two reservoirs. The checkerboard z velocities have no rigid motion.
    const double ca = 1.5 * units::UnitSystem::electronic().boltzmann_constant();
    const double cs = 2048 * capacity;
    const double rate = 1 / ca + 1 / cs;
    const double t = 10 * mass * speed * speed / (2 * cs);
    const double atom = 2 * mass * speed * speed / ca;
    const double q = (t - atom) * -std::expm1(-conductance * 4 * dt * rate) / rate;
    EXPECT_EQ(trial.values.step, 1);
    EXPECT_EQ(step.accepted().values.step, 0);
    EXPECT_EQ(frame.meta.get(kStep), 0);
    EXPECT_EQ(frame.span(kAtom_z)[0], 32);
    EXPECT_EQ(trial.values.positions[0].z(), 32 + 4 * dt * speed);
    EXPECT_NEAR(trial.contact.initial_temperature, atom, 1e-11);
    EXPECT_NEAR(trial.heat, q, 1e-13);
    EXPECT_NEAR(trial.contact.final_temperature, atom + q / ca, 1e-11);
    EXPECT_NEAR(trial.contact.temperatures[7], t - q / cs, 1e-12);
    EXPECT_EQ(trial.footprint.events, 0U);
    ASSERT_EQ(trial.footprint.weights.size(), 4U);
    for (double weight : trial.footprint.weights)
        EXPECT_NEAR(weight, 0.25, 1e-14);
    EXPECT_THROW((void)step.trial(frame), std::logic_error);
}

TEST(EmbeddedStep, CommitBalancesASingleSupportedDimer)
{
    auto frame = slab();
    if constexpr (narrow)
    {
        EXPECT_THROW(EmbeddedStep(frame, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405,
                                  capacity, .00025, conductance, dt),
                     std::invalid_argument);
        return;
    }
    auto sites = snapshot();
    // A ninth, clamped site. The only interacting pair lies on a vertical line.
    std::vector<EmbeddedSite> lower(sites.begin(), sites.end());
    lower.push_back({12, {3, 3, 0}, {3, 3, 0}, Vec3::zeros()});
    constexpr double a = 3.61;
    frame.span(kAtom_z)[0] = -a;
    EmbeddedStep step(frame, lower, free_mass, "sutton-chen", 6.5, .65, 78, .81, .34, .00162, .0405, capacity, .00025,
                      0, dt);
    // Sutton & Chen, Philos. Mag. Lett. 61, 139 (1990), Cu, n=9, m=6.
    EXPECT_NEAR(frame.span(kAtom_fz)[0], .012382 * (6 * 39.432 - 9) / a, 1e-13);
    const auto attempt = step.trial(frame);
    step.commit(frame, attempt);
    const double p = mass * (frame.span(kAtom_vz)[0] - speed);
    EXPECT_GT(p, 0.);
    EXPECT_NEAR(step.accepted().impulse.z(), p, 1e-12);
    EXPECT_NEAR(step.accepted().angular_impulse.x(), 3 * p, 1e-11);
    EXPECT_NEAR(step.accepted().angular_impulse.y(), -3 * p, 1e-11);
    EXPECT_EQ(frame.meta.get(kStep), 1);
    EXPECT_THROW(step.commit(frame, attempt), std::logic_error);
}

TEST(EmbeddedStep, DiscardInvalidatesOnlyThatAttempt)
{
    auto frame = slab();
    if constexpr (narrow)
    {
        EXPECT_THROW(EmbeddedStep(frame, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405,
                                  capacity, .00025, conductance, dt),
                     std::invalid_argument);
        return;
    }
    EmbeddedStep step(frame, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405, capacity,
                      .00025, conductance, dt);
    const auto first = step.trial(frame);
    const double q = step.candidate(first).heat;
    step.discard(first);
    EXPECT_EQ(step.accepted().values.step, 0);
    EXPECT_THROW((void)step.candidate(first), std::logic_error);
    const auto retry = step.trial(frame);
    EXPECT_THROW(step.discard(first), std::logic_error);
    EXPECT_THROW(step.commit(frame, first), std::logic_error);
    EXPECT_EQ(step.candidate(retry).heat, q);
    step.commit(frame, retry);
    EXPECT_EQ(step.accepted().heat, q);
}

TEST(EmbeddedStep, CommitRejectsModifiedInputAndConsumesTheMatchingAttempt)
{
    auto frame = slab();
    if constexpr (narrow)
    {
        EXPECT_THROW(EmbeddedStep(frame, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405,
                                  capacity, .00025, conductance, dt),
                     std::invalid_argument);
        return;
    }
    EmbeddedStep step(frame, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405, capacity,
                      .00025, conductance, dt);
    const auto attempt = step.trial(frame);
    frame.span(kAtom_fx)[2] = std::numeric_limits<double>::denorm_min();
    EXPECT_THROW(step.commit(frame, attempt), std::invalid_argument);
    frame.span(kAtom_fx)[2] = 0;
    EXPECT_EQ(frame.meta.get(kStep), 0);
    EXPECT_EQ(step.accepted().values.step, 0);
    EXPECT_THROW(step.commit(frame, attempt), std::logic_error);
    step.commit(frame, step.trial(frame));
    EXPECT_EQ(frame.meta.get(kStep), 1);
}

TEST(EmbeddedStep, CheckpointRequiresAnUnmodifiedCommittedFrame)
{
    auto frame = slab();
    if constexpr (narrow)
    {
        EXPECT_THROW(EmbeddedStep(frame, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405,
                                  capacity, .00025, conductance, dt),
                     std::invalid_argument);
        return;
    }
    EmbeddedStep step(frame, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405, capacity,
                      .00025, conductance, dt);
    const auto trial = step.trial(frame);
    EXPECT_THROW((void)step.checkpoint(frame), std::logic_error);
    step.discard(trial);
    const auto duplicate = frame;
    EXPECT_THROW((void)step.checkpoint(duplicate), std::invalid_argument);
    const double t = frame.span(heat.value)[0];
    frame.span(heat.value)[0] = std::nextafter(t, 0.);
    EXPECT_THROW((void)step.checkpoint(frame), std::invalid_argument);
    frame.span(heat.value)[0] = t;
    const auto saved = step.checkpoint(frame);
    step.commit(frame, step.trial(frame));
    const auto initial = saved.frame();
    EXPECT_EQ(initial.meta.get(kStep), 0);
    EXPECT_NEAR(initial.span(heat.value)[0], 10 * mass * speed * speed / (4096 * capacity), 1e-13);
    EXPECT_EQ(initial.span(kAtom_z)[0], 32.);
}

TEST(EmbeddedStep, ResumePreservesTheHeatExchangeAfterTheSourceExpires)
{
    if constexpr (narrow)
    {
        auto frame = slab();
        EXPECT_THROW(EmbeddedStep(frame, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405,
                                  capacity, .00025, conductance, dt),
                     std::invalid_argument);
        return;
    }
    const auto saved = [] {
        auto frame = slab();
        EmbeddedStep step(frame, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405, capacity,
                          .00025, conductance, dt);
        step.commit(frame, step.trial(frame));
        return step.checkpoint(frame);
    }();
    auto frame = saved.frame();
    EmbeddedStep resumed(frame, saved);
    const auto& current = resumed.accepted();
    const double ca = 1.5 * units::UnitSystem::electronic().boltzmann_constant();
    const double cs = 2048 * capacity;
    const double rate = 1 / ca + 1 / cs;
    const double t = 10 * mass * speed * speed / (2 * cs);
    const double atom = 2 * mass * speed * speed / ca;
    const double q = (t - atom) * -std::expm1(-conductance * 4 * dt * rate) / rate;
    EXPECT_EQ(current.values.step, 1);
    EXPECT_EQ(frame.meta.get(kStep), 1);
    EXPECT_EQ(current.values.positions[0].z(), 32 + 4 * dt * speed);
    EXPECT_NEAR(current.heat, q, 1e-13);
    EXPECT_NEAR(current.contact.temperatures.at(7), t - q / cs, 1e-12);
    EXPECT_EQ(frame.span(heat.value)[7], current.values.temperatures[7]);
}

TEST(EmbeddedStep, ResumeRejectsAnUnpairedForceWithoutChangingTheCheckpoint)
{
    auto frame = slab();
    if constexpr (narrow)
    {
        EXPECT_THROW(EmbeddedStep(frame, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405,
                                  capacity, .00025, conductance, dt),
                     std::invalid_argument);
        return;
    }
    EmbeddedStep step(frame, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405, capacity,
                      .00025, conductance, dt);
    const auto saved = step.checkpoint(frame);
    auto copy = saved.frame();
    copy.span(kAtom_fx)[1] = 1.;
    EXPECT_THROW(EmbeddedStep(copy, saved), std::invalid_argument);
    EXPECT_EQ(copy.span(kAtom_fx)[1], 1.);
    auto paired = saved.frame();
    EXPECT_EQ(paired.span(kAtom_fx)[1], 0.);
    EmbeddedStep other(paired, saved);
    const auto first = step.trial(frame);
    const auto second = other.trial(paired);
    EXPECT_THROW(other.commit(paired, first), std::logic_error);
    EXPECT_THROW(step.discard(second), std::logic_error);
    EXPECT_EQ(other.candidate(second).values.positions[0].z(), 32 + 4 * dt * speed);
    EXPECT_EQ(step.candidate(first).values.positions[0].z(), 32 + 4 * dt * speed);
}

TEST(EmbeddedStep, RecordOrdersReplacedSitesByTagAndPreservesTheProjectedOrigin)
{
    auto frame = slab();
    auto sites = snapshot();
    if constexpr (narrow)
    {
        EXPECT_THROW(EmbeddedStep(frame, sites, free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405,
                                  capacity, .00025, conductance, dt),
                     std::invalid_argument);
        return;
    }
    EmbeddedStep step(frame, sites, free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405, capacity, .00025,
                      conductance, dt);
    const auto zero = step.checkpoint(frame);
    auto other = slab();
    std::swap(sites.front(), sites.back());
    EmbeddedStep ordered(other, sites, free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405, capacity,
                         .00025, conductance, dt);
    const auto record = ordered.checkpoint(other).record();
    EXPECT_EQ(record.bytes, zero.record().bytes);
    const auto restored = zero.restore(record);
    const auto copy = restored.frame();
    EXPECT_EQ(copy.meta.get(kStep), 0);
    EXPECT_NEAR(copy.span(heat.value)[0], 10 * mass * speed * speed / (4096 * capacity), 1e-13);
}

TEST(EmbeddedStep, RestoreRetainsTheLastContactAndTheAcceptedClock)
{
    auto frame = slab();
    if constexpr (narrow)
    {
        EXPECT_THROW(EmbeddedStep(frame, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405,
                                  capacity, .00025, conductance, dt),
                     std::invalid_argument);
        return;
    }
    EmbeddedStep step(frame, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405, capacity,
                      .00025, conductance, dt);
    const auto zero = step.checkpoint(frame);
    step.commit(frame, step.trial(frame));
    const auto saved = zero.restore(step.checkpoint(frame).record());
    auto copy = saved.frame();
    EmbeddedStep recovered(copy, saved);
    const auto& state = recovered.accepted();
    const double ca = 1.5 * units::UnitSystem::electronic().boltzmann_constant();
    const double cs = 2048 * capacity;
    const double t = 10 * mass * speed * speed / (2 * cs);
    const double atom = 2 * mass * speed * speed / ca;
    const double rate = 1 / ca + 1 / cs;
    const double q = (t - atom) * -std::expm1(-conductance * 4 * dt * rate) / rate;
    EXPECT_EQ(copy.meta.get(kStep), 1);
    EXPECT_EQ(state.values.positions[0].z(), 32 + 4 * dt * speed);
    EXPECT_NEAR(state.contact.heat, q, 1e-13);
    EXPECT_NEAR(state.contact.temperatures.at(7), t - q / cs, 1e-12);
    EXPECT_EQ(state.previous_dissipation, 0);
    EXPECT_EQ(state.previous_heat, 0);
    const auto trial = recovered.trial(copy);
    EXPECT_NEAR(recovered.candidate(trial).previous_heat, q, 1e-13);
    recovered.discard(trial);
    EXPECT_EQ(state.previous_heat, 0);
    EXPECT_EQ(zero.frame().meta.get(kStep), 0);
}

TEST(EmbeddedStep, RestoreRejectsDamageAndDifferentMaterialsWithoutChangingTheOrigin)
{
    auto frame = slab();
    if constexpr (narrow)
    {
        EXPECT_THROW(EmbeddedStep(frame, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405,
                                  capacity, .00025, conductance, dt),
                     std::invalid_argument);
        return;
    }
    EmbeddedStep step(frame, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0405, capacity,
                      .00025, conductance, dt);
    const auto zero = step.checkpoint(frame);
    auto other = slab();
    EmbeddedStep changed(other, snapshot(), free_mass, "sutton-chen", 6.5, .65, 66, .81, .34, .00162, .0406, capacity,
                         .00025, conductance, dt);
    const auto different = changed.checkpoint(other);
    EXPECT_EQ(frame.span(heat.value)[0], other.span(heat.value)[0]);
    step.commit(frame, step.trial(frame));
    const auto saved = step.checkpoint(frame);
    const auto original = saved.record();
    EXPECT_THROW((void)different.restore(original), std::invalid_argument);
    EXPECT_THROW((void)saved.restore(original), std::invalid_argument);
    EmbeddedStep::Checkpoint::Record empty;
    EXPECT_THROW((void)zero.restore(empty), std::invalid_argument);
    auto bad = original;
    bad.bytes.back() ^= std::byte{1};
    EXPECT_THROW((void)zero.restore(bad), std::invalid_argument);
    bad.bytes.pop_back();
    EXPECT_THROW((void)zero.restore(bad), std::invalid_argument);
    EXPECT_EQ(zero.frame().meta.get(kStep), 0);
    EXPECT_EQ(zero.restore(original).frame().meta.get(kStep), 1);
}

// Twelve independent Cu dimers, each anchored at z=0. In each family the four
// tips average to the face centre, so equal corner displacements stay equal.
// The xz and yz checkerboards have y spans 12 and 4. Speeds in the ratio
// 1:-3 give H^T v = 0, no momentum or moment, and kinetic energy 20 m v².
constexpr double length = 35. / 16;
const std::array directions{Vec3{.6, 0, .8}, Vec3{0, .6, .8}, Vec3::unit_z()};
std::vector<EmbeddedSite> dimers(Vec3 u = Vec3::zeros(), double r = length)
{
    std::vector<EmbeddedSite> sites;
    TagInt tag = 36;
    for (int i = 0; i < 4; ++i)
    {
        const int x = i % 2;
        const int y = i / 2;
        const double v = x == y ? speed : -speed;
        const auto add = [&](double px, double py, Vec3 n, double vz) {
            const Vec3 tip{px, py, r * n.z()};
            const auto base = tip - n * r;
            sites.push_back({--tag, base, base, Vec3::zeros()});
            sites.push_back({--tag, tip, tip + u * (tip.z() / 16), {0, 0, vz}});
        };
        add(2 + 12 * x, 2 + 12 * y, directions[0], v);
        add(2 + 12 * x, 6 + 4 * y, directions[1], -3 * v);
        add(6 + 4 * x, 2 + 12 * y, directions[2], 0);
    }
    return sites;
}

EmbeddedStep projected(cpu::Frame& frame, const std::vector<EmbeddedSite>& sites, double h = dt, double exchange = 0)
{
    return {frame,    sites,  free_mass, "sutton-chen",
            2.5,      .05,    12,        cpu::multiscale::internal::ProjectedElasticity{},
            capacity, .00025, exchange,  h};
}

// Sutton & Chen, Philos. Mag. Lett. 61, 139 (1990). Each dimer contributes
// V = eps (q³ - 2 c q) up to a constant, q = (a/r)³. The objective preload
// has curvature alpha = V'/r and the remaining spring beta = V'' - alpha.
constexpr double eps = .012382, c = 39.432;
const double q0 = std::pow(3.61 / length, 3);
const double alpha = eps * q0 * (6 * c - 9 * q0 * q0) / (length * length);
const double beta = eps * q0 * (99 * q0 * q0 - 30 * c) / (length * length);
Vec3 dimer_force(const Vec3& u, bool slow)
{
    auto force = Vec3::zeros();
    for (const auto& n : directions)
    {
        const double h = length * n.z() / 16;
        force = force - (slow ? n * (beta * h * h * n.dot(u)) : (n * length + u * h) * (alpha * h));
    }
    return force;
}

TEST(EmbeddedStep, ProjectedConstructorBalancesDimerEnergyAndSupportLoads)
{
    auto frame = slab();
    const Vec3 u{.125, -.0625, .25};
    if constexpr (narrow)
    {
        EXPECT_THROW(projected(frame, dimers(u)), std::invalid_argument);
        return;
    }
    auto step = projected(frame, dimers(u));
    const auto& initial = step.accepted();
    const auto slow = dimer_force(u, true);
    const auto fast = dimer_force(u, false);
    const double energy = -2 * u.dot(slow);
    double change = 0;
    double preload = 0;
    for (const auto& n : directions)
    {
        const double r = (n * length + u * (length * n.z() / 16)).norm();
        const double q = std::pow(3.61 / r, 3);
        change += 4 * eps * (q - q0) * (q * q + q * q0 + q0 * q0 - 2 * c);
        preload += 2 * alpha * (r * r - length * length);
    }
    const double t = (20 * mass * speed * speed + change - preload - energy) / (4096 * capacity);
    EXPECT_NEAR(initial.potential, preload, 1e-13);
    EXPECT_NEAR(initial.projected_energy, energy, 1e-13);
    EXPECT_TRUE(initial.cells.empty());
    EXPECT_EQ(initial.dissipation, 0.);
    auto support = Vec3::zeros();
    for (int i = 0; i < 4; ++i)
    {
        EXPECT_NEAR(frame.span(heat.value)[i], t, 1e-11);
        EXPECT_NEAR(frame.span(heat.value)[i + 4], t, 1e-11);
        EXPECT_NEAR((initial.values.displacement[i + 4] - u).norm(), 0., 1e-13);
        EXPECT_NEAR((initial.slow_force[i + 4] - slow).norm(), 0., 1e-13);
        EXPECT_NEAR((initial.fast_force[i + 4] - fast).norm(), 0., 1e-13);
        support = support + initial.slow_force[i];
    }
    EXPECT_NEAR((support + slow * 4).norm(), 0., 1e-13);
}

TEST(EmbeddedStep, ProjectedConstructorRejectsBothMacroBoundsMechanismsAndColdStartsWithoutWriting)
{
    auto frame = slab();
    // The largest absolute row sum is the z row of the uniform mode.
    // 2 sqrt(m / row) for (K,S) is (239.496,246.906) and (168.154,167.667) fs.
    EXPECT_THROW(projected(frame, dimers(), 60.5), std::invalid_argument);
    EXPECT_THROW(projected(frame, dimers({}, 2.08), 42.), std::invalid_argument);
    EXPECT_THROW(projected(frame, dimers({}, 2.4375)), std::invalid_argument); // beta < 0
    auto sites = dimers();
    sites.resize(22); // Eleven rank-one springs cannot span the twelve free components.
    EXPECT_THROW(projected(frame, sites), std::invalid_argument);
    sites = dimers();
    for (auto& site : sites)
        site.velocity = Vec3::zeros();
    EXPECT_THROW(projected(frame, sites), std::invalid_argument);
    EXPECT_EQ(frame.meta.get(kKinetic), 0.);
    EXPECT_EQ(frame.span(heat.value)[7], 300.);
    if constexpr (!narrow)
    {
        EXPECT_NO_THROW(projected(frame, dimers({}, 2.08), 41.9));
        auto other = slab();
        EXPECT_NO_THROW(projected(other, dimers(), 59.8));
    }
}

TEST(EmbeddedStep, ProjectedTrialUsesFourFastIntervalsAndBothSlowEndpointForces)
{
    auto frame = slab();
    const Vec3 u{.125, -.0625, .25};
    constexpr double h = 4;
    if constexpr (narrow)
    {
        EXPECT_THROW(projected(frame, dimers(u), h), std::invalid_argument);
        return;
    }
    auto step = projected(frame, dimers(u), h);
    const auto& trial = step.candidate(step.trial(frame));
    // Position form of Verlet, starting at rest with the first slow half impulse.
    const auto first = dimer_force(u, true);
    auto previous = u;
    auto current = u + (first * 2 + dimer_force(u, false) * .5) * (h * h / mass);
    for (int i = 1; i < 4; ++i)
    {
        const auto next = current * 2 - previous + dimer_force(current, false) * (h * h / mass);
        previous = current;
        current = next;
    }
    const auto last = dimer_force(current, true);
    const auto fast = dimer_force(current, false);
    const auto v = (current - previous) / h + (fast * .5 + last * 2) * (h / mass);
    const auto momentum = v * (4 * mass);
    const auto material = (u.cross(first) + current.cross(last)) * (8 * h);
    EXPECT_NEAR((trial.impulse - momentum).norm(), 0., 1e-11);
    EXPECT_NEAR((trial.material_impulse - material).norm(), 0., 1e-12);
    EXPECT_NEAR((trial.angular_impulse + material - (Vec3{8, 8, 16} + current).cross(momentum)).norm(), 0., 1e-10);
    EXPECT_NEAR(trial.projected_energy, -2 * current.dot(last), 1e-13);
    EXPECT_TRUE(trial.cells.empty());
    EXPECT_EQ(trial.dissipation, 0.);
    EXPECT_EQ(trial.previous_dissipation, 0.);
    EXPECT_EQ(trial.heat, 0.);
    EXPECT_EQ(trial.values.positions[0].z(), 32 + 4 * h * speed);
    EXPECT_GT(trial.contact.initial_temperature, 0.);
    for (int i = 4; i < 8; ++i)
    {
        EXPECT_NEAR((trial.values.displacement[i] - current).norm(), 0., 1e-13);
        EXPECT_NEAR((trial.values.node_velocity[i] - v).norm(), 0., 1e-14);
        EXPECT_NEAR((trial.slow_force[i] - last).norm(), 0., 1e-13);
        EXPECT_NEAR((trial.fast_force[i] - fast).norm(), 0., 1e-13);
        EXPECT_EQ(trial.values.temperatures[i], step.accepted().values.temperatures[i]);
    }
}

TEST(EmbeddedStep, ProjectedTrialExchangesAndDiffusesHeatOnceIncludingTheClampedFace)
{
    auto frame = slab();
    if constexpr (narrow)
    {
        EXPECT_THROW(projected(frame, dimers(), dt, conductance), std::invalid_argument);
        return;
    }
    auto step = projected(frame, dimers(), dt, conductance);
    const auto& trial = step.candidate(step.trial(frame));
    // Two reservoirs, then one backward Euler step of the layer difference.
    const double ca = 1.5 * units::UnitSystem::electronic().boltzmann_constant();
    const double cs = 2048 * capacity;
    const double rate = 1 / ca + 1 / cs;
    const double t = 20 * mass * speed * speed / (2 * cs);
    const double atom = 2 * mass * speed * speed / ca;
    const double q = (t - atom) * -std::expm1(-conductance * 4 * dt * rate) / rate;
    const double mean = t - .5 * q / cs;
    const double jump = -q / (cs + 2 * 4 * dt * .00025 * 16);
    EXPECT_NEAR(trial.heat, q, 1e-13);
    EXPECT_NEAR(trial.contact.final_temperature, atom + q / ca, 1e-11);
    for (int i = 0; i < 4; ++i)
    {
        EXPECT_NEAR(trial.contact.temperatures[i], t, 1e-12);
        EXPECT_NEAR(trial.contact.temperatures[i + 4], t - q / cs, 1e-12);
        EXPECT_NEAR(trial.values.temperatures[i], mean - .5 * jump, 1e-12);
        EXPECT_NEAR(trial.values.temperatures[i + 4], mean + .5 * jump, 1e-12);
    }
}

TEST(EmbeddedStep, ProjectedTrialValidatesTheThermalModeEvenWithoutExchange)
{
    auto frame = slab();
    for (int i = 0; i < 4; ++i)
        frame.span(kAtom_vz)[i] = 0;
    if constexpr (narrow)
    {
        EXPECT_THROW(projected(frame, dimers()), std::invalid_argument);
        return;
    }
    auto step = projected(frame, dimers());
    EXPECT_THROW((void)step.trial(frame), std::invalid_argument);
    EXPECT_EQ(frame.meta.get(kStep), 0);
    EXPECT_EQ(step.accepted().projected_energy, 0.);
    EXPECT_EQ(frame.span(heat.value)[0], step.accepted().values.temperatures[0]);
}

TEST(EmbeddedStep, ProjectedCommitCanRetryAfterDiscardAndFailedPublication)
{
    auto frame = slab();
    if constexpr (narrow)
    {
        EXPECT_THROW(projected(frame, dimers(), dt, conductance), std::invalid_argument);
        return;
    }
    auto step = projected(frame, dimers(), dt, conductance);
    const auto first = step.trial(frame);
    const auto expected = step.candidate(first);
    step.discard(first);
    const auto second = step.trial(frame);
    frame.span(kAtom_fx)[0] = 1.;
    EXPECT_THROW(step.commit(frame, second), std::invalid_argument);
    EXPECT_EQ(frame.span(kAtom_fx)[0], 1.);
    EXPECT_EQ(frame.span(kAtom_z)[0], 32.);
    EXPECT_EQ(frame.meta.get(kStep), 0);
    EXPECT_EQ(step.accepted().projected_energy, 0.);
    EXPECT_THROW((void)step.candidate(second), std::logic_error);
    frame.span(kAtom_fx)[0] = 0.;
    const auto retry = step.trial(frame);
    EXPECT_THROW(step.commit(frame, first), std::logic_error);
    step.commit(frame, retry);
    EXPECT_EQ(step.accepted().projected_energy, expected.projected_energy);
    EXPECT_EQ(step.accepted().impulse.z(), expected.impulse.z());
    EXPECT_EQ(step.accepted().heat, expected.heat);
    EXPECT_EQ(frame.span(heat.value)[0], expected.values.temperatures[0]);
    EXPECT_EQ(frame.meta.get(kStep), 1);
    EXPECT_THROW((void)step.checkpoint(frame), std::logic_error);
}

TEST(EmbeddedStep, ProjectedCheckpointRefusesThePlasticFormatAndLeavesJ2Unchanged)
{
    auto frame = slab();
    if constexpr (narrow)
    {
        EXPECT_THROW(projected(frame, dimers()), std::invalid_argument);
        return;
    }
    const auto sites = dimers({0, 0, 1. / 1024});
    auto step = projected(frame, sites);
    EXPECT_GT(step.accepted().projected_energy, 0.);
    EXPECT_THROW((void)step.checkpoint(frame), std::logic_error);
    auto other = slab();
    EmbeddedStep plastic(other, sites, free_mass, "sutton-chen", 2.5, .05, 12, .81, .34, .00162, .0405, capacity,
                         .00025, 0, dt);
    EXPECT_EQ(plastic.accepted().projected_energy, 0.);
    ASSERT_EQ(plastic.accepted().cells.size(), 1U);
    EXPECT_GT(plastic.accepted().cells[0].energy.elastic, 0.);
    EXPECT_NO_THROW((void)plastic.checkpoint(other));
}
} // namespace
