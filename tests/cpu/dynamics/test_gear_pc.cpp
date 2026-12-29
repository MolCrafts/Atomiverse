/// @file tests/cpu/dynamics/test_gear_pc.cpp
/// @brief Unit tests of `cpu::md::GearPC` (cpu/dynamics/gear_pc.h): its
///        steps integrate ṙ = v, v̇ = F/m with exactly the fifth-order core
///        law of core/gear_pc.h (units, masses, start-up) on three tethered
///        atoms, and, with the configurational thermostat, the Braga–Travis
///        equations ṙ = v + ξF, ξ̇ = (Σ|F|² − k_B T0 Σ∇²U)/Q (J. Chem.
///        Phys. 123, 134101 (2005)) — also through a negative Laplacian sum.
///        The core law itself is tested in tests/core.
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/gear_pc.h"
#include "atomiverse/core/unit_system.h"
#include "atomiverse/cpu/component/curvature_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/dynamics/gear_pc.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

namespace
{

constexpr double kSpring = 1.3;  // [eV/Å²]
constexpr double kCentre = 50.0; // tether point, mid-box [Å]

/// Harmonic tether F = −k (r − c) on every owned atom: a force term whose
/// trajectory the test can integrate independently.
class Tether : public cpu::Potential
{
  public:
    [[nodiscard]] std::string name() const override { return "tether"; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        auto& f = ctx.frame;
        for (int i = 0; i < f.nlocal(); ++i)
        {
            f.span(kAtom_fx)[i] -= kSpring * (f.span(kAtom_x)[i] - kCentre);
            f.span(kAtom_fy)[i] -= kSpring * (f.span(kAtom_y)[i] - kCentre);
            f.span(kAtom_fz)[i] -= kSpring * (f.span(kAtom_z)[i] - kCentre);
        }
    }
};

/// Harmonic tether of signed stiffness k that supplies its curvature:
/// U = k/2 Σ|r − c|², so H = k·1, ∇_i²U = 3k and ∇D = 0. k < 0 makes every
/// configuration's Laplacian sum negative.
class CurvatureTether : public cpu::Potential, public cpu::CurvatureSource
{
  public:
    explicit CurvatureTether(double k) : k_(k) {}
    [[nodiscard]] std::string name() const override { return "curvature_tether"; }
    cpu::CurvatureSource* as_curvature_source() override { return this; }
    void launch(const cpu::LaunchContext& ctx) override
    {
        auto& f = ctx.frame;
        for (int i = 0; i < f.nlocal(); ++i)
        {
            f.span(kAtom_fx)[i] -= k_ * (f.span(kAtom_x)[i] - kCentre);
            f.span(kAtom_fy)[i] -= k_ * (f.span(kAtom_y)[i] - kCentre);
            f.span(kAtom_fz)[i] -= k_ * (f.span(kAtom_z)[i] - kCentre);
        }
    }
    void add_curvature(const cpu::LaunchContext& ctx, const cpu::CurvatureRows& rows) override
    {
        for (int i = 0; i < ctx.frame.nlocal(); ++i)
        {
            rows.hx[i] += k_ * rows.ux[i];
            rows.hy[i] += k_ * rows.uy[i];
            rows.hz[i] += k_ * rows.uz[i];
            rows.lap[i] += 3.0 * k_;
        }
    }

  private:
    double k_;
};

cpu::Frame tethered_atoms()
{
    cpu::Frame f(3);
    const double mass[3] = {22.9898, 35.453, 6.94};
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_x)[i] = kCentre + 0.1 * (i + 1);
        f.span(kAtom_y)[i] = kCentre - 0.05 * (i + 2);
        f.span(kAtom_z)[i] = kCentre + 0.07 * (2 - i);
        f.span(kAtom_vx)[i] = 1.5 - i;
        f.span(kAtom_vy)[i] = 0.4 * (i + 1);
        f.span(kAtom_vz)[i] = -0.8 + 0.3 * i;
        f.span(kAtom_mass)[i] = mass[i];
        f.span(kAtom_type)[i] = i;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.box = cpu::Box::cubic(100.0);
    f.clear_tag_index();
    f.rebuild_tag_index(0, f.nlocal());
    return f;
}

/// The documented start and step of `GearPC`, written against the tether
/// force law directly: one displacement (x, v) from the tether point with
/// v̇ = −ω² x.
std::array<double, 2> reference(double x0, double v0, double w2, double h, int steps)
{
    double zx[6] = {x0, h * v0, 0, 0, 0, 0};
    double zv[6] = {v0, -h * w2 * x0, 0, 0, 0, 0};
    zx[2] = 0.5 * h * zv[1];
    for (int s = 0; s < steps; ++s)
    {
        md::gear_predict(zx);
        md::gear_predict(zv);
        const double rate_x = zv[0];
        const double rate_v = -w2 * zx[0];
        md::gear_correct(zx, h * rate_x);
        md::gear_correct(zv, h * rate_v);
    }
    return {zx[0], zv[0]};
}

/// The published configurational thermostat on tethered atoms, written
/// against the force law directly: every displacement x and velocity v with
/// ẋ = v + ξF, v̇ = c F/m, F = −k x, coupled through
/// ξ̇ = (Σ F² − k_B T0 Σ 3k)/Q; the documented Gear start (z1 = h ẏ at ξ = 0,
/// z2 = h²/2 (v̇ + ξ̇ F) for positions) and step. Returns x, v (row d·n + i,
/// d < 3 positions, then velocities) and ξ.
struct Thermostatted
{
    std::vector<double> x, v;
    double xi = 0.0;
};

Thermostatted configurational_reference(const cpu::Frame& start, double k, double kT0, double q, double c, double h,
                                        int steps)
{
    const int n = start.nlocal();
    const StorageReal* pos[3] = {start.span(kAtom_x).data(), start.span(kAtom_y).data(), start.span(kAtom_z).data()};
    const StorageReal* vel[3] = {start.span(kAtom_vx).data(), start.span(kAtom_vy).data(), start.span(kAtom_vz).data()};
    std::vector<std::array<double, 6>> zx(3 * static_cast<std::size_t>(n));
    std::vector<std::array<double, 6>> zv(3 * static_cast<std::size_t>(n));
    std::array<double, 6> zxi{};
    std::vector<double> mass(n);
    for (int i = 0; i < n; ++i)
        mass[i] = start.span(kAtom_mass)[i];
    auto xi_rate = [&](auto x_of) {
        double force_sq = 0.0;
        for (int r = 0; r < 3 * n; ++r)
            force_sq += k * k * x_of(r) * x_of(r);
        return (force_sq - kT0 * 3.0 * k * n) / q;
    };
    for (int d = 0; d < 3; ++d)
    {
        for (int i = 0; i < n; ++i)
        {
            const int r = d * n + i;
            zx[r] = {pos[d][i] - kCentre, h * vel[d][i], 0, 0, 0, 0};
            zv[r] = {vel[d][i], -h * c * k * zx[r][0] / mass[i], 0, 0, 0, 0};
        }
    }
    const double rate0 = xi_rate([&](int r) { return zx[r][0]; });
    zxi[1] = h * rate0;
    for (int r = 0; r < 3 * n; ++r)
        zx[r][2] = 0.5 * h * zv[r][1] + 0.5 * h * zxi[1] * (-k * zx[r][0]);
    for (int s = 0; s < steps; ++s)
    {
        md::gear_predict(zxi.data());
        for (int r = 0; r < 3 * n; ++r)
        {
            md::gear_predict(zx[r].data());
            md::gear_predict(zv[r].data());
        }
        const double rate_xi = xi_rate([&](int r) { return zx[r][0]; });
        for (int r = 0; r < 3 * n; ++r)
        {
            const double force = -k * zx[r][0];
            const double rate_x = zv[r][0] + zxi[0] * force;
            const double rate_v = c * force / mass[r % n];
            md::gear_correct(zx[r].data(), h * rate_x);
            md::gear_correct(zv[r].data(), h * rate_v);
        }
        md::gear_correct(zxi.data(), h * rate_xi);
    }
    Thermostatted out;
    out.x.resize(3 * static_cast<std::size_t>(n));
    out.v.resize(3 * static_cast<std::size_t>(n));
    for (int r = 0; r < 3 * n; ++r)
    {
        out.x[r] = zx[r][0];
        out.v[r] = zv[r][0];
    }
    out.xi = zxi[0];
    return out;
}

/// Run GearPC with the configurational thermostat on the tethered atoms and
/// compare positions, velocities and ξ with the reference.
void expect_configurational_steps_match_reference(double k, int steps)
{
    const units::UnitSystem metal = units::from_style(units::Style::metal);
    constexpr double kDt = 0.002; // [ps]
    constexpr double kT0 = 300.0; // [K]
    constexpr double kQ = 0.5;    // [eV³ ps²/Å⁴]
    cpu::Frame frame = tethered_atoms();
    const cpu::Frame start = tethered_atoms();
    cpu::md::GearPC gear{kDt, cpu::md::ConfigurationalThermostat{kT0, kQ}};

    cpu::md::MD sim;
    sim.set_units("metal");
    sim.set_evaluator(CurvatureTether{k});
    sim.set_integrator_ref(gear);
    sim.build();
    sim.run(frame, steps);

    const Thermostatted want = configurational_reference(start, k, metal.boltzmann_constant() * kT0, kQ,
                                                         metal.velocity_impulse.scale(), kDt, steps);
    const int n = frame.nlocal();
    const StorageReal* cols[6] = {frame.span(kAtom_x).data(),  frame.span(kAtom_y).data(),
                                  frame.span(kAtom_z).data(),  frame.span(kAtom_vx).data(),
                                  frame.span(kAtom_vy).data(), frame.span(kAtom_vz).data()};
    for (int d = 0; d < 3; ++d)
    {
        for (int i = 0; i < n; ++i)
        {
            EXPECT_NEAR(cols[d][i] - kCentre, want.x[d * n + i], 1e-11) << "atom " << i << " axis " << d;
            EXPECT_NEAR(cols[3 + d][i], want.v[d * n + i], 1e-10) << "atom " << i << " axis " << d;
        }
    }
    EXPECT_NEAR(gear.xi(), want.xi, 1e-11 * std::max(1.0, std::fabs(want.xi)));
}

} // namespace

TEST(GearPC, LaunchIntegratesEquationsOfMotionWithCoreLaw)
{
    const units::UnitSystem metal = units::from_style(units::Style::metal);
    constexpr double kDt = 0.002; // [ps]
    constexpr int kSteps = 150;
    cpu::Frame frame = tethered_atoms();
    const cpu::Frame start = tethered_atoms();

    cpu::md::MD sim;
    sim.set_units("metal");
    sim.set_evaluator(Tether{});
    sim.set_integrator(cpu::md::GearPC{kDt});
    sim.build();
    sim.run(frame, kSteps);

    const StorageReal* cols0[6] = {start.span(kAtom_x).data(),  start.span(kAtom_y).data(),
                                   start.span(kAtom_z).data(),  start.span(kAtom_vx).data(),
                                   start.span(kAtom_vy).data(), start.span(kAtom_vz).data()};
    const StorageReal* cols[6] = {frame.span(kAtom_x).data(),  frame.span(kAtom_y).data(),
                                  frame.span(kAtom_z).data(),  frame.span(kAtom_vx).data(),
                                  frame.span(kAtom_vy).data(), frame.span(kAtom_vz).data()};
    for (int i = 0; i < 3; ++i)
    {
        const double w2 = kSpring * metal.velocity_impulse.scale() / static_cast<double>(start.span(kAtom_mass)[i]);
        const double w = std::sqrt(w2);
        const double t = kSteps * kDt;
        for (int d = 0; d < 3; ++d)
        {
            const double x0 = cols0[d][i] - kCentre;
            const double v0 = cols0[3 + d][i];
            const auto want = reference(x0, v0, w2, kDt, kSteps);
            const double x = cols[d][i] - kCentre;
            EXPECT_NEAR(x, want[0], 1e-11) << "atom " << i << " axis " << d;
            EXPECT_NEAR(cols[3 + d][i], want[1], 1e-10) << "atom " << i << " axis " << d;
            // And the law tracks the oscillation itself (the O(h²) start-up
            // offset of the documented start is ~1e-5 Å here).
            const double exact = x0 * std::cos(w * t) + v0 / w * std::sin(w * t);
            EXPECT_NEAR(x, exact, 1e-4) << "atom " << i << " axis " << d;
        }
    }
}

// Braga & Travis: ṙ = v + ξF, ξ̇ = (Σ|F|² − k_B T0 Σ∇²U)/Q, step for step.
// At 300 K the tether's Σ|F|² is far below k_B T0 Σ∇²U, so ξ turns negative
// and moves the atoms against their forces.
TEST(GearPC, LaunchIntegratesConfigurationalThermostatWithCoreLaw)
{
    expect_configurational_steps_match_reference(kSpring, 150);
}

// An inverted tether has Σ∇²U = −9|k| in every configuration: the published
// feedback uses the sums, not their ratio, so the run goes on (ξ̇ > 0) and
// still follows the equations of motion.
TEST(GearPC, LaunchIntegratesConfigurationalThermostatThroughNegativeLaplacian)
{
    expect_configurational_steps_match_reference(-kSpring, 20);
}

TEST(GearPC, BuildRejectsZeroMass)
{
    cpu::Frame frame = tethered_atoms();
    frame.span(kAtom_mass)[1] = 0;
    cpu::Context context;
    cpu::md::GearPC gear{0.002};
    EXPECT_THROW(gear.build({context, frame}), std::invalid_argument);
}
