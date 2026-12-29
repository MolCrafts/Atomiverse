/// @file cpu/dynamics/deform_wiggle.cpp
/// @brief End-of-step sinusoidal strain and exchange-time velocity jumps.
#include "atomiverse/cpu/dynamics/deform_wiggle.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/sllod_flow.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/frame/frame.h"

#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace ATV::cpu::md
{
namespace
{
constexpr int kRow[] = {0, 1, 2, 1, 0, 0};
constexpr int kColumn[] = {0, 1, 2, 2, 2, 1};
constexpr double kTurn = 2 * std::numbers::pi;
} // namespace

DeformWiggle::DeformWiggle(int axis, double amplitude, double period, Remap remap, BigInt elapsed_steps)
    : axis_(axis), amplitude_(amplitude), period_(period), remap_(remap), elapsed_steps_(elapsed_steps)
{
    if (axis < 0 || axis > 5 || elapsed_steps < 0)
        throw std::invalid_argument("DeformWiggle: require axis 0..5 and nonnegative elapsed_steps");
    if (!std::isfinite(amplitude) || !std::isfinite(period) || period <= 0 ||
        !std::isfinite(kTurn / period * amplitude))
        throw std::invalid_argument("DeformWiggle: require finite amplitude and rate and positive finite period");
    if (remap != Remap::position && remap != Remap::velocity)
        throw std::invalid_argument("DeformWiggle: invalid remap");
}

std::vector<DefaultBinding> DeformWiggle::default_bindings() const
{
    using P = ATV::md::Phase;
    const auto deform = ATV::make_binding(P::end_of_step, -45);
    if (remap_ == Remap::velocity)
        return {ATV::make_binding(P::pre_exchange, 0), deform};
    return {deform};
}

void DeformWiggle::set_timestep(double dt)
{
    if (!std::isfinite(dt) || dt <= 0)
        throw std::invalid_argument("DeformWiggle: timestep must be finite and positive");
    dt_ = dt;
}

double DeformWiggle::phase_(BigInt steps) const
{
    if (!dt_)
        throw std::invalid_argument("DeformWiggle: install an integrator with a timestep");
    // Reduce time before evaluating the angle, including for a late restart.
    const long double t = static_cast<long double>(steps) * dt_.value();
    return kTurn * static_cast<double>(std::remainder(t, static_cast<long double>(period_)) / period_);
}

void DeformWiggle::build(const BuildContext& ctx)
{
    const auto& box = ctx.frame.box;
    auto h = box.cell();
    for (int i = 0; i < 3; ++i)
    {
        if (!box.periodic()[i] || h(i, i) <= 0)
            throw std::invalid_argument("DeformWiggle: require positive periodic edges");
        for (int j = 0; j < 3; ++j)
        {
            if (!std::isfinite(h(i, j)) || (i > j && h(i, j) != 0))
                throw std::invalid_argument("DeformWiggle: require a finite upper triangular cell");
        }
    }
    auto& entry = h(kRow[axis_], kColumn[axis_]);
    reference_ = entry - amplitude_ * std::sin(phase_(elapsed_steps_));
    rate_ = 0;
    const double excursion = std::abs(amplitude_);
    if (!std::isfinite(std::abs(reference_) + excursion))
        throw std::invalid_argument("DeformWiggle: nonfinite cell excursion");
    // Check the whole cycle at the smallest parallel edge and largest tilt.
    if (axis_ < 3)
    {
        entry = reference_ - excursion;
        if (entry <= 0)
            throw std::invalid_argument("DeformWiggle: amplitude reaches a nonpositive edge");
    }
    else
    {
        entry = std::abs(reference_) + excursion;
        if (2 * std::abs(amplitude_ * std::sin(phase_(1) / 2)) >= 0.5 * h(kRow[axis_], kRow[axis_]))
            throw std::invalid_argument("DeformWiggle: ambiguous tilt increment, reduce the timestep");
    }
    for (int d = 3; d < 6; ++d)
    {
        if (std::abs(h(kRow[d], kColumn[d])) > 0.5 * h(kRow[d], kRow[d]))
            throw std::invalid_argument("DeformWiggle: cycle requires a box flip");
    }
}

void DeformWiggle::remap_velocity_(const LaunchContext& ctx) const
{
    if (rate_ == 0)
        return;
    auto& f = ctx.frame;
    const int n = owned_count(ctx);
    StorageReal* x = f.span(kAtom_x);
    StorageReal* y = f.span(kAtom_y);
    StorageReal* z = f.span(kAtom_z);
    StorageReal* velocities[] = {f.span(kAtom_vx), f.span(kAtom_vy), f.span(kAtom_vz)};
    auto* v = velocities[kRow[axis_]];
    auto* images = f.span(kAtom_image).data();
    const int j = kColumn[axis_];
    // The normal exchange sees primary-cell rows and cannot repeat the jump.
    [[maybe_unused]] const int team = device::team_for(n, 8192);
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
    for (int a = 0; a < n; ++a)
    {
        double rx = x[a];
        double ry = y[a];
        double rz = z[a];
        auto* image = images + 3 * static_cast<std::size_t>(a);
        const auto before = image[j];
        f.box.wrap_into(rx, ry, rz, image);
        x[a] = rx;
        y[a] = ry;
        z[a] = rz;
        v[a] -= rate_ * (image[j] - before);
    }
}

void DeformWiggle::launch(const LaunchContext& ctx)
{
    if (ctx.at(ATV::md::Phase::pre_exchange))
    {
        remap_velocity_(ctx);
        return;
    }
    if (ctx.step >= std::numeric_limits<BigInt>::max() - elapsed_steps_)
        throw std::overflow_error("DeformWiggle: elapsed step overflow");
    const double phase = phase_(elapsed_steps_ + ctx.step + 1);
    rate_ = (kTurn / period_) * amplitude_ * std::cos(phase);
    const int i = kRow[axis_];
    const int j = kColumn[axis_];
    auto& f = ctx.frame;
    auto h = f.box.cell();
    const double old = h(i, j);
    const double next = reference_ + amplitude_ * std::sin(phase);
    if (next == old)
        return;
    const auto inverse = f.box.inv_cell();
    h(i, j) = next;
    f.box.set_cell(h);
    if (remap_ == Remap::velocity && i != j)
        return;

    // H_new H_old^-1 r changes only row i by delta * fractional[j].
    // With fixed lab positions only the symmetric lower-bound shift remains.
    StorageReal* coords[] = {f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z)};
    auto* out = coords[i];
    const int n = owned_count(ctx);
    [[maybe_unused]] const int team = device::team_for(n, 4096);
    const auto update = [n, team, out](auto increment) {
#pragma omp parallel for simd schedule(static) num_threads(team) if (team > 1)
        for (int a = 0; a < n; ++a)
            out[a] += increment(a);
    };
    if (remap_ == Remap::velocity)
    {
        const double shift = ATV::md::sllod_edge_shift(old, next, axis_);
        update([shift](int) { return shift; });
    }
    else if (inverse(j, (j + 1) % 3) == 0 && inverse(j, (j + 2) % 3) == 0)
    {
        const double scale = (next - old) * inverse(j, j);
        update([&](int a) { return scale * coords[j][a]; });
    }
    else
    {
        const double dx = (next - old) * inverse(j, 0);
        const double dy = (next - old) * inverse(j, 1);
        const double dz = (next - old) * inverse(j, 2);
        update([&](int a) { return dx * coords[0][a] + dy * coords[1][a] + dz * coords[2][a]; });
    }
}
} // namespace ATV::cpu::md
