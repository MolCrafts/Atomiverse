/// @file cpu/dynamics/adaptive_timestep.cpp
#include "atomiverse/cpu/dynamics/adaptive_timestep.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/frame/group_mask.h"

namespace ATV::cpu::md
{
namespace
{
constexpr double inactive = 1e20;
double norm(double a, double b, double d) noexcept
{
    const double square = a * a + b * b + d * d;
    if (std::isnormal(square) || (a == 0 && b == 0 && d == 0))
        return std::sqrt(square);
    return std::hypot(a, b, d);
}

// For a trial h the drift is h(v + ha/2). Reducing h once by X/|drift|
// is equivalent to taking min(h, X/|v + ha/2|), without forming h^2.
// The work estimate bounds |f||v| even for perpendicular vectors.
double drift_interval(const std::array<double, 3>& velocity, const std::array<double, 3>& force, double half_accel,
                      double x, auto energy) noexcept
{
    const auto& [vx, vy, vz] = velocity;
    const auto& [fx, fy, fz] = force;
    const double v = norm(vx, vy, vz);
    const double f = norm(fx, fy, fz);
    if (!std::isfinite(v) || !std::isfinite(f))
        return -1;
    double h = v > 0 ? std::min(inactive, x / v) : inactive;
    if (f == 0)
        return h;
    const double ratio = x / f;
    const double hf = std::isnormal(ratio) && std::isnormal(ratio / half_accel)
                          ? std::sqrt(ratio / half_accel)
                          : std::sqrt(x) / std::sqrt(f) / std::sqrt(half_accel);
    h = std::min(h, hf);
    if constexpr (!std::is_same_v<decltype(energy), std::nullopt_t>)
    {
        if (v > 0)
        {
            const double work = energy / f;
            h = std::min(h, std::isnormal(work) ? work / v : (energy / v) / f);
        }
    }
    const double k = h * half_accel;
    const double speed = norm(vx + k * fx, vy + k * fy, vz + k * fz);
    return speed > 0 ? std::min(h, x / speed) : h;
}
} // namespace

AdaptiveTimestep::AdaptiveTimestep(double xmax, int every, std::optional<double> tmin, std::optional<double> tmax,
                                   std::optional<double> emax, std::optional<int> group_mask)
    : xmax_(xmax), every_(every), tmin_(tmin), tmax_(tmax), emax_(emax), group_mask_(group_mask)
{
    const auto positive = [](double x) { return std::isfinite(x) && x > 0; };
    if (!positive(xmax) || every < 1 || (emax && !positive(*emax)) || (group_mask && *group_mask <= 0))
        throw std::invalid_argument("AdaptiveTimestep: use finite positive xmax, every, emax and group_mask");
    if ((tmin && (!std::isfinite(*tmin) || *tmin < 0)) || (tmax && !positive(*tmax)) ||
        (tmax && tmin && *tmin >= *tmax))
        throw std::invalid_argument("AdaptiveTimestep: use finite bounds 0 <= tmin < tmax");
}

void MD::set_adaptive_timestep(double xmax, int every, std::optional<double> tmin, std::optional<double> tmax,
                               std::optional<double> emax, std::optional<int> group_mask)
{
    if (this->live_ || adaptive_timestep())
        throw std::logic_error("set_adaptive_timestep must be called once before run");
    this->on(ATV::md::Phase::end_of_step)
        .add(AdaptiveTimestep{xmax, every, tmin, tmax, emax, group_mask}, std::numeric_limits<int>::max());
}

const AdaptiveTimestep* MD::adaptive_timestep() const
{
    for (const auto& binding : mounted())
    {
        if (const auto* selector = dynamic_cast<const AdaptiveTimestep*>(binding.component))
            return selector;
    }
    return nullptr;
}

double MD::timestep() const
{
    const TimestepProvider* provider = nullptr;
    this->for_each_pending([&](const Component& c) {
        if (const auto* p = c.as_timestep_provider())
            provider = p;
    });
    if (!provider)
        throw std::logic_error("MD.timestep requires a timestep provider");
    return provider->timestep();
}

void MD::prepare_adaptive_step_(Frame& frame)
{
    if (respa_)
        throw std::invalid_argument("AdaptiveTimestep does not support rRESPA");
    AdaptiveTimestep* selector = nullptr;
    VelocityVerlet* verlet = nullptr;
    const auto components = this->plan().components();
    for (auto* component : components)
    {
        if (!component)
            throw std::logic_error("AdaptiveTimestep: empty component in MD plan");
        if (auto* cap = dynamic_cast<AdaptiveTimestep*>(component))
        {
            if (selector)
                throw std::logic_error("AdaptiveTimestep: multiple selectors in MD plan");
            selector = cap;
        }
        if (!component->as_timestep_provider() && !dynamic_cast<Integrator*>(component))
            continue;
        auto* provider = dynamic_cast<VelocityVerlet*>(component);
        if (verlet || !provider)
            throw std::invalid_argument("AdaptiveTimestep requires one VelocityVerlet integrator");
        verlet = provider;
    }
    if (!selector || !verlet || !std::isfinite(verlet->timestep()) || verlet->timestep() <= 0)
        throw std::invalid_argument("AdaptiveTimestep requires VelocityVerlet with positive finite dt");
    selector->verlet_ = verlet;
    auto& consumers = selector->consumers_;
    consumers.clear();
    for (auto* component : components)
    {
        if (auto* consumer = component->as_timestep_consumer())
        {
            if (!consumer->supports_adaptive_timestep())
                throw std::invalid_argument(component->name() + " requires a fixed timestep");
            if (std::ranges::find(consumers, consumer) == consumers.end())
                consumers.push_back(consumer);
        }
    }
    selector->select_({this->backend_->context(), frame}, this->step_counter_);
}

void AdaptiveTimestep::select_(const LaunchContext& ctx, BigInt completed)
{
    const auto& frame = ctx.frame;
    const int n = owned_count(ctx);
    if (group_mask_ && !frame.has("atoms", "group_mask"))
        throw std::invalid_argument("AdaptiveTimestep: supply atoms.group_mask");
    const int* masks = group_mask_ ? frame.span(kAtomGroupMask).data() : nullptr;
    const auto* mass = frame.span(kAtom_mass).data();
    const auto* vx = frame.span(kAtom_vx).data();
    const auto* vy = frame.span(kAtom_vy).data();
    const auto* vz = frame.span(kAtom_vz).data();
    const auto* fx = frame.span(kAtom_fx).data();
    const auto* fy = frame.span(kAtom_fy).data();
    const auto* fz = frame.span(kAtom_fz).data();
    const auto& units = ctx.runtime.units;
    const double c = units.velocity_impulse.scale();
    const double x = xmax_;
    double dt = inactive;
    const int team = device::team_for(n, 4096);
    const auto estimate = [&](auto energy) {
        const auto candidate = [&](int i) noexcept -> double {
            if (masks)
            {
                if (masks[i] < 0)
                    return -1;
                if (!(masks[i] & *group_mask_))
                    return inactive;
            }
            if (mass[i] == 0)
                return inactive;
            return drift_interval({vx[i], vy[i], vz[i]}, {fx[i], fy[i], fz[i]}, 0.5 * c / mass[i], x, energy);
        };
        if (team == 1)
        {
            for (int i = 0; i < n; ++i)
                dt = std::min(dt, candidate(i));
        }
        else
        {
#pragma omp parallel for schedule(static) num_threads(team) reduction(min : dt)
            for (int i = 0; i < n; ++i)
            {
                dt = std::min(dt, candidate(i));
            }
        }
    };
    if (emax_)
    {
        estimate(*emax_ / std::sqrt(c * units.kinetic_energy.scale()));
    }
    else
    {
        estimate(std::nullopt);
    }
#ifdef ATV_HAS_MPI
    if (multi_rank_dd(ctx.runtime))
        MPI_Allreduce(MPI_IN_PLACE, &dt, 1, MPI_DOUBLE, MPI_MIN, ctx.runtime.md.dd->cart_comm);
#endif
    if (dt < 0)
    {
        throw std::invalid_argument(
            "AdaptiveTimestep: supply finite velocities and forces and nonnegative atoms.group_mask");
    }
    if (tmin_)
        dt = std::max(dt, *tmin_);
    if (tmax_)
        dt = std::min(dt, *tmax_);
    if (!std::isfinite(dt) || dt <= 0)
        throw std::invalid_argument("AdaptiveTimestep: estimated interval must be finite and positive");
    if (dt == verlet_->dt_)
        return;
    auto& clock = ctx.runtime.md.clock;
    clock = {completed, clock.time_at(completed, verlet_->dt_)};
    verlet_->dt_ = dt;
    for (auto* consumer : consumers_)
        consumer->publish_timestep(dt, units);
}
} // namespace ATV::cpu::md
