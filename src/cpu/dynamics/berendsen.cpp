/// @file cpu/dynamics/berendsen.cpp
/// @brief CPU Berendsen weak-coupling thermostat.
#include "atomiverse/cpu/dynamics/berendsen.h"

#include "atomiverse/core/dynamics_math.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/dynamics/internal/rescale.h"

#include <cmath>
#include <stdexcept>

namespace ATV::cpu::md
{

namespace
{
double positive(double value, const char* message)
{
    if (!std::isfinite(value) || value <= 0)
        throw std::invalid_argument(message);
    return value;
}

constexpr auto kTargetError = "Berendsen: targets must be finite and positive";
constexpr auto kTimestepError = "Berendsen: timestep must be finite and positive";
} // namespace

Berendsen::Berendsen(double T_start, double tau, double dt, std::optional<double> T_stop)
    : T_start_(positive(T_start, kTargetError)), T_stop_(positive(T_stop.value_or(T_start), kTargetError)),
      tau_(positive(tau, "Berendsen: tau must be finite and positive")), dt_(positive(dt, kTimestepError)),
      T_live_(T_start)
{
}

void Berendsen::set_timestep(double timestep) { dt_ = positive(timestep, kTimestepError); }

void Berendsen::set_run_span(BigInt first, BigInt last)
{
    if (last <= first)
        throw std::invalid_argument("Berendsen: last must be greater than first");
    span_.emplace(first, last);
}

void Berendsen::set_ramp(double T_stop, BigInt nfirst, BigInt nlast)
{
    const double stop = positive(T_stop, kTargetError);
    set_run_span(nfirst, nlast);
    T_stop_ = stop;
}

void Berendsen::initialize_forces(const cpu::LaunchContext& ctx)
{
    auto& meta = ctx.frame.meta;
    thermostat_energy_ = meta.get(kThermostatEnergy);
    if (!follows_mtk_)
        meta.get(kConserved) = meta.get(kEnergy) + meta.get(kKinetic) + thermostat_energy_;
}

void Berendsen::launch(const cpu::LaunchContext& ctx)
{
    if (!ctx.at(ATV::md::Phase::end_of_step))
        return;

    const int dof = ctx.runtime.md.n_dof_global;
    if (dof > 0)
    {
        if (!span_ && T_start_ != T_stop_)
            throw std::logic_error("Berendsen: call set_run_span before running a ramp");
        if (span_)
        {
            const auto [first, last] = *span_;
            const BigInt completed = ctx.step < last ? ctx.step + 1 : ctx.step;
            T_live_ = ATV::md::ramp_target(T_start_, T_stop_, completed, first, last);
        }

        auto& meta = ctx.frame.meta;
        const double kinetic = meta.get(kKinetic);
        const double temperature = kinetic / (0.5 * dof * ctx.runtime.units.boltzmann_constant());
        if (!(temperature > 0) || !std::isfinite(temperature))
            throw std::runtime_error("Berendsen: measured temperature must be finite and positive");

        // Berendsen et al. (1984), Eq. 11. Heat removed is K - K' with K' = lambda² K.
        const double ratio = 1 + (dt_ / tau_) * (T_live_ / temperature - 1);
        if (ratio < 0 || !std::isfinite(ratio))
            throw std::runtime_error("Berendsen: invalid squared velocity scale");
        internal::rescale_velocities(ctx, ratio);
        const double removed = kinetic - meta.get(kKinetic);
        meta.get(kThermostatEnergy) += removed;
        if (follows_mtk_)
            meta.get(kConserved) -= removed;
    }
    initialize_forces(ctx);
}

} // namespace ATV::cpu::md
