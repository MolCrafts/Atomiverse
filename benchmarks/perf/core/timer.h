/// @file benchmarks/perf/core/timer.h
/// @brief What atv_perf times: any driver, or any component mounted in one.
///
/// A driver is timed as a whole, by wall clock around its run. A component is
/// timed where it works, inside a driver: its sample is the time the driver's
/// own profile gives that one object, so the neighbor list, the integrator and
/// every other component of the run stay out of the number.
///
///     Timer timer(s, sim, frame, steps);          // the driver
///     Timer timer(s, sim, thermostat, frame, steps); // one part of it
///     timer.warmup();
///     timer.measure();
///
/// Nothing here names an algorithm or a backend: a new driver or component
/// needs no change of this file.
#pragma once

#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "atomiverse/core/driver_template.h"
#include "atomiverse/cpu/frame/frame.h"
#include "perf.h"

namespace atv_perf
{

namespace detail
{
template <class PhaseEnum, class DeviceTag>
void as_driver(const ATV::Driver<PhaseEnum, DeviceTag>& driver);
} // namespace detail

/// @brief A driver of either backend, with any phase enum.
template <class D>
concept AnyDriver = requires(const D& driver) { detail::as_driver(driver); };

/// @brief A component of either backend.
template <class C>
concept AnyComponent = std::is_polymorphic_v<C> && !AnyDriver<C> && requires(const C& component) {
    component.name();
    component.default_bindings();
    component.profile_category();
};

/// @brief Advance @p driver by @p steps of its own unit on @p frame.
///
/// A loop takes the budget (`run(frame, steps)`); a single evaluation is
/// repeated (`run(frame)`, `calc_forces(frame)`, `calc_energy(frame)`).
/// @throws std::runtime_error when a loop stops before its budget: the sample
///         would not cover the units it claims.
template <AnyDriver D>
void advance(D& driver, ATV::cpu::Frame& frame, BigInt steps)
{
    if constexpr (requires { driver.run(frame, steps); })
    {
        const auto done = static_cast<BigInt>(driver.run(frame, steps));
        if (done != steps)
        {
            throw std::runtime_error("the driver stopped after " + std::to_string(done) + " of " +
                                     std::to_string(steps) + " steps (lower --steps)");
        }
    }
    else
    {
        for (BigInt k = 0; k < steps; ++k)
        {
            if constexpr (requires { driver.run(frame); })
            {
                driver.run(frame);
            }
            else if constexpr (requires { driver.calc_forces(frame); })
            {
                driver.calc_forces(frame);
            }
            else
            {
                driver.calc_energy(frame);
            }
        }
    }
}

/// @brief One thing to time: a driver, or a component inside a driver.
///
/// Borrows everything it is given. Build the driver first or let the first run
/// do it; `measure` attaches the engine profile when --timing asks for one.
/// @tparam Advance Optionally select a specific driver operation for each sample.
template <AnyDriver D, auto Advance = advance<D>>
class Timer
{
  public:
    /// @brief Time the whole driver.
    /// @param steps Steps (or evaluations) of one sample.
    Timer(Session& session, D& driver, ATV::cpu::Frame& frame, BigInt steps)
        : session_(session), driver_(driver), frame_(frame), steps_(steps)
    {
        session_.set_timed("driver", driver_.plan().node_name(), "");
    }

    /// @brief Time @p component alone; it has to be mounted in @p driver.
    template <AnyComponent C>
    Timer(Session& session, D& driver, const C& component, ATV::cpu::Frame& frame, BigInt steps)
        : session_(session), driver_(driver), frame_(frame), steps_(steps), component_(mounted(driver, component))
    {
        session_.set_timed("component", component.name(), driver_.plan().node_name());
    }

    /// @brief Untimed work before every warm-up run and every sample, e.g.
    ///        putting the start geometry back for an optimizer.
    void set_reset(std::function<void()> reset) { reset_ = std::move(reset); }

    /// @brief The --warmup runs, at the profile level of the samples.
    void warmup()
    {
        instrument();
        session_.warmup([this] {
            if (reset_)
                reset_();
            Advance(driver_, frame_, steps_);
        });
    }

    /// @brief The --repeats samples.
    void measure()
    {
        instrument();
        Measurement m;
        m.units = static_cast<double>(steps_);
        m.unit = unit();
        m.reset = reset_;
        m.run = [this] { Advance(driver_, frame_, steps_); };
        if (component_)
            m.recorded = [this] { return driver_.profile().stat_of(component_).total_s; };
        session_.measure(m);
        if (component_)
            session_.metric("launches", static_cast<double>(driver_.profile().stat_of(component_).calls), "count");
        session_.attach(driver_);
    }

  private:
    void instrument()
    {
        session_.instrument(driver_, component_ ? ATV::ProfileLevel::components : ATV::ProfileLevel::off);
    }

    [[nodiscard]] std::string_view unit() const
    {
        switch (driver_.plan().kind)
        {
        case ATV::PhaseKind::MD:
        case ATV::PhaseKind::Sampling:
            return "step";
        case ATV::PhaseKind::Minimizer:
        case ATV::PhaseKind::Path:
            return "iteration";
        default:
            return "call";
        }
    }

    /// The driver's own pointer to @p component, the key of its profile sites.
    /// Compared as complete objects: C may derive from Component at an offset.
    template <class C>
    static const void* mounted(const D& driver, const C& component)
    {
        for (const auto& binding : driver.mounted())
        {
            if (dynamic_cast<const void*>(binding.component) == dynamic_cast<const void*>(&component))
                return binding.component;
        }
        throw std::logic_error("component '" + component.name() + "' is not mounted in the driver to time");
    }

    Session& session_;
    D& driver_;
    ATV::cpu::Frame& frame_;
    BigInt steps_;
    const void* component_ = nullptr;
    std::function<void()> reset_;
};

// nvcc 13.2 does not deduce D when the default of Advance depends on it.
template <AnyDriver D>
Timer(Session&, D&, ATV::cpu::Frame&, BigInt) -> Timer<D>;
template <AnyDriver D, AnyComponent C>
Timer(Session&, D&, const C&, ATV::cpu::Frame&, BigInt) -> Timer<D>;

} // namespace atv_perf
