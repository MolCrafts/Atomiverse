/// @file cpu/multiscale/internal/thermal_window.cpp
#include "atomiverse/cpu/multiscale/internal/thermal_window.h"

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

#include "atomiverse/cpu/finite_element/weak_form.h"
#include "atomiverse/cpu/multiscale/internal/sliding_transfer.h"
#include "atomiverse/cpu/multiscale/internal/thermal_patch.h"
#include "atomiverse/cpu/multiscale/internal/thermal_step.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{
constexpr int steps = 4;

std::string_view checked_profile(const Frame& frame)
{
    try
    {
        (void)frame.meta.get(kKinetic);
        (void)frame.meta.get(kStressKinetic);
        return units::frame_profile(frame);
    }
    catch (const meta_error& error)
    {
        throw std::invalid_argument(error.what());
    }
}

std::array<double, 3> lengths(const Frame& frame)
{
    return {frame.box.length(0), frame.box.length(1), frame.box.length(2)};
}

// Match the kinetic observable on all owned rows, including atoms outside the
// patch. Do not depend on the cached values being current at this boundary.
void publish(Frame& frame, const ThermalPatch& patch, const ThermalStep& out, double scale)
{
    const Frame& input = frame;
    const auto mass = input.span(kAtom_mass);
    const auto vx = input.span(kAtom_vx);
    const auto vy = input.span(kAtom_vy);
    const auto vz = input.span(kAtom_vz);
    std::vector<int> member(frame.nlocal(), -1);
    for (std::size_t i = 0; i < patch.rows.size(); ++i)
        member[patch.rows[i]] = static_cast<int>(i);
    std::array<long double, 6> sums{};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if (!std::isfinite(mass[i]) || mass[i] < 0)
            throw std::invalid_argument("thermal window requires finite nonnegative masses");
        const auto v = member[i] < 0 ? Vec3{vx[i], vy[i], vz[i]} : out.contact.velocities[member[i]];
        const long double m = mass[i];
        sums[0] += m * v.x() * v.x();
        sums[1] += m * v.y() * v.y();
        sums[2] += m * v.z() * v.z();
        sums[3] += m * v.x() * v.y();
        sums[4] += m * v.x() * v.z();
        sums[5] += m * v.y() * v.z();
    }
    MetaF64x6 stress{};
    for (std::size_t d = 0; d < stress.size(); ++d)
    {
        stress[d] = static_cast<double>(scale * sums[d]);
        if (!std::isfinite(stress[d]))
            throw std::invalid_argument("unrepresentable kinetic stress");
    }
    const auto kinetic = static_cast<double>(0.5L * scale * (sums[0] + sums[1] + sums[2]));
    if (!std::isfinite(kinetic))
        throw std::invalid_argument("unrepresentable kinetic energy");

    auto& energy = frame.meta.get(kKinetic);
    auto& tensor = frame.meta.get(kStressKinetic);
    const auto x = frame.span(kAtom_vx);
    const auto y = frame.span(kAtom_vy);
    const auto z = frame.span(kAtom_vz);
    const auto temperature = frame.span(fem::Conduction::kUnknowns[0].value);
    for (std::size_t i = 0; i < patch.rows.size(); ++i)
    {
        const int row = patch.rows[i];
        x[row] = out.contact.velocities[i].x();
        y[row] = out.contact.velocities[i].y();
        z[row] = out.contact.velocities[i].z();
    }
    std::ranges::copy(out.temperatures, temperature.data());
    energy = kinetic;
    tensor = stress;
}
} // namespace

ThermalWindow::ThermalWindow(const Frame& frame, double volumetric_capacity, double conductivity, double dt,
                             double conductance, ThermalTrace trace)
    : surface_(thermal_surface(frame)),
      solid_(surface_.nodes, surface_.cells, volumetric_capacity, conductivity, steps * dt),
      profile_(checked_profile(frame)), lengths_(lengths(frame)), dt_(dt), integrated_(steps * dt * conductance)
{
    if constexpr (!std::is_same_v<StorageReal, double>)
    {
        if (conductance != 0)
            throw std::invalid_argument("thermal exchange requires double velocity storage");
    }
    if (!std::isfinite(integrated_) || conductance < 0 || (conductance > 0 && !std::isnormal(integrated_)))
        throw std::invalid_argument("supply a finite nonnegative conductance resolvable over four steps");
    if (trace != ThermalTrace::Fixed && trace != ThermalTrace::Moving)
        throw std::invalid_argument("unknown thermal trace");
    if (profile_ == "lj")
        throw std::invalid_argument("thermal window requires physical units");
    const auto run = profile_ == "electronic" ? units::UnitSystem::electronic() : units::from_style(profile_);
    scale_ = run.kinetic_energy.scale();
    boltzmann_ = run.boltzmann_constant();
    auto patch = thermal_patch(frame);
    count_ = frame.nlocal();
    mass_ = patch.mass;
    // A subnormal conversion can change the inferred mode temperature even
    // when the kinetic observable in the original units is well resolved.
    if (!std::isnormal(mass_ * scale_))
        throw std::invalid_argument("unrepresentable kinetic mass");
    tags_ = std::move(patch.tags);
    previous_ = std::move(patch.positions);
    const std::array<std::span<const Vec3>, 2> start{previous_, previous_};
    auto initial = sliding_weights(surface_.x_axis, surface_.y_axis, start);
    if (trace == ThermalTrace::Fixed)
        fixed_ = std::move(initial.weights);
    accumulated_.resize(surface_.top.size());
}

std::optional<ThermalExchange> ThermalWindow::sample(Frame& frame, BigInt step, double dt)
{
    if (step <= 0 || step - 1 != step_ || dt != dt_)
        throw std::invalid_argument("sample consecutive steps with the original time step");
    if (checked_profile(frame) != profile_ || lengths(frame) != lengths_)
        throw std::invalid_argument("keep the thermal window units and cell fixed");
    auto patch = thermal_patch(frame);
    if (frame.nlocal() != count_ || patch.tags != tags_ || patch.mass != mass_)
        throw std::invalid_argument("keep thermal membership and mass fixed");
    const auto current = thermal_surface(frame);
    const auto same = [](const Vec3& a, const Vec3& b) { return a.x() == b.x() && a.y() == b.y() && a.z() == b.z(); };
    if (current.cells != surface_.cells || current.temperatures != surface_.temperatures ||
        !std::ranges::equal(current.nodes, surface_.nodes, same))
        throw std::invalid_argument("keep the thermal mesh and its last accepted temperature field");

    const std::array<std::span<const Vec3>, 2> segment{previous_, patch.positions};
    auto path = sliding_weights(surface_.x_axis, surface_.y_axis, segment);
    for (std::size_t i = 0; i < path.weights.size(); ++i)
        path.weights[i] = accumulated_[i] + path.weights[i] / steps;
    path.events += crossings_;
    std::optional<ThermalExchange> result;
    if (step % steps == 0)
    {
        auto weights = fixed_.empty() ? std::move(path.weights) : fixed_;
        auto out = thermal_step(solid_, surface_.top, patch.positions, patch.velocities, surface_.temperatures, weights,
                                integrated_, mass_ * scale_, boltzmann_);
        const auto& contact = out.contact;
        result.emplace(ThermalExchange{contact.heat, contact.initial_temperature, contact.final_temperature,
                                       contact.entropy, path.events, std::move(weights),
                                       std::move(out.contact.temperatures)});
        publish(frame, patch, out, scale_);
        surface_.temperatures = std::move(out.temperatures);
        std::ranges::fill(accumulated_, 0.);
        crossings_ = 0;
    }
    else
    {
        accumulated_ = std::move(path.weights);
        crossings_ = path.events;
    }
    previous_ = std::move(patch.positions);
    step_ = step;
    return result;
}

} // namespace ATV::cpu::multiscale::internal
