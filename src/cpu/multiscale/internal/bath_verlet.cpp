/// @file cpu/multiscale/internal/bath_verlet.cpp
#include "atomiverse/cpu/multiscale/internal/bath_verlet.h"

#include <cmath>
#include <limits>
#include <stdexcept>

#include "compensated_sum.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{

double checked(long double value)
{
    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<double>::max())
        throw std::invalid_argument("BathVerlet: value outside the finite double range");
    const auto result = static_cast<double>(value);
    if (value != 0 && result == 0)
        throw std::invalid_argument("BathVerlet: nonzero value rounds to zero");
    return result;
}

void require_finite(const Vec3& value)
{
    if (!std::isfinite(value.x()) || !std::isfinite(value.y()) || !std::isfinite(value.z()))
        throw std::invalid_argument("BathVerlet: nonfinite sample or integration stage");
}

} // namespace

BathVerlet::BathVerlet(double dt, double kinetic_mass, double friction, double thermal_energy)
    : dt_(dt), mass_(kinetic_mass), coupled_(friction > 0)
{
    if (!std::isfinite(dt) || dt <= 0 || !std::isfinite(kinetic_mass) || kinetic_mass <= 0 ||
        !std::isfinite(friction) || friction < 0 || !std::isfinite(thermal_energy) || thermal_energy < 0)
        throw std::invalid_argument("BathVerlet: require positive step and mass, nonnegative friction and kBT");

    // Keep the variance in extended range until the square root. It can overflow
    // or underflow double even when the noise amplitude is representable.
    const long double damping = static_cast<long double>(friction) * dt;
    kick_ = checked(0.5L * dt / mass_);
    decay_ = static_cast<double>(std::exp(-damping));
    noise_ = checked(std::sqrt(-std::expm1(-2 * damping) * thermal_energy / mass_));
    if (0.5 * dt == 0 || kick_ == 0 || (coupled_ && thermal_energy > 0 && noise_ == 0))
        throw std::invalid_argument("BathVerlet: unresolved half step, kick or noise amplitude");
}

BathDrift BathVerlet::drift(const Vec3& position, const Vec3& velocity, const Vec3& force, const Vec3& normal) const
{
    require_finite(normal);
    const auto before = finish(velocity, force);
    const auto midpoint = position + before * (0.5 * dt_);
    require_finite(midpoint);
    if (!coupled_)
    {
        const auto endpoint = position + before * dt_;
        require_finite(endpoint);
        return {before, midpoint, before, endpoint, 0, Vec3::zeros()};
    }

    const auto after = before * decay_ + normal * noise_;
    require_finite(after);
    const auto endpoint = midpoint + after * (0.5 * dt_);
    require_finite(endpoint);

    Vec3 impulse;
    CompensatedSum squared_speed;
    for (int i = 0; i < 3; ++i)
    {
        const long double left = before[i];
        const long double right = after[i];
        impulse[i] = checked(mass_ * (right - left));
        squared_speed.add_product(right, right);
        squared_speed.add_product(-left, left);
    }
    CompensatedSum heat;
    heat.add(squared_speed, 0.5L * mass_);
    return {before, midpoint, after, endpoint, heat.value(), impulse};
}

Vec3 BathVerlet::finish(const Vec3& after, const Vec3& force) const
{
    const auto velocity = after + force * kick_;
    require_finite(velocity);
    return velocity;
}

} // namespace ATV::cpu::multiscale::internal
