/// @file cpu/multiscale/internal/j2_increment.cpp
#include "atomiverse/cpu/multiscale/internal/j2_increment.h"

#include <algorithm>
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
    if (!(std::abs(value) <= std::numeric_limits<double>::max()) || (value != 0 && static_cast<double>(value) == 0))
        throw std::invalid_argument("J2Increment: result outside the supported stress or energy range");
    return static_cast<double>(value);
}

// A pressure based on (a + b) + c can lose a resolved trace when a and c cancel.
double tensor_trace(const J2Tensor& value)
{
    CompensatedSum sum;
    for (int i = 0; i < 3; ++i)
        sum.add(value[i]);
    return sum.value();
}

// Difference first: a purely spherical strain cannot perturb the flow direction.
long double deviatoric(const J2Tensor& value, int i)
{
    const long double x = value[i];
    return ((x - value[(i + 1) % 3]) + (x - value[(i + 2) % 3])) / 3;
}

struct ElasticStrain
{
    long double trace, plastic_length;
    std::array<long double, 6> deviator;

    [[nodiscard]] long double squared_norm() const
    {
        long double value = 0;
        for (int i = 0; i < 6; ++i)
            value += (i < 3 ? 1 : 2) * deviator[i] * deviator[i];
        return value;
    }
};

// Reconstruct the old elastic state without projecting an inadmissible restart onto the yield surface.
// The same bounds on the trial ensure its history can be used for the next increment.
ElasticStrain elastic_part(const J2Tensor& strain, const J2History& history, double shear, double yield,
                           double hardening, bool flowing)
{
    const auto& p = history.plastic;
    const long double alpha = history.alpha;
    const auto finite = [](double value) { return std::isfinite(value); };
    if (!std::ranges::all_of(strain, finite) || !std::ranges::all_of(p, finite) || !std::isfinite(alpha) || alpha < 0)
        throw std::invalid_argument("J2Increment: expected finite strains and nonnegative equivalent strain");

    // Accumulated plastic path length bounds the norm of the final plastic strain by the triangle inequality.
    constexpr long double epsilon = std::numeric_limits<double>::epsilon();
    constexpr long double tolerance = 256 * epsilon;
    long double length2 = 0;
    for (int i = 0; i < 6; ++i)
        length2 += (i < 3 ? 1.L : 2.L) * p[i] * p[i];
    const long double trace = tensor_trace(p);
    const long double length = std::sqrt(2 * length2 / 3);
    if (std::abs(trace) > std::min(tolerance * alpha, std::sqrt(epsilon * length2)) || length > (1 + tolerance) * alpha)
        throw std::invalid_argument("J2Increment: incompatible plastic strain and equivalent strain");

    ElasticStrain result{tensor_trace(strain), length, {}};
    for (int i = 0; i < 6; ++i)
    {
        result.deviator[i] =
            i < 3 ? deviatoric(strain, i) - deviatoric(p, i) : static_cast<long double>(strain[i]) - p[i];
    }
    const long double q = 2.L * shear * std::sqrt(1.5L * result.squared_norm());
    const long double strength = yield + hardening * alpha;
    // When plastic strain nearly equals total strain, even a small absolute
    // error in their difference can erase the yield stress on restart.
    const long double roundoff = tolerance * (strength + shear * std::sqrt(length2));
    const long double limit = std::sqrt(epsilon) * strength;
    if (q > strength + std::min(roundoff, limit) || (flowing && strength - q > limit) ||
        strength > std::numeric_limits<double>::max())
        throw std::invalid_argument("J2Increment: state outside the current yield surface");
    return result;
}

// Both ends must admit a restart, including stress components that do not
// contribute to the current increment's work.
J2Tensor recover_stress(const J2Tensor& strain, const J2Tensor& p, const ElasticStrain& state, double bulk,
                        double shear, double lambda)
{
    J2Tensor stress{};
    for (int i = 3; i < 6; ++i)
        stress[i] = checked(2 * shear * state.deviator[i]);

    // For a diagonal stress, use the Lamé form when its two terms have less
    // cancellation than the pressure plus the deviator (e.g. ν=0 transverse loading).
    const long double plastic_trace = tensor_trace(p);
    for (int i = 0; i < 3; ++i)
    {
        const long double normal = 2 * shear * (static_cast<long double>(strain[i]) - p[i] + plastic_trace / 3);
        const long double spherical = lambda * state.trace;
        if (std::abs(normal) + std::abs(spherical) <=
            std::abs(2 * shear * state.deviator[i]) + std::abs(bulk * state.trace))
        {
            stress[i] = checked(normal + spherical);
        }
        else
        {
            stress[i] = checked(2 * shear * state.deviator[i] + bulk * state.trace);
        }
    }
    return stress;
}

} // namespace

J2Increment::J2Increment(double young, double poisson, double yield, double hardening)
    : yield_(yield), hardening_(hardening)
{
    const auto positive = [](double x) { return x > 0 && std::isfinite(x); };
    if (!positive(young) || !(poisson > -1 && poisson < 0.5) || !positive(yield) || !positive(hardening))
        throw std::invalid_argument("J2Increment: expected positive moduli and yield stress, -1 < Poisson ratio < 0.5");
    bulk_ = young / (3 * (1 - 2 * poisson));
    shear_ = young / (2 * (1 + poisson));
    lambda_ = 2 * poisson * shear_ / (1 - 2 * poisson);
    if (!positive(bulk_) || !positive(shear_) || !positive(3 * shear_ + hardening_) || !std::isfinite(lambda_))
        throw std::invalid_argument("J2Increment: unresolved elastic or plastic modulus");
}

J2Point J2Increment::trial(const J2Tensor& before, const J2Tensor& after, const J2History& accepted) const
{
    const auto old = elastic_part(before, accepted, shear_, yield_, hardening_, false);
    recover_stress(before, accepted.plastic, old, bulk_, shear_, lambda_);
    checked(0.5L * bulk_ * old.trace * old.trace + shear_ * old.squared_norm());
    checked(0.5L * hardening_ * accepted.alpha * accepted.alpha);
    J2Point point{};
    point.history = accepted;
    // A repeated point on the yield surface must not accumulate plastic roundoff.
    if (before != after)
    {
        if (!std::ranges::all_of(after, [](double value) { return std::isfinite(value); }))
            throw std::invalid_argument("J2Increment: expected finite trial strain");
        // Subtract the median normal strain. This spherical shift keeps a
        // uniaxial strain intact and removes large common pressure offsets.
        std::array normal{after[0], after[1], after[2]};
        std::ranges::sort(normal);
        J2Tensor driver = after;
        for (int i = 0; i < 3; ++i)
            driver[i] -= normal[1];
        const auto next =
            fem::internal::radial_return(driver, accepted.plastic, accepted.alpha, bulk_, shear_, yield_, hardening_);
        // The two history fields must advance together. If the increment
        // rounds away, the old plastic strain must still pass the yield check.
        if (next.alpha > accepted.alpha)
        {
            point.history = {next.plastic, next.alpha};
            point.stress = next.stress;
            // Remove trace roundoff even on reversal through zero.
            for (int i = 0; i < 3; ++i)
                point.history.plastic[i] = checked(deviatoric(next.plastic, i));
        }
    }
    const auto current =
        elastic_part(after, point.history, shear_, yield_, hardening_, point.history.alpha > accepted.alpha);
    // During proportional loading, rounding the path length down on each
    // addition can violate its lower bound after many otherwise valid steps.
    // Enforce that bound only on a new candidate, after checking admissibility.
    const bool flowing = point.history.alpha > accepted.alpha;
    if (flowing)
        point.history.alpha = std::max(point.history.alpha, checked(current.plastic_length));
    const auto& p = point.history.plastic;
    const auto restored = recover_stress(after, p, current, bulk_, shear_, lambda_);
    for (int i = 0; i < 6; ++i)
    {
        if (i < 3 || !flowing)
            point.stress[i] = restored[i];
    }

    // Subtract components before projection. An increment smaller than the old trace's
    // rounding error can still have a resolved quadratic backward Euler remainder.
    ElasticStrain change{};
    long double plastic_change = 0;
    long double flow_squared = 0;
    CompensatedSum work;
    CompensatedSum elastic;
    CompensatedSum volume;
    for (int i = 0; i < 6; ++i)
    {
        const long double total = static_cast<long double>(after[i]) - before[i];
        const long double flow = static_cast<long double>(p[i]) - accepted.plastic[i];
        flow_squared += (i < 3 ? 1 : 2) * flow * flow;
        if (i < 3)
        {
            volume.add(after[i]);
            volume.add(-before[i]);
            plastic_change += flow;
        }
        change.deviator[i] = total - flow;
        const long double stress = (i < 3 ? 1.L : 2.L) * point.stress[i];
        work.add_product(stress, after[i]);
        work.add_product(-stress, before[i]);
        elastic.add_product(0.5L * stress, after[i]);
        elastic.add_product(-0.5L * stress, p[i]);
    }
    change.trace = volume.value();
    for (int i = 0; i < 3; ++i)
        change.deviator[i] -= (change.trace - plastic_change) / 3;
    const double remainder = checked(0.5L * bulk_ * change.trace * change.trace + shear_ * change.squared_norm());
    const long double alpha = point.history.alpha;
    const long double increment = alpha - accepted.alpha;
    // Associative flow requires ||Δp|| sqrt(2/3) = Δα. Quantizing only one
    // field by an ulp of a large old value must not corrupt the dissipation.
    const long double distance = std::sqrt(2 * flow_squared / 3);
    constexpr long double epsilon = std::numeric_limits<double>::epsilon();
    const long double noise = 256 * epsilon * (yield_ + hardening_ * alpha) / shear_;
    if (std::abs(distance - increment) > noise + std::sqrt(epsilon) * std::max(increment, distance))
        throw std::invalid_argument("J2Increment: unresolved plastic increment");
    point.energy = {elastic.value(), checked(0.5L * hardening_ * alpha * alpha),         checked(yield_ * increment),
                    remainder,       checked(0.5L * hardening_ * increment * increment), work.value()};
    return point;
}

} // namespace ATV::cpu::multiscale::internal
