/// @file cpu/scf/internal/quasiparticle_root.h
/// @brief The one root finder of the diagonal G0W0 quasiparticle equation.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace ATV::cpu::scf::internal
{

/// @brief One term strength / (ω − energy) of the correlation self-energy.
struct SelfEnergyPole
{
    double energy;   ///< [Hartree]
    double strength; ///< Not negative [Hartree²].
};

/// @brief Solve \(\omega = \varepsilon + v_x - v_{xc} + \Sigma_c(\omega)\) for the root of
///        the largest pole strength.
///
/// One root lies between each two neighbouring poles of the self-energy and one
/// outside each end. Their strengths \(Z = 1 / (1 - \Sigma_c'(\omega))\) add up to one, and
/// the strongest is the quasiparticle; the others are satellites.
/// @param center \(\varepsilon + v_x - v_{xc}\) of the orbital [Hartree].
/// @param poles Self-energy poles of the orbital in any order.
/// @param[out] root The solution, to 1e-8 Hartree. Unchanged when false is returned.
/// @return Whether the input is finite.
inline bool solve_quasiparticle(double center, std::vector<SelfEnergyPole> poles, double& root)
{
    constexpr double tolerance = 1e-8;
    const auto finite = [](const SelfEnergyPole& pole) {
        return std::isfinite(pole.energy) && std::isfinite(pole.strength);
    };
    if (!std::isfinite(center) || !std::ranges::all_of(poles, finite))
        return false;

    // A pole moves no root by more than the square root of its strength, and
    // poles closer than the tolerance act as one.
    std::erase_if(poles, [&](const SelfEnergyPole& pole) { return pole.strength <= tolerance * tolerance; });
    std::ranges::sort(poles, {}, &SelfEnergyPole::energy);
    std::size_t count = 0;
    double total = 0.0;
    for (const SelfEnergyPole pole : poles)
    {
        total += pole.strength;
        if (count > 0 && pole.energy - poles[count - 1].energy <= tolerance)
        {
            poles[count - 1].strength += pole.strength;
        }
        else
        {
            poles[count++] = pole;
        }
    }
    poles.resize(count);
    if (poles.empty())
    {
        root = center;
        return true;
    }

    // The strong roots lie around the solution for a smooth self-energy. The
    // search starts there; the start changes its length and not its result.
    constexpr double broadening = 0.01; // [Hartree]
    double start = center;
    for (int step = 0; step < 20; ++step)
    {
        double residual = start - center;
        double slope = 1.0;
        for (const SelfEnergyPole& pole : poles)
        {
            const double distance = start - pole.energy;
            const double inverse = 1.0 / (distance * distance + broadening * broadening);
            residual -= pole.strength * distance * inverse;
            slope += pole.strength * (distance * distance - broadening * broadening) * inverse * inverse;
        }
        start -= residual / std::max(slope, 1.0);
    }

    // One root lies between two poles. The poles at the ends of the interval
    // alone bound its strength, the better the closer the root is bracketed.
    struct Interval
    {
        SelfEnergyPole below;
        SelfEnergyPole above;
        double distance;
    };
    const auto bound = [](const Interval& interval, double lower, double upper) {
        const double below = upper - interval.below.energy;
        const double above = interval.above.energy - lower;
        return 1.0 / (1.0 + interval.below.strength / (below * below) + interval.above.strength / (above * above));
    };
    const double reach = std::sqrt(total);
    const SelfEnergyPole first{std::min(center, poles.front().energy) - reach, 0.0};
    const SelfEnergyPole last{std::max(center, poles.back().energy) + reach, 0.0};
    std::vector<Interval> intervals;
    intervals.reserve(count + 1);
    for (std::size_t i = 0; i <= count; ++i)
    {
        const SelfEnergyPole below = i == 0 ? first : poles[i - 1];
        const SelfEnergyPole above = i == count ? last : poles[i];
        intervals.push_back({below, above, std::max({below.energy - start, start - above.energy, 0.0})});
    }
    std::ranges::stable_sort(intervals, {}, &Interval::distance);

    double strongest = 0.0;
    double remaining = 1.0;
    for (const Interval& interval : intervals)
    {
        if (strongest >= remaining)
            break;
        // The residual rises through the interval with a slope of at least one,
        // so it bounds the error. Newton steps that leave the bracket halve it.
        double lower = interval.below.energy;
        double upper = interval.above.energy;
        double omega = 0.5 * (lower + upper);
        double slope = 1.0;
        bool weaker = false;
        while (upper - lower > 0.01 * tolerance)
        {
            weaker = bound(interval, lower, upper) <= strongest;
            if (weaker)
                break;
            double correlation = 0.0;
            slope = 1.0;
#pragma omp simd reduction(+ : correlation, slope)
            for (std::size_t i = 0; i < count; ++i)
            {
                const double inverse = 1.0 / (omega - poles[i].energy);
                const double term = poles[i].strength * inverse;
                correlation += term;
                slope += term * inverse;
            }
            const double residual = omega - center - correlation;
            if (std::abs(residual) <= 0.01 * tolerance)
                break;
            (residual > 0.0 ? upper : lower) = omega;
            omega -= residual / slope;
            if (!(omega > lower && omega < upper))
                omega = 0.5 * (lower + upper);
        }
        if (weaker)
            continue;
        const double strength = 1.0 / slope;
        remaining -= strength;
        if (strength > strongest)
        {
            strongest = strength;
            root = omega;
        }
    }
    return true;
}

} // namespace ATV::cpu::scf::internal
