#include "atomiverse/cpu/potentials/angle_nanotube_bend.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/potentials/internal/angle_loop.h"
#include "atomiverse/cpu/potentials/internal/nanotube.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ATV::cpu
{
namespace
{
using Carbon = std::tuple<int, int, double, AngleNanotubeBend::Mode>;
constexpr double pi = std::numbers::pi;
} // namespace

AngleNanotubeBend::AngleNanotubeBend(std::vector<Row> rows) : rows_(std::move(rows))
{
    if (rows_.empty())
        throw std::invalid_argument("AngleNanotubeBend: supply at least one coefficient row");
    for (const auto& row : rows_)
    {
        if (const auto* carbon = std::get_if<Carbon>(&row))
        {
            const auto [n, m, length, mode] = *carbon;
            internal::nanotube_radius(n, m, "AngleNanotubeBend");
            if (!std::isfinite(length) || length <= 0 || (mode != Mode::harmonic && mode != Mode::buckling))
                throw std::invalid_argument("AngleNanotubeBend: supply a positive finite length and a valid mode");
        }
        else
        {
            const auto* custom = std::get_if<std::tuple<double, double, double>>(&row);
            const double h = custom ? std::get<0>(*custom) : std::get<double>(row);
            if (!std::isfinite(h) || h <= 0)
                throw std::invalid_argument("AngleNanotubeBend: H must be positive and finite");
            if (custom)
            {
                const double moment = std::get<1>(*custom);
                const double beta = std::get<2>(*custom);
                if (!std::isfinite(moment) || moment <= 0 || !(beta > 0 && beta <= pi))
                    throw std::invalid_argument("AngleNanotubeBend: supply finite B > 0 and beta in (0, pi]");
            }
        }
    }
}

void AngleNanotubeBend::build(const BuildContext& ctx)
{
    coefficients_.clear();
    for (const auto& row : rows_)
    {
        // The elastic domain extends to infinity for a purely harmonic row.
        double h = 0;
        double moment = 0;
        double beta = std::numeric_limits<double>::infinity();
        if (const auto* carbon = std::get_if<Carbon>(&row))
        {
            // Volkov and Zhigilei, ACS Nano 4, 6187 (2010). D has units of energy times length.
            const auto [n, m, length, mode] = *carbon;
            constexpr auto metal = units::PhysicalUnits::from_style(units::Style::metal);
            const auto& run = ctx.runtime.units.physical();
            const double angstrom = units::convert(1., metal.length(), run.length());
            const double ev = units::convert(1., metal.energy(), run.energy());
            const double radius = internal::nanotube_radius(n, m, "AngleNanotubeBend");
            const double rigidity = 63.80 * std::pow(radius, 2.93) * ev * angstrom;
            h = rigidity / (2 * length);
            if (mode == Mode::buckling)
            {
                moment = .7 * rigidity / (275 * angstrom);
                beta = std::atan(length / (275 * angstrom)) * (180 / pi) * (pi / 180);
            }
        }
        else if (const auto* harmonic = std::get_if<double>(&row))
        {
            h = *harmonic;
        }
        else
        {
            std::tie(h, moment, beta) = std::get<std::tuple<double, double, double>>(row);
        }
        const double offset = std::isfinite(beta) ? beta * (h * beta - moment) : 0.;
        if (!(h > 0 && beta > 0) || !std::isfinite(h) || !std::isfinite(offset))
            throw std::invalid_argument("AngleNanotubeBend: coefficients outside the range of run units");
        coefficients_.push_back({h, moment, beta, offset});
    }
    cache_.flat.reserve(4ULL * ctx.frame.capacity() * ctx.frame.meta.get(kAnglePerAtom));
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void AngleNanotubeBend::compute(const LaunchContext& ctx)
{
    internal::angle_loop(ctx, cache_, coefficients_.size(), "AngleNanotubeBend",
                         [&]<bool Gradient, class T>(auto type, T c) {
                             constexpr bool scalar = std::is_same_v<T, double>;
                             auto coefficient = [&](double Coefficients::* field) {
                                 if constexpr (scalar)
                                 {
                                     return coefficients_[type].*field;
                                 }
                                 else
                                 {
                                     alignas(T) double values[T::size];
                                     for (std::size_t l = 0; l < T::size; ++l)
                                         values[l] = coefficients_[type[l]].*field;
                                     return T::load_aligned(values);
                                 }
                             };
                             const T h = coefficient(&Coefficients::h);
                             const T beta = coefficient(&Coefficients::beta);
                             const T moment = coefficient(&Coefficients::moment);
                             const T offset = coefficient(&Coefficients::offset);
                             using std::acos;
                             T b = pi - acos(c);
                             if constexpr (!scalar)
                             {
                                 // Match scalar rounding at the discontinuity in dE/db.
                                 if (xsimd::any(xsimd::abs(b - beta) < T(16 * std::numeric_limits<double>::epsilon())))
                                 {
                                     alignas(T) double bends[T::size];
                                     c.store_aligned(bends);
                                     for (double& bend : bends)
                                         bend = pi - std::acos(bend);
                                     b = T::load_aligned(bends);
                                 }
                             }
                             auto choose = [&](T elastic, T buckled) {
                                 if constexpr (scalar)
                                 {
                                     return b < beta ? elastic : buckled;
                                 }
                                 else
                                 {
                                     return xsimd::select(b < beta, elastic, buckled);
                                 }
                             };
                             const T energy = choose(h * b * b, moment * b + offset);
                             T slope(0.);
                             if constexpr (Gradient)
                             {
                                 using std::max;
                                 using std::sqrt;
                                 slope = choose(2. * h * b, moment) / max(T(.001), sqrt(1. - c * c));
                             }
                             return std::pair{energy, slope};
                         });
}

void AngleNanotubeBend::destroy(const DestroyContext& /*ctx*/) { cache_.clear(); }
} // namespace ATV::cpu
