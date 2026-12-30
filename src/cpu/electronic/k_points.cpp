/// @file src/cpu/electronic/k_points.cpp
/// @brief Sampling of meshes and lists of k points.

#include "atomiverse/cpu/electronic/k_points.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ATV::cpu::electronic
{

std::vector<KPoint> sample_kpoints(const ATV::electronic::MonkhorstPack& sampling)
{
    const int count = sampling.validate();
    const auto& mesh = sampling.mesh;
    std::array<int, 3> offset{};
    for (int d = 0; d < 3; ++d)
    {
        const int center = sampling.gamma_centered && mesh[d] % 2 == 0 ? 1 : 0;
        offset[d] = sampling.offsets ? (*sampling.offsets)[d] : 1 - mesh[d] + center;
    }

    // In doubled grid units k = (2i+a)/(2N), so inversion maps i to
    // (-i-a) mod N. This involution gives each pair to its earlier index
    // in O(count) time, with no search or temporary array of full points.
    std::vector<KPoint> result;
    result.reserve(static_cast<std::size_t>(count));
    const double weight = 1.0 / count;
    for (int i = 0; i < mesh[0]; ++i)
    {
        for (int j = 0; j < mesh[1]; ++j)
        {
            for (int k = 0; k < mesh[2]; ++k)
            {
                const std::array index{i, j, k};
                KPoint point;
                point.weight = weight;
                if (sampling.time_reversal)
                {
                    std::array<int, 3> inverse{};
                    for (int d = 0; d < 3; ++d)
                    {
                        const int partner = -index[d] - offset[d];
                        inverse[d] = partner < 0 ? partner + mesh[d] : partner;
                    }
                    if (inverse < index)
                        continue;
                    if (inverse != index)
                        point.weight *= 2;
                }
                for (int d = 0; d < 3; ++d)
                {
                    const std::int64_t period = 2LL * mesh[d];
                    std::int64_t numerator = 2LL * index[d] + offset[d];
                    if (numerator > mesh[d])
                        numerator -= period;
                    point.frac[d] = static_cast<double>(numerator) / static_cast<double>(period);
                }
                result.push_back(point);
            }
        }
    }
    return result;
}

std::vector<KPoint> sample_kpoints(const ATV::electronic::KPointList& list)
{
    const auto& [points, weights] = list;
    if (points.empty())
        throw std::invalid_argument("KPointList: the k-point list is empty");
    if (points.size() != weights.size())
        throw std::invalid_argument("KPointList: the k-point list needs one weight per point");
    double scale = 0;
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        if (!std::ranges::all_of(points[i], [](double coordinate) { return std::isfinite(coordinate); }))
            throw std::invalid_argument("KPointList: k points must be finite");
        if (!std::isfinite(weights[i]))
            throw std::invalid_argument("KPointList: k-point weights must be finite");
        scale = std::max(scale, std::abs(weights[i]));
    }
    long double total = 0;
    if (scale > 0)
    {
        // Accumulate the rounding residual separately, including when a
        // signed quadrature cancels two much larger terms.
        long double correction = 0;
        for (const double weight : weights)
        {
            const long double term = static_cast<long double>(weight) / scale;
            const long double next = total + term;
            correction += std::abs(total) >= std::abs(term) ? (total - next) + term : (term - next) + total;
            total = next;
        }
        total += correction;
    }
    if (total == 0)
        throw std::invalid_argument("KPointList: the k-point weights add up to zero");
    std::vector<KPoint> sampled;
    sampled.reserve(points.size());
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        const auto weight = static_cast<double>((static_cast<long double>(weights[i]) / scale) / total);
        if (!std::isfinite(weight))
            throw std::invalid_argument("KPointList: a normalized k-point weight exceeds double precision range");
        sampled.push_back({{points[i][0], points[i][1], points[i][2]}, weight});
    }
    return sampled;
}

std::vector<KPoint> sample_kpoints(
    const std::variant<ATV::electronic::MonkhorstPack, ATV::electronic::KPointList>& sampling)
{
    return std::visit([](const auto& points) { return sample_kpoints(points); }, sampling);
}

} // namespace ATV::cpu::electronic
