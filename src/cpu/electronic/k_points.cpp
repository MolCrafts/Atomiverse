/// @file src/cpu/electronic/k_points.cpp
/// @brief Sampling of meshes and lists of k points.

#include "atomiverse/cpu/electronic/k_points.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace ATV::cpu::electronic
{

std::vector<KPoint> sample_kpoints(const ATV::electronic::MonkhorstPack& sampling)
{
    const auto& mesh = sampling.mesh;
    if (std::ranges::any_of(mesh, [](int points) { return points < 1; }))
        throw std::invalid_argument("MonkhorstPack: every axis of the k mesh needs at least one point");

    std::vector<KPoint> full;
    const double w0 = 1.0 / (static_cast<double>(mesh[0]) * mesh[1] * mesh[2]);
    for (int r0 = 1; r0 <= mesh[0]; ++r0)
    {
        for (int r1 = 1; r1 <= mesh[1]; ++r1)
        {
            for (int r2 = 1; r2 <= mesh[2]; ++r2)
            {
                KPoint kp;
                const int r[3] = {r0, r1, r2};
                for (int d = 0; d < 3; ++d)
                {
                    // Centering adds half a mesh spacing on even axes.
                    const int shift = sampling.gamma_centered && mesh[d] % 2 == 0 ? 1 : 0;
                    double f = (2.0 * r[d] - mesh[d] - 1.0 + shift) / (2.0 * static_cast<double>(mesh[d]));
                    // Canonicalize to (-1/2, 1/2].
                    f -= std::floor(f + 0.5);
                    if (f <= -0.5)
                        f += 1.0;
                    kp.frac[d] = f;
                }
                kp.weight = w0;
                full.push_back(kp);
            }
        }
    }

    if (!sampling.time_reversal)
        return full;

    // Fold kappa and -kappa (mod 1): keep the first of each pair, double its
    // weight. Self-paired points (kappa == -kappa mod 1: components 0 or 1/2)
    // keep weight w0.
    std::vector<KPoint> folded;
    std::vector<bool> used(full.size(), false);
    const double tol = 1e-12;
    auto same = [&](const double a[3], const double b[3]) {
        for (int d = 0; d < 3; ++d)
        {
            double diff = a[d] - b[d];
            diff -= std::nearbyint(diff); // mod 1
            if (std::abs(diff) > tol)
                return false;
        }
        return true;
    };
    for (std::size_t i = 0; i < full.size(); ++i)
    {
        if (used[i])
            continue;
        used[i] = true;
        KPoint kp = full[i];
        double neg[3] = {-kp.frac[0], -kp.frac[1], -kp.frac[2]};
        for (std::size_t j = i + 1; j < full.size(); ++j)
        {
            if (used[j])
                continue;
            if (same(full[j].frac, neg))
            {
                used[j] = true;
                kp.weight += full[j].weight;
                break; // MP meshes have no duplicate points
            }
        }
        folded.push_back(kp);
    }
    return folded;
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
