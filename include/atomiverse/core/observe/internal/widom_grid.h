#pragma once

#include <algorithm>
#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_WIDOM_HD __host__ __device__
#else
#define ATV_WIDOM_HD
#endif

namespace ATV::observe::internal
{

// Scale the sum by the largest Boltzmann weight. Every exponent stays
// nonpositive and each lowest-energy trial contributes one. A zero sum
// represents an empty batch, including a batch of excluded trials.
struct WidomWeights
{
    double minimum, sum;
};

struct MergeWidomWeights
{
    double kT;
    ATV_WIDOM_HD WidomWeights operator()(WidomWeights a, WidomWeights b) const
    {
        if (a.sum == 0.0)
            return b;
        if (b.sum == 0.0)
            return a;
        if (a.minimum == b.minimum)
            return {a.minimum, a.sum + b.sum};
        if (a.minimum < b.minimum)
            return {a.minimum, a.sum + b.sum * std::exp((a.minimum - b.minimum) / kT)};
        return {b.minimum, b.sum + a.sum * std::exp((b.minimum - a.minimum) / kT)};
    }
};

// Periodic snapshot bins have no ghost rows. Each axis visits the previous,
// current and next bin, stopping before any bin is visited twice.
struct WidomGrid
{
    struct Axis
    {
        double length, inverse;
        int cells;

        [[nodiscard]] ATV_WIDOM_HD int bin(double coordinate) const
        {
            const double f = coordinate * inverse;
            const int i = static_cast<int>((f - std::floor(f)) * cells);
            return i < cells ? i : cells - 1;
        }
        [[nodiscard]] ATV_WIDOM_HD int neighbor(int i, int offset) const
        {
            const int j = i + offset - 1;
            return j < 0 ? cells - 1 : (j == cells ? 0 : j);
        }
        [[nodiscard]] ATV_WIDOM_HD double image(double d) const { return d - length * std::nearbyint(d * inverse); }
    };

    WidomGrid() = default;

    WidomGrid(int n, double cutoff, double lx, double ly, double lz)
    {
        // Bound storage in dilute snapshots and keep linear indices in int.
        const int limit = std::clamp(static_cast<int>(std::ceil(std::cbrt(static_cast<double>(n)))), 1, 1290);
        auto axis = [&](double length) {
            return Axis{length, 1 / length,
                        std::max(1, static_cast<int>(std::min(static_cast<double>(limit), length / cutoff)))};
        };
        x = axis(lx);
        y = axis(ly);
        z = axis(lz);
    }

    Axis x{}, y{}, z{};
    [[nodiscard]] ATV_WIDOM_HD int index(int i, int j, int k) const { return (k * y.cells + j) * x.cells + i; }
};

} // namespace ATV::observe::internal
#undef ATV_WIDOM_HD
