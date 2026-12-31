/// @file cpu/multiscale/internal/brick_embedding.cpp
#include "atomiverse/cpu/multiscale/internal/brick_embedding.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "compensated_sum.h"
#include "quadratic_time.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{

// Round the margin before adding it to the face, even under FMA contraction.
// Opposite finite endpoints may have a separation larger than a double.
double margin(double a, double b)
{
    const double width = b - a;
    if (!std::isfinite(width))
        return static_cast<double>(0.05L * (static_cast<long double>(b) - a));
    return std::fma(0.05, width, 0.);
}

// Each exterior direction contributes (width + 2 * excess) / width to the row 1-norm.
// Compare the products exactly. A rounded width or product can move a site across the closed limit.
bool exceeds_row_limit(const std::array<std::span<const double>, 3>& axes, const std::array<std::size_t, 3>& cell,
                       const Vec3& site)
{
    Dyadic left(5);
    Dyadic right(6);
    for (int d = 0; d < 3; ++d)
    {
        const double a = axes[d][cell[d]];
        const double b = axes[d][cell[d] + 1];
        const double q = site[d];
        if (a <= q && q <= b)
            continue;
        const auto width = Dyadic(b) - Dyadic(a);
        const auto excess = q < a ? Dyadic(a) - Dyadic(q) : Dyadic(q) - Dyadic(b);
        left = left * (width + excess + excess);
        right = right * width;
    }
    return right < left;
}

template <bool partition_of_unity>
void apply(const auto& matrix, std::size_t width, std::span<const Vec3> input, std::span<Vec3> output,
           std::span<Vec3> buffer)
{
    if (input.size() != width || output.size() != matrix.size())
        throw std::invalid_argument("BrickEmbedding: field size mismatch");
    for (const auto& v : input)
    {
        if (!std::isfinite(v.x()) || !std::isfinite(v.y()) || !std::isfinite(v.z()))
            throw std::invalid_argument("BrickEmbedding: nonfinite field");
    }

    for (std::size_t i = 0; i < matrix.size(); ++i)
    {
        for (int d = 0; d < 3; ++d)
        {
            // A roundoff excess in a row sum could overflow even a uniform translation at DBL_MAX.
            const auto& row = matrix[i];
            if constexpr (partition_of_unity)
            {
                const auto first = std::find_if(row.begin(), row.end(), [](const auto& e) { return e.weight != 0; });
                const double value = input[first->index][d];
                if (std::all_of(first + 1, row.end(),
                                [&](const auto& e) { return e.weight == 0 || input[e.index][d] == value; }))
                {
                    buffer[i][d] = value;
                    continue;
                }
            }
            CompensatedSum sum;
            for (const auto& [index, weight] : row)
                sum.add_product(weight, input[index][d]);
            buffer[i][d] = sum.value();
        }
    }
    std::copy_n(buffer.begin(), output.size(), output.begin());
}

} // namespace

BrickEmbedding::BrickEmbedding(const std::array<std::span<const double>, 3>& axes, std::span<const Vec3> sites)
{
    if (sites.empty() || sites.size() > std::min(rows_.max_size(), buffer_.max_size()))
        throw std::invalid_argument("BrickEmbedding: invalid site count");
    std::size_t count = 1;
    for (const auto axis : axes)
    {
        if (axis.size() < 2 || axis.size() > std::min(columns_.max_size(), buffer_.max_size()) / count)
            throw std::invalid_argument("BrickEmbedding: invalid grid dimensions");
        count *= axis.size();
        for (std::size_t i = 0; i < axis.size(); ++i)
        {
            if (!std::isfinite(axis[i]) || (i && axis[i] <= axis[i - 1]))
                throw std::invalid_argument("BrickEmbedding: grid coordinates must be finite and increasing");
        }
    }

    for (int d = 0; d < 3; ++d)
        axes_[d].assign(axes[d].begin(), axes[d].end());
    columns_.resize(count);
    rows_.resize(sites.size());
    reference_.assign(sites.begin(), sites.end());
    buffer_.resize(std::max(count, sites.size()));

    for (std::size_t i = 0; i < sites.size(); ++i)
    {
        std::array<std::size_t, 3> cell{};
        std::array<std::array<long double, 2>, 3> shape{};
        bool extended = false;
        for (int d = 0; d < 3; ++d)
        {
            const auto axis = axes[d];
            const double q = sites[i][d];
            if (!std::isfinite(q) || q < axis.front() - margin(axis.front(), axis[1]) ||
                q > axis.back() + margin(axis[axis.size() - 2], axis.back()))
                throw std::invalid_argument("BrickEmbedding: site outside the permitted extension");

            // Search only interior planes. Extend the end cell without clipping q.
            const auto plane = std::upper_bound(axis.begin() + 1, axis.end() - 1, q);
            cell[d] = static_cast<std::size_t>(plane - axis.begin() - 1);
            const long double a = axis[cell[d]];
            const long double b = axis[cell[d] + 1];
            if (!std::isfinite(b - a))
                throw std::invalid_argument("BrickEmbedding: unrepresentable grid spacing");
            shape[d] = {(b - q) / (b - a), (q - a) / (b - a)};
            extended = extended || q < a || q > b;
        }
        if (extended && exceeds_row_limit(axes, cell, sites[i]))
            throw std::invalid_argument("BrickEmbedding: excessive absolute row sum");

        for (int k = 0; k < 8; ++k)
        {
            const int x = k % 2;
            const int y = k / 2 % 2;
            const int z = k / 4;
            const auto node = cell[0] + x + axes[0].size() * (cell[1] + y + axes[1].size() * (cell[2] + z));
            const auto weight = shape[0][x] * shape[1][y] * shape[2][z];
            rows_[i][k] = {node, weight};
            if (weight != 0)
                columns_[node].push_back({i, weight});
        }
    }
}

std::vector<double> BrickEmbedding::free_weights(std::span<const Vec3> grid, std::size_t count) const
{
    if (grid.size() != nodes() || count == 0 || count > nodes() || rows_.size() > (1U << 20) / count)
        throw std::invalid_argument("BrickEmbedding: invalid dimensions for a dense fit");
    std::size_t index = 0;
    for (double z : axes_[2])
    {
        for (double y : axes_[1])
        {
            for (double x : axes_[0])
            {
                const auto& point = grid[index++];
                if (point.x() != x || point.y() != y || point.z() != z)
                {
                    throw std::invalid_argument(
                        "BrickEmbedding: expected original grid coordinates in x-fastest order");
                }
            }
        }
    }

    std::vector<double> weights(rows_.size() * count);
    for (std::size_t j = 0; j < count; ++j)
    {
        for (const auto& [i, weight] : columns_[nodes() - count + j])
        {
            const auto value = static_cast<double>(weight);
            if (value == 0)
                throw std::invalid_argument("BrickEmbedding: free weight underflow");
            weights[i * count + j] = value;
        }
    }
    return weights;
}

void BrickEmbedding::interpolate(std::span<const Vec3> nodes, std::span<Vec3> sites)
{
    apply<true>(rows_, columns_.size(), nodes, sites, buffer_);
}

void BrickEmbedding::scatter(std::span<const Vec3> sites, std::span<Vec3> nodes)
{
    apply<false>(columns_, rows_.size(), sites, nodes, buffer_);
}

} // namespace ATV::cpu::multiscale::internal
