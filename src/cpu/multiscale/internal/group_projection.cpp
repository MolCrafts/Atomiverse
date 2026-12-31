/// @file cpu/multiscale/internal/group_projection.cpp
#include "atomiverse/cpu/multiscale/internal/group_projection.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace ATV::cpu::multiscale::internal
{
namespace
{

constexpr double weight_tolerance = 1e-12;

bool finite(const Vec3& v) { return std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z()); }

double dot(std::span<const double> a, std::span<const double> b)
{
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

double scaled_coefficient(double x, double scale)
{
    const double value = x / scale;
    // A subnormal quotient can lose a substantial part of one side of a
    // constraint even if the resulting rows still have full rank.
    if (!std::isfinite(value) || (x != 0 && std::abs(value) < std::numeric_limits<double>::min() &&
                                  (value == 0 || std::abs(x / value / scale - 1) > weight_tolerance)))
        throw std::invalid_argument("GroupProjection: unrepresentable scaled constraint");
    return value;
}

struct Spectrum
{
    double scale, smallest, largest;
};

// One-sided Jacobi SVD on the transpose of C M^(-1/2). The rotated rows
// are orthogonal with lengths equal to the singular values. Keep the thin
// right basis only, without forming the ill-conditioned Schur complement.
Spectrum orthogonalize(std::span<double> rows, std::size_t width)
{
    const auto count = rows.size() / width;
    const auto row = [&](std::size_t i) { return rows.subspan(i * width, width); };
    double scale = 0;
    for (double x : rows)
        scale = std::max(scale, std::abs(x));
    if (scale == 0)
        throw std::invalid_argument("GroupProjection: zero constraint matrix");
    for (double& x : rows)
        x = scaled_coefficient(x, scale);

    std::vector<double> lengths(count);
    constexpr double tolerance = 8 * std::numeric_limits<double>::epsilon();
    for (int sweep = 0; sweep < 64; ++sweep)
    {
        // The row-length ratio bounds σ_min/σ_max from above at every
        // sweep and is equal to it at convergence. Reject tiny rows early.
        for (std::size_t i = 0; i < count; ++i)
            lengths[i] = std::sqrt(dot(row(i), row(i)));
        const auto [smallest, largest] = std::ranges::minmax_element(lengths);
        // Rounding in the scaled rows and their norms can move exact
        // equality to either side. Reject the unresolved boundary band.
        const double uncertainty = 8 * std::numeric_limits<double>::epsilon() * static_cast<double>(width);
        if (!(*smallest > (1e-5 + uncertainty) * *largest))
            throw std::invalid_argument("GroupProjection: rank-deficient or ill-conditioned constraints");

        bool changed = false;
        for (std::size_t i = 0; i < count; ++i)
        {
            auto a = row(i);
            for (std::size_t j = i + 1; j < count; ++j)
            {
                auto b = row(j);
                const double aa = dot(a, a);
                const double bb = dot(b, b);
                const double ab = dot(a, b);
                if (std::abs(ab) <= tolerance * std::sqrt(aa) * std::sqrt(bb))
                    continue;
                const double tau = (bb - aa) / (2 * ab);
                const double t = std::copysign(1., tau) / (std::abs(tau) + std::hypot(1., tau));
                const double c = 1 / std::hypot(1., t);
                const double s = c * t;
                for (std::size_t k = 0; k < width; ++k)
                {
                    const double x = a[k];
                    const double y = b[k];
                    a[k] = c * x - s * y;
                    b[k] = s * x + c * y;
                }
                changed = true;
            }
        }
        if (!changed)
        {
            for (std::size_t i = 0; i < count; ++i)
            {
                for (double& x : row(i))
                    x /= lengths[i];
            }
            return {scale, *smallest, *largest};
        }
    }
    throw std::runtime_error("GroupProjection: Jacobi SVD did not converge");
}

void check_coefficient(std::span<const double> h, double entry, double weight, double b)
{
    // When b times a significant interpolation entry could underflow,
    // check that both blocks recover H to the row-sum tolerance.
    if (entry != 0 && std::abs(b) < std::numeric_limits<double>::min() / weight_tolerance)
    {
        if (b == 0 || std::abs(b / weight - entry) > weight_tolerance)
            throw std::invalid_argument("GroupProjection: unresolved atomic constraint");
        for (double w : h)
        {
            if (std::abs(b * w / b - w) > weight_tolerance)
                throw std::invalid_argument("GroupProjection: unresolved nodal constraint");
        }
    }
}

} // namespace

GroupProjection::GroupProjection(std::span<const double> atom_mass, std::span<const double> node_mass,
                                 std::span<const double> weights)
    : GroupProjection(atom_mass, node_mass, weights, atom_mass)
{
}

GroupProjection::GroupProjection(std::span<const double> atom_mass, std::span<const double> node_mass,
                                 std::span<const double> weights, std::span<const double> test_weight)
    : GroupProjection(atom_mass, node_mass, weights, test_weight, nullptr)
{
}

GroupProjection::GroupProjection(std::span<const double> atom_mass, std::span<const double> node_mass,
                                 std::span<const double> weights, std::span<const double> test_weight, Bounds* bounds)
    : node_count_(node_mass.size())
{
    const auto n = atom_mass.size();
    const auto m = node_count_;
    const auto width = n + m;
    if (m == 0 || n < m || weights.size() / m != n || weights.size() % m != 0)
        throw std::invalid_argument("GroupProjection: expected n >= m > 0 and n by m weights");
    if (test_weight.size() != n)
        throw std::invalid_argument("GroupProjection: expected one test weight per atom");
    for (auto masses : {atom_mass, node_mass})
    {
        for (double mass : masses)
        {
            if (!std::isfinite(mass) || mass <= 0)
                throw std::invalid_argument("GroupProjection: expected finite positive masses");
            sqrt_mass_.push_back(std::sqrt(mass));
        }
    }

    // C = [ Hᵀ D, −Hᵀ D H ]. The caller orders the participating sites and
    // checks reproduction of their reference positions.
    constraint_.resize(m * width);
    for (std::size_t i = 0; i < n; ++i)
    {
        if (!std::isfinite(test_weight[i]) || test_weight[i] <= 0)
            throw std::invalid_argument("GroupProjection: expected finite positive test weights");
        const auto h = weights.subspan(i * m, m);
        if (!(std::abs(std::accumulate(h.begin(), h.end(), 0.) - 1) <= weight_tolerance))
            throw std::invalid_argument("GroupProjection: each weight row must sum to one");
        for (std::size_t j = 0; j < m; ++j)
        {
            const double b = h[j] * test_weight[i];
            check_coefficient(h, h[j], test_weight[i], b);
            constraint_[j * width + i] = b;
            for (std::size_t k = 0; k < m; ++k)
                constraint_[j * width + n + k] -= b * h[k];
        }
    }

    basis_ = constraint_;
    for (std::size_t k = 0; k < basis_.size(); ++k)
        basis_[k] = scaled_coefficient(basis_[k], sqrt_mass_[k % width]);
    const auto spectrum = orthogonalize(basis_, width);
    if (bounds)
        *bounds = {spectrum.scale * spectrum.smallest, spectrum.scale * spectrum.largest, 0., 0.};

    // A well-conditioned constraint can still mix a very light site with
    // heavy ones. Bound the gain of M^(-1/2) |Q|ᵀ |Q| M^(1/2) on each site,
    // before roundoff in a nearly vanishing mode becomes a large velocity.
    // Count the terms in the longest constraint, including its nodal
    // block. Unrelated columns do not contribute to a row sum.
    double support = 0;
    std::vector<double> gain(width);
    for (std::size_t j = 0; j < m; ++j)
    {
        const auto row = std::span(constraint_).subspan(j * width, width);
        const auto terms = std::count_if(row.begin(), row.end(), [](double x) { return x != 0; });
        support = std::max(support, static_cast<double>(terms));
        const auto mode = std::span(basis_).subspan(j * width, width);
        double magnitude = 0;
        for (std::size_t i = 0; i < width; ++i)
            magnitude += std::abs(mode[i]) * sqrt_mass_[i];
        for (std::size_t i = 0; i < width; ++i)
            gain[i] += std::abs(mode[i]) * magnitude;
    }
    const double limit = std::min(1e5, 1e-10 / (std::numeric_limits<double>::epsilon() * support));
    for (std::size_t i = 0; i < width; ++i)
    {
        if (!(gain[i] <= limit * sqrt_mass_[i]))
            throw std::invalid_argument("GroupProjection: excessive amplification in the projected field");
        if (bounds)
            bounds->gain = std::max(bounds->gain, gain[i] / sqrt_mass_[i]);
    }
    correction_.resize(width);
    check_reproduction(weights, bounds);
}

void GroupProjection::check_reproduction(std::span<const double> weights, Bounds* bounds)
{
    const auto width = sqrt_mass_.size();
    const auto m = node_count_;
    const auto n = width - m;
    // A small error in a weak singular direction can still be large in
    // physical coordinates. The correction must annihilate [H; I]. Test
    // three columns at a time with the actual projection and accumulate
    // the absolute row sums before adding the correction to the field.
    std::vector<Vec3> field(width);
    std::vector<Vec3> impulses(width);
    std::vector<double> error(width);
    for (std::size_t j = 0; j < m; j += 3)
    {
        std::ranges::fill(field, Vec3::zeros());
        for (int d = 0; d < 3 && j + d < m; ++d)
        {
            for (std::size_t i = 0; i < n; ++i)
                field[i][d] = weights[i * m + j + d];
            field[n + j + d][d] = 1;
        }
        project(std::span(field).first(n), std::span(field).subspan(n), std::span(impulses).first(n),
                std::span(impulses).subspan(n));
        for (std::size_t i = 0; i < width; ++i)
        {
            for (int d = 0; d < 3; ++d)
                error[i] += std::abs(correction_[i][d]);
        }
    }
    for (std::size_t i = 0; i < width; ++i)
    {
        if (!(error[i] <= 1e-10 * sqrt_mass_[i]))
            throw std::invalid_argument("GroupProjection: inaccurate reproduction of compatible fields");
        if (bounds)
            bounds->defect = std::max(bounds->defect, error[i] / sqrt_mass_[i]);
    }
}

void GroupProjection::check_fields(std::span<const Vec3> atoms, std::span<const Vec3> nodes) const
{
    if (atoms.size() != sqrt_mass_.size() - node_count_ || nodes.size() != node_count_)
        throw std::invalid_argument("GroupProjection: expected one vector per participating atom and node");
    for (auto field : {atoms, nodes})
    {
        if (!std::ranges::all_of(field, finite))
            throw std::invalid_argument("GroupProjection: nonfinite input field");
    }
}

void GroupProjection::project(std::span<Vec3> atoms, std::span<Vec3> nodes, std::span<Vec3> atom_impulse,
                              std::span<Vec3> node_impulse)
{
    check_fields(atoms, nodes);
    if (atom_impulse.size() != atoms.size() || node_impulse.size() != nodes.size())
        throw std::invalid_argument("GroupProjection: expected one impulse per participating atom and node");

    const auto n = atoms.size();
    const auto width = sqrt_mass_.size();
    const auto field = [&](std::size_t i) -> Vec3& { return i < n ? atoms[i] : nodes[i - n]; };
    // In mass-scaled coordinates the correction is −Qᵀ Q M^(1/2) z.
    std::ranges::fill(correction_, Vec3::zeros());
    for (std::size_t j = 0; j < node_count_; ++j)
    {
        Vec3 mode = Vec3::zeros();
        for (std::size_t i = 0; i < width; ++i)
            mode = mode + field(i) * (basis_[j * width + i] * sqrt_mass_[i]);
        for (std::size_t i = 0; i < width; ++i)
            correction_[i] = correction_[i] - mode * basis_[j * width + i];
    }

    // Reject overflow before changing either side of the interface.
    for (std::size_t i = 0; i < width; ++i)
    {
        if (!finite(field(i) + correction_[i] / sqrt_mass_[i]) || !finite(correction_[i] * sqrt_mass_[i]))
            throw std::overflow_error("GroupProjection: nonfinite projected field or impulse");
    }
    for (std::size_t i = 0; i < width; ++i)
    {
        field(i) = field(i) + correction_[i] / sqrt_mass_[i];
        (i < n ? atom_impulse[i] : node_impulse[i - n]) = correction_[i] * sqrt_mass_[i];
    }
}

void GroupProjection::residual(std::span<const Vec3> atoms, std::span<const Vec3> nodes, std::span<Vec3> result) const
{
    check_fields(atoms, nodes);
    if (result.size() != node_count_)
        throw std::invalid_argument("GroupProjection: expected one residual per node");
    const auto n = atoms.size();
    const auto width = sqrt_mass_.size();
    // Preflight all but the last row. Keep this const operation reentrant
    // without allocating a second output or writing through shared scratch.
    const auto evaluate = [&](std::size_t j) {
        Vec3 value = Vec3::zeros();
        for (std::size_t i = 0; i < width; ++i)
            value = value + (i < n ? atoms[i] : nodes[i - n]) * constraint_[j * width + i];
        if (!finite(value))
            throw std::overflow_error("GroupProjection: nonfinite residual");
        return value;
    };
    for (std::size_t j = 0; j + 1 < node_count_; ++j)
        evaluate(j);
    result.back() = evaluate(node_count_ - 1);
    for (std::size_t j = 0; j + 1 < node_count_; ++j)
        result[j] = evaluate(j);
}

} // namespace ATV::cpu::multiscale::internal
