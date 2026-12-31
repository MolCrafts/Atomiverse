/// @file cpu/multiscale/internal/site_fit.cpp
#include "atomiverse/cpu/multiscale/internal/site_fit.h"

#include "compensated_sum.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

namespace ATV::cpu::multiscale::internal
{
namespace
{

bool finite(const Vec3& v) { return std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z()); }

double checked(long double x)
{
    if (!(std::abs(x) <= std::numeric_limits<double>::max()) || (x != 0 && static_cast<double>(x) == 0))
        throw std::invalid_argument("SiteFit: unrepresentable result");
    return static_cast<double>(x);
}

long double dot(std::span<const long double> a, std::span<const long double> b)
{
    // A long row can lose the small residual of two nearly orthogonal
    // modes. Keep the summation error below the Jacobi stopping threshold.
    long double sum = 0;
    long double correction = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        const long double term = a[i] * b[i];
        const long double next = sum + term;
        correction += std::abs(sum) >= std::abs(term) ? (sum - next) + term : (term - next) + sum;
        sum = next;
    }
    return sum + correction;
}

// For A = U Σ Vᵀ, overwrite the short, wide matrix A by Vᵀ and return Σ⁻¹ Uᵀ
// in inverse. Aᵀ and A then have pseudoinverses inverseᵀ Vᵀ and V inverse.
// One-sided Jacobi rotations avoid squaring the condition number in either fit.
void factor(std::span<long double> matrix, std::size_t count, std::span<long double> inverse)
{
    const auto width = matrix.size() / count;
    const auto row = [&](std::size_t i) { return matrix.subspan(i * width, width); };
    const auto dual = [&](std::size_t i) { return inverse.subspan(i * count, count); };
    std::ranges::fill(inverse, 0);
    for (std::size_t i = 0; i < count; ++i)
        dual(i)[i] = 1;

    long double scale = 0;
    for (auto x : matrix)
        scale = std::max(scale, std::abs(x));
    if (!(scale > 0 && std::isfinite(scale)))
        throw std::invalid_argument("SiteFit: unresolved matrix scale");
    for (auto& x : matrix)
        x /= scale;

    constexpr long double eps = std::numeric_limits<long double>::epsilon();
    const auto uncertainty = 8 * (std::numeric_limits<double>::epsilon() + eps * width);
    for (int sweep = 0; sweep < 64; ++sweep)
    {
        // The extreme row lengths bound the singular value ratio from above
        // before convergence and determine it at convergence.
        long double low = std::numeric_limits<long double>::max();
        long double high = 0;
        for (std::size_t i = 0; i < count; ++i)
        {
            const auto norm = std::sqrt(dot(row(i), row(i)));
            low = std::min(low, norm);
            high = std::max(high, norm);
        }
        if (!(low > (1e-6L + uncertainty) * high))
            throw std::invalid_argument("SiteFit: rank-deficient or ill-conditioned fit");

        bool changed = false;
        for (std::size_t i = 0; i < count; ++i)
        {
            for (std::size_t j = i + 1; j < count; ++j)
            {
                const auto aa = dot(row(i), row(i));
                const auto bb = dot(row(j), row(j));
                const auto ab = dot(row(i), row(j));
                if (std::abs(ab) <= 8 * eps * std::sqrt(aa) * std::sqrt(bb))
                    continue;
                const auto tau = (bb - aa) / (2 * ab);
                const auto t = std::copysign(1.L, tau) / (std::abs(tau) + std::hypot(1.L, tau));
                const auto c = 1 / std::hypot(1.L, t);
                const auto s = c * t;
                const auto rotate = [&](std::span<long double> a, std::span<long double> b) {
                    for (std::size_t k = 0; k < a.size(); ++k)
                    {
                        const auto x = a[k];
                        const auto y = b[k];
                        a[k] = c * x - s * y;
                        b[k] = s * x + c * y;
                    }
                };
                rotate(row(i), row(j));
                rotate(dual(i), dual(j));
                changed = true;
            }
        }
        if (!changed)
        {
            for (std::size_t i = 0; i < count; ++i)
            {
                const auto norm = std::sqrt(dot(row(i), row(i)));
                for (auto& x : row(i))
                    x /= norm;
                for (auto& x : dual(i))
                    x = (x / norm) / scale;
            }
            return;
        }
    }
    throw std::invalid_argument("SiteFit: Jacobi iteration did not converge");
}

// The reconstructed site field and its ordinary momentum check specify
// separate binary64 products and sums, even when contraction is enabled.
double rounded_product(double a, double b)
{
    volatile double product = a * b;
    return product;
}

// Check both ordinary totals and the accumulated difference of the exact products.
// The two parts of the deformed node arm must enter the latter separately.
class Balance
{
  public:
    void accumulate(const Vec3& x, const Vec3& u, const Vec3& v, double mass)
    {
        const auto p = v * mass;
        linear_ = linear_ + p;
        angular_ = angular_ + (x + u).cross(p);
        accumulate_exact(x, u, v, mass);
    }

    void accumulate_site(const Vec3& x, const Vec3& v, double mass)
    {
        Vec3 p;
        for (int d = 0; d < 3; ++d)
            p[d] = rounded_product(mass, v[d]);
        linear_ = linear_ + p;
        for (int d = 0; d < 3; ++d)
        {
            const int j = (d + 1) % 3;
            const int k = (d + 2) % 3;
            angular_[d] += rounded_product(x[j], p[k]) - rounded_product(x[k], p[j]);
        }
        accumulate_exact(x, Vec3::zeros(), v, mass);
    }

    void check(const Balance& other) const
    {
        for (int d = 0; d < 3; ++d)
        {
            if (!(std::abs(linear_[d] - other.linear_[d]) < 1e-9 && std::abs(angular_[d] - other.angular_[d]) < 1e-9))
                throw std::invalid_argument("SiteFit: unresolved momenta at the physical origin");
        }
        for (std::size_t d = 0; d < moments_.size(); ++d)
        {
            CompensatedSum difference;
            difference.add(moments_[d], 1);
            difference.add(other.moments_[d], -1);
            if (!(std::abs(difference.value()) < 1e-9))
                throw std::invalid_argument("SiteFit: inaccurate momenta at the physical origin");
        }
    }

  private:
    void accumulate_exact(const Vec3& x, const Vec3& u, const Vec3& v, double mass)
    {
        for (int d = 0; d < 3; ++d)
        {
            CompensatedSum momentum;
            momentum.add_product(mass, v[d]);
            moments_[d].add(momentum, 1);
            const int j = (d + 1) % 3;
            const int k = (d + 2) % 3;
            moments_[3 + j].add(momentum, x[k]);
            moments_[3 + j].add(momentum, u[k]);
            moments_[3 + k].add(momentum, -x[j]);
            moments_[3 + k].add(momentum, -u[j]);
        }
    }

    Vec3 linear_ = Vec3::zeros(), angular_ = Vec3::zeros();
    std::array<CompensatedSum, 6> moments_;
};

std::vector<long double> site_basis(std::span<const double> weights, std::span<const double> modes,
                                    std::span<const Vec3> reference, std::span<const Vec3> restored,
                                    std::span<const Vec3> positions, std::span<const Vec3> velocities, double atom_mass)
{
    constexpr std::size_t limit = 1u << 20;
    const auto n = reference.size();
    if (!n || weights.size() > limit || modes.size() > limit - weights.size() || weights.size() % n ||
        modes.size() % n || restored.size() != n || positions.size() != n || velocities.size() != n)
        throw std::invalid_argument("Invalid site rate dimensions");
    const auto m = weights.size() / n;
    const auto r = modes.size() / n;
    const auto p = m + r;
    if (m < 3 || r > 3 || p > n || !(atom_mass > 0 && std::isfinite(atom_mass)))
        throw std::invalid_argument("Invalid site rate map or site mass");

    std::vector<long double> basis(p * n);
    for (std::size_t i = 0; i < n; ++i)
    {
        if (!finite(reference[i]) || !finite(restored[i]) || !finite(positions[i]) || !finite(velocities[i]))
            throw std::invalid_argument("Nonfinite site snapshot");
        bool fixed = true;
        for (std::size_t j = 0; j < m; ++j)
        {
            const auto h = weights[i * m + j];
            if (!std::isfinite(h))
                throw std::invalid_argument("Nonfinite site weight");
            basis[j * n + i] = h;
            fixed &= h == 0;
        }
        for (std::size_t k = 0; k < r; ++k)
        {
            const auto b = modes[k * n + i];
            if (!std::isfinite(b) || (fixed && b != 0))
                throw std::invalid_argument("Invalid site mode");
            basis[(m + k) * n + i] = b;
        }
        if (fixed)
        {
            for (int d = 0; d < 3; ++d)
            {
                if (restored[i][d] != reference[i][d] || positions[i][d] != reference[i][d] || velocities[i][d] != 0)
                    throw std::invalid_argument("Moving clamped site");
            }
        }
    }

    long double gram = 0;
    long double overlap = 0;
    for (std::size_t k = m; k < p; ++k)
    {
        for (std::size_t j = 0; j < p; ++j)
        {
            CompensatedSum entry;
            for (std::size_t i = 0; i < n; ++i)
                entry.add_product(basis[k * n + i], basis[j * n + i]);
            if (j == k)
                entry.add(-1);
            const auto gap = entry.extended_value();
            (j < m ? overlap : gram) += gap * gap;
        }
    }
    if (!(std::sqrt(gram) < 1e-11L && std::sqrt(overlap) < 1e-11L))
        throw std::invalid_argument("Site modes must be orthonormal and orthogonal to the free map");
    return basis;
}

struct SiteColumn
{
    CompensatedSum sum;
    std::array<CompensatedSum, 3> arms, projected;
};

std::vector<long double> constrained_site_rates(std::span<SiteColumn> columns, std::span<const long double> transform,
                                                std::span<const long double> defect,
                                                std::span<const long double> target, long double length,
                                                long double transform_squared)
{
    const auto p = columns.size();
    std::vector<long double> z(3 * p);
    std::vector<long double> constraints(std::size_t{6} * 3 * p);
    const auto row = [&](std::size_t d) { return std::span(constraints).subspan(d * 3 * p, 3 * p); };
    for (std::size_t a = 0; a < p; ++a)
    {
        CompensatedSum sum;
        std::array<CompensatedSum, 3> arms;
        for (std::size_t j = 0; j < p; ++j)
        {
            const auto t = transform[a * p + j];
            sum.add(columns[j].sum, t);
            for (int d = 0; d < 3; ++d)
                arms[d].add(columns[j].arms[d], t);
        }
        for (int d = 0; d < 3; ++d)
        {
            const int j = (d + 1) % 3;
            const int k = (d + 2) % 3;
            row(d)[3 * a + d] = sum.extended_value();
            row(3 + j)[3 * a + k] = -arms[d].extended_value() / length;
            row(3 + k)[3 * a + j] = arms[d].extended_value() / length;
        }
    }

    // For C = U Σ Vᵀ the six constraints are Vᵀ z = Σ⁻¹ Uᵀ target.
    // A small map can amplify a nearly cancelled velocity by many orders
    // of magnitude on back substitution. Apply each multiplier increment
    // to the original column products, then recompute z = Tᵀ Aᵀ v.
    std::array<long double, 36> inverse;
    factor(constraints, 6, inverse);
    const auto dual = [&](std::size_t i) { return std::span(inverse).subspan(6 * i, 6); };
    // Bound an absolute correction in both site and back-transformed coordinates.
    const auto scale = std::max(1.L, std::sqrt(transform_squared));
    for (int pass = 0;; ++pass)
    {
        for (std::size_t a = 0; a < p; ++a)
        {
            for (int d = 0; d < 3; ++d)
            {
                CompensatedSum value;
                for (std::size_t j = 0; j < p; ++j)
                    value.add(columns[j].projected[d], transform[a * p + j]);
                z[3 * a + d] = value.extended_value();
            }
        }
        if (!defect.empty())
        {
            // One refinement of (QᵀQ) z = Qᵀv in the near-orthonormal
            // coordinates. The residual error is quadratic in the defect.
            const auto previous = z;
            for (std::size_t a = 0; a < p; ++a)
            {
                for (int d = 0; d < 3; ++d)
                {
                    long double correction = 0;
                    for (std::size_t j = 0; j < p; ++j)
                        correction += defect[a * p + j] * previous[3 * j + d];
                    z[3 * a + d] += correction;
                }
            }
        }
        std::array<long double, 6> error{};
        std::array<long double, 6> multiplier{};
        for (int i = 0; i < 6; ++i)
        {
            error[i] = dot(dual(i), target) - dot(row(i), z);
            for (int j = 0; j < 6; ++j)
                multiplier[j] += dual(i)[j] * error[i];
        }
        const auto tolerance = 32 * std::numeric_limits<long double>::epsilon();
        if (std::sqrt(dot(error, error)) <= tolerance * std::max(1 / scale, std::sqrt(dot(z, z))))
            break;
        if (pass == 64)
            throw std::invalid_argument("Unresolved site rate correction");
        for (auto& col : columns)
        {
            for (int d = 0; d < 3; ++d)
            {
                const int j = (d + 1) % 3;
                const int k = (d + 2) % 3;
                col.projected[d].add(col.sum, multiplier[d]);
                col.projected[k].add(col.arms[d], -multiplier[3 + j] / length);
                col.projected[j].add(col.arms[d], multiplier[3 + k] / length);
            }
        }
    }
    return z;
}

void check_site_rates(std::span<const double> weights, std::span<const double> modes, std::span<const Vec3> restored,
                      std::span<const Vec3> positions, std::span<const Vec3> velocities, double atom_mass,
                      std::span<const Vec3> rates)
{
    const auto n = restored.size();
    const auto m = weights.size() / n;
    const auto r = modes.size() / n;
    const auto p = rates.size();
    // The rounded, reconstructed site field must still balance at the physical origin.
    Balance original;
    Balance fitted;
    CompensatedSum split;
    for (std::size_t i = 0; i < n; ++i)
    {
        Vec3 velocity;
        for (int d = 0; d < 3; ++d)
        {
            double nodal = 0;
            double modal = 0;
            for (std::size_t j = 0; j < m; ++j)
                nodal += rounded_product(rates[j][d], weights[i * m + j]);
            for (std::size_t k = 0; k < r; ++k)
                modal += rounded_product(rates[m + k][d], modes[k * n + i]);
            velocity[d] = nodal + modal;
            if (r)
            {
                split.add_product(velocity[d], velocity[d]);
                split.add_product(-nodal, nodal);
            }
        }
        original.accumulate_site(positions[i], velocities[i], atom_mass);
        fitted.accumulate_site(restored[i], velocity, atom_mass);
    }
    fitted.check(original);
    // A basis that meets the geometric tolerances can still exchange
    // appreciable kinetic energy between the two sets of rates.
    for (std::size_t k = m; k < p; ++k)
    {
        for (int d = 0; d < 3; ++d)
            split.add_product(-rates[k][d], rates[k][d]);
    }
    if (!(std::abs(split.extended_value()) < 1e-12L))
        throw std::invalid_argument("Unresolved site velocity kinetic split");
}

} // namespace

std::vector<Vec3> fit_site_rates(std::span<const double> weights, std::span<const double> modes,
                                 std::span<const Vec3> reference, std::span<const Vec3> restored,
                                 std::span<const Vec3> positions, std::span<const Vec3> velocities, double atom_mass)
{
    auto basis = site_basis(weights, modes, reference, restored, positions, velocities, atom_mass);
    const auto n = reference.size();
    const auto m = weights.size() / n;
    const auto p = basis.size() / n;

    // [H B] T = Q. Site velocities are Q z, with unit weight on every
    // site. The common mass cancels from both sides of the constraints.
    const auto map_squared = dot(basis, basis);
    std::vector<long double> transform(p * p);
    factor(basis, p, transform);
    const auto transform_squared = dot(transform, transform);
    const auto weight = [&](std::size_t i, std::size_t a) {
        return a < m ? weights[i * m + a] : modes[(a - m) * n + i];
    };

    // Reapplying T to the original columns can lose orthogonality by
    // O(ε κ), then back substitution amplifies that error by κ again.
    // When the Frobenius bound reaches double precision, compute the
    // defect of the actual Q = A T, with products retained across cancellation.
    std::vector<long double> defect;
    if (map_squared * transform_squared * std::numeric_limits<long double>::epsilon() >
        std::numeric_limits<double>::epsilon())
    {
        defect.resize(p * p);
        const auto column = [&](std::size_t j) { return std::span(basis).subspan(j * n, n); };
        for (std::size_t a = 0; a < p; ++a)
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                CompensatedSum entry;
                for (std::size_t j = 0; j < p; ++j)
                    entry.add_product(weight(i, j), transform[a * p + j]);
                column(a)[i] = entry.extended_value();
            }
            for (std::size_t j = 0; j <= a; ++j)
                defect[a * p + j] = defect[j * p + a] = (a == j ? 1 : 0) - dot(column(a), column(j));
        }
    }
    std::array<long double, 3> center{};
    long double length = 0;
    for (int d = 0; d < 3; ++d)
    {
        long double low = 0;
        long double high = 0;
        long double first = reference[0][d];
        long double last = first;
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto offset = static_cast<long double>(restored[i][d]) - restored[0][d];
            center[d] += offset;
            low = std::min(low, offset);
            high = std::max(high, offset);
            first = std::min(first, static_cast<long double>(reference[i][d]));
            last = std::max(last, static_cast<long double>(reference[i][d]));
        }
        center[d] /= n;
        length = std::max({length, high - low, last - first});
    }
    if (!(length > 0 && std::isfinite(length)))
        throw std::invalid_argument("Unresolved site extent");

    // Sum the four site moments of each original column before changing
    // basis. Signed weights can have exactly zero resultant and first
    // moment. Summing rounded columns of Q may make that zero map appear
    // to have six independent constraints.
    std::vector<SiteColumn> columns(p);
    for (std::size_t a = 0; a < p; ++a)
    {
        auto& col = columns[a];
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto h = weight(i, a);
            col.sum.add(h);
            for (int d = 0; d < 3; ++d)
            {
                col.arms[d].add_product(h, restored[i][d]);
                col.projected[d].add_product(h, velocities[i][d]);
            }
        }
        for (int d = 0; d < 3; ++d)
        {
            col.arms[d].add(col.sum, -restored[0][d]);
            col.arms[d].add(col.sum, -center[d]);
        }
    }

    // Use the original snapshot for the target. Accumulate before
    // shifting the origin so a small resultant survives cancellation
    // even when the six constraints share a very small common scale.
    std::array<CompensatedSum, 6> sums;
    for (std::size_t i = 0; i < n; ++i)
    {
        for (int d = 0; d < 3; ++d)
        {
            const int j = (d + 1) % 3;
            const int k = (d + 2) % 3;
            sums[d].add(velocities[i][d]);
            sums[3 + j].add_product(-positions[i][d], velocities[i][k]);
            sums[3 + k].add_product(positions[i][d], velocities[i][j]);
        }
    }
    for (int d = 0; d < 3; ++d)
    {
        const int j = (d + 1) % 3;
        const int k = (d + 2) % 3;
        sums[3 + j].add(sums[k], restored[0][d]);
        sums[3 + j].add(sums[k], center[d]);
        sums[3 + k].add(sums[j], -restored[0][d]);
        sums[3 + k].add(sums[j], -center[d]);
    }
    std::array<long double, 6> target{};
    for (int d = 0; d < 3; ++d)
    {
        target[d] = sums[d].extended_value();
        target[3 + d] = sums[3 + d].extended_value() / length;
    }

    const auto z = constrained_site_rates(columns, transform, defect, target, length, transform_squared);
    std::vector<Vec3> rates(p);
    for (std::size_t j = 0; j < p; ++j)
    {
        for (int d = 0; d < 3; ++d)
        {
            long double value = 0;
            for (std::size_t k = 0; k < p; ++k)
                value += transform[k * p + j] * z[3 * k + d];
            rates[j][d] = checked(value);
        }
    }

    check_site_rates(weights, modes, restored, positions, velocities, atom_mass, rates);
    return rates;
}

SiteFit::SiteFit(std::span<const double> weights, std::span<const Vec3> reference, std::span<const Vec3> nodes,
                 std::span<const double> mass, double atom_mass)
    : atom_mass_(atom_mass)
{
    const auto n = reference.size();
    const auto m = nodes.size();
    if (m < 3 || n < m || n > (1u << 20) / m || weights.size() != n * m || mass.size() != m)
        throw std::invalid_argument("SiteFit: invalid or oversized site map");
    if (!(atom_mass > 0 && std::isfinite(atom_mass)) ||
        !std::ranges::all_of(mass, [](double x) { return x > 0 && std::isfinite(x); }) ||
        !std::ranges::all_of(reference, finite) || !std::ranges::all_of(nodes, finite))
        throw std::invalid_argument("SiteFit: expected finite references and positive masses");

    reference_.assign(reference.begin(), reference.end());
    nodes_.assign(nodes.begin(), nodes.end());
    mass_.assign(mass.begin(), mass.end());
    fixed_.assign(n, true);
    basis_.resize(n * m);
    transform_.resize(m * m);
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < m; ++j)
        {
            const double h = weights[i * m + j];
            if (!std::isfinite(h))
                throw std::invalid_argument("SiteFit: nonfinite site weight");
            if (h != 0)
                fixed_[i] = false;
            basis_[j * n + i] = h;
        }
    }
    factor(basis_, m, transform_);
    constraints_.resize(std::size_t{6} * 3 * m);
    modes_.resize(3 * m);
    displacement_.resize(m);
    velocity_.resize(m);
}

void SiteFit::fit(std::span<const Vec3> positions, std::span<const Vec3> velocities, std::span<Vec3> displacement,
                  std::span<Vec3> velocity)
{
    const auto n = reference_.size();
    const auto m = nodes_.size();
    const std::less<> before;
    if (positions.size() != n || velocities.size() != n || displacement.size() != m || velocity.size() != m ||
        (before(displacement.data(), velocity.data() + m) && before(velocity.data(), displacement.data() + m)))
        throw std::invalid_argument("SiteFit: expected one vector per site and disjoint nodal outputs");
    for (std::size_t i = 0; i < n; ++i)
    {
        if (!finite(positions[i]) || !finite(velocities[i]))
            throw std::invalid_argument("SiteFit: nonfinite snapshot");
        if (fixed_[i])
        {
            for (int d = 0; d < 3; ++d)
            {
                if (positions[i][d] != reference_[i][d] || velocities[i][d] != 0)
                    throw std::invalid_argument("SiteFit: moving clamped site");
            }
        }
    }

    // H T = Q, with transposes of Q and T stored by row. In the z coordinates
    // (nodal field T z), minimizing the site error is projection onto Q.
    for (bool speed : {false, true})
    {
        std::ranges::fill(modes_, 0);
        for (std::size_t k = 0; k < m; ++k)
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                for (int d = 0; d < 3; ++d)
                {
                    const long double value =
                        speed ? velocities[i][d] : static_cast<long double>(positions[i][d]) - reference_[i][d];
                    modes_[3 * k + d] += basis_[k * n + i] * value;
                }
            }
        }
        if (speed)
            constrain(positions, velocities);
        auto& field = speed ? velocity_ : displacement_;
        for (std::size_t j = 0; j < m; ++j)
        {
            for (int d = 0; d < 3; ++d)
            {
                long double value = 0;
                for (std::size_t k = 0; k < m; ++k)
                    value += transform_[k * m + j] * modes_[3 * k + d];
                field[j][d] = checked(value);
            }
        }
    }

    Balance atoms;
    Balance nodes;
    for (std::size_t i = 0; i < n; ++i)
        atoms.accumulate(positions[i], Vec3::zeros(), velocities[i], atom_mass_);
    for (std::size_t j = 0; j < m; ++j)
        nodes.accumulate(nodes_[j], displacement_[j], velocity_[j], mass_[j]);
    nodes.check(atoms);
    std::ranges::copy(displacement_, displacement.begin());
    std::ranges::copy(velocity_, velocity.begin());
}

// Nondimensionalize both sets of moment arms about the same deformed centroid.
// Difference the reference and displacement components before adding them.
void SiteFit::constrain(std::span<const Vec3> positions, std::span<const Vec3> velocities)
{
    const auto m = nodes_.size();
    const auto relative = [&](std::size_t j, int d) {
        return (static_cast<long double>(nodes_[j][d]) - nodes_[0][d]) +
               (static_cast<long double>(displacement_[j][d]) - displacement_[0][d]);
    };
    std::array<long double, 3> center{};
    long double length = 0;
    for (int d = 0; d < 3; ++d)
    {
        long double low = 0;
        long double high = 0;
        long double first = nodes_[0][d];
        long double last = first;
        for (std::size_t j = 0; j < m; ++j)
        {
            const auto y = relative(j, d);
            center[d] += y;
            low = std::min(low, y);
            high = std::max(high, y);
            first = std::min(first, static_cast<long double>(nodes_[j][d]));
            last = std::max(last, static_cast<long double>(nodes_[j][d]));
        }
        center[d] /= m;
        length = std::max({length, high - low, last - first});
    }
    if (!(length > 0 && std::isfinite(length)))
        throw std::invalid_argument("SiteFit: unresolved nodal extent");

    std::array<long double, 6> target{};
    for (std::size_t i = 0; i < positions.size(); ++i)
    {
        for (int d = 0; d < 3; ++d)
        {
            const auto arm =
                ((static_cast<long double>(positions[i][d]) - nodes_[0][d]) - displacement_[0][d] - center[d]) / length;
            target[d] += velocities[i][d];
            const int j = (d + 1) % 3;
            const int k = (d + 2) % 3;
            target[3 + j] -= arm * velocities[i][k];
            target[3 + k] += arm * velocities[i][j];
        }
    }

    const auto row = [&](std::size_t i) { return std::span(constraints_).subspan(i * 3 * m, 3 * m); };
    std::ranges::fill(constraints_, 0);
    for (std::size_t k = 0; k < m; ++k)
    {
        for (std::size_t a = 0; a < m; ++a)
        {
            const auto weight = transform_[k * m + a] * mass_[a] / atom_mass_;
            for (int d = 0; d < 3; ++d)
            {
                const auto arm = weight * ((relative(a, d) - center[d]) / length);
                const int i = (d + 1) % 3;
                const int j = (d + 2) % 3;
                row(d)[3 * k + d] += weight;
                row(3 + i)[3 * k + j] -= arm;
                row(3 + j)[3 * k + i] += arm;
            }
        }
    }

    // Minimum-norm correction C⁺(target − C z) in the orthonormal coordinates.
    for (std::size_t i = 0; i < 6; ++i)
        target[i] -= dot(row(i), modes_);
    std::array<long double, 36> inverse;
    factor(constraints_, 6, inverse);
    for (std::size_t i = 0; i < 6; ++i)
    {
        const auto alpha = dot(std::span(inverse).subspan(6 * i, 6), target);
        for (std::size_t j = 0; j < modes_.size(); ++j)
            modes_[j] += alpha * row(i)[j];
    }
}

} // namespace ATV::cpu::multiscale::internal
