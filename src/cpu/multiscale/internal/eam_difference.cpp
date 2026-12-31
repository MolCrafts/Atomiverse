/// @file cpu/multiscale/internal/eam_difference.cpp
#include "atomiverse/cpu/multiscale/internal/eam_difference.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "compensated_sum.h"
#include "eam_switch.h"

namespace ATV::cpu::multiscale::internal
{
namespace
{

int site_count(std::size_t lower, int upper, int capacity)
{
    if (lower < 2 || lower > 4095 || upper < 1 || upper > 4096 - static_cast<int>(lower) || capacity < 1)
    {
        throw std::invalid_argument("EAMDifference: expected at least two lower sites, one upper site, at most 4096 "
                                    "sites and positive bond capacity");
    }
    return static_cast<int>(lower) + upper;
}

// Dekker's split requires round-to-nearest and 64 actual binary significand bits.
// A reduced arithmetic precision can differ from the storage format.
bool split_products()
{
#if defined(FE_TONEAREST) && !defined(__FAST_MATH__) && !defined(__ASSOCIATIVE_MATH__) &&                              \
    (!defined(__FINITE_MATH_ONLY__) || __FINITE_MATH_ONLY__ == 0)
    using Float = std::numeric_limits<long double>;
    if constexpr (Float::radix == 2 && Float::digits == 64 && Float::min_exponent <= -1021 &&
                  Float::max_exponent >= 1024)
    {
        if (std::fegetround() != FE_TONEAREST)
            return false;
        // A precision probe can itself raise inexact under reduced precision.
        std::fenv_t saved;
        if (std::feholdexcept(&saved) != 0)
            return false;
        const volatile long double one = 1;
        const volatile long double probe = one + Float::epsilon();
        if (std::fesetenv(&saved) != 0)
            throw std::runtime_error("EAMDifference: could not restore the floating-point environment");
        return probe != one;
    }
#endif
    return false;
}

void bond_product(CompensatedSum& sum, long double a, long double b, bool split)
{
    // This window keeps both the splitter and every nonzero partial product normal.
    if (a == 0 || b == 0)
        return;
    const auto bounded = [](long double x) {
        return std::isfinite(x) && std::abs(x) >= 0x1p-256L && std::abs(x) <= 0x1p256L;
    };
    if (!split || !bounded(a) || !bounded(b))
    {
        sum.add_product(a, b);
        return;
    }

    // Split into two 32-bit parts (Dekker, Numer. Math. 18, 224, 1971).
    // Split the scaled mantissa without raising inexact for an exact product.
    const auto high = [](long double x) {
        int exponent{};
        const long double scaled = std::frexp(x, &exponent) * 0x1p32L;
        long double integer{};
        const long double fraction = std::modf(scaled, &integer);
        if (std::abs(fraction) > .5L)
            integer += std::copysign(1.L, fraction);
        return std::ldexp(integer, exponent - 32);
    };
    const long double ah = high(a);
    const long double al = a - ah;
    const long double bh = high(b);
    const long double bl = b - bh;
    const volatile long double product = a * b;
    const long double error = ((product - ah * bh) - al * bh) - ah * bl;
    sum.add(al * bl - error);
    sum.add(product);
}

} // namespace

EAMDifference::EAMDifference(EAMPotential potential, std::span<const Vec3> reference, int upper_count, double cutoff,
                             double width, int capacity, Preload rule)
    : full_(potential, site_count(reference.size(), upper_count, capacity), cutoff, width),
      lower_(potential, static_cast<int>(reference.size()), cutoff, width), potential_(potential), cutoff_(cutoff),
      width_(width), cutoff_squared_(cutoff * cutoff), shift_(potential.phi(cutoff)), change_(reference.size()),
      rule_(rule), reference_(reference.begin(), reference.end()), preload_(reference.size()),
      positions_(reference.size() + upper_count), weights_(positions_.size(), 1.), sites_(positions_.size()),
      isolated_(reference.size())
{
    if (rule != Preload::Linear && rule != Preload::Objective)
        throw std::invalid_argument("EAMDifference: unknown preload rule");
    const int count = static_cast<int>(positions_.size());
    pairs_.resize(std::min(capacity, count * (count - 1) / 2));
    const auto fixed = bonds(reference_);
    reference_energy_ = lower_.evaluate(fixed, std::span(weights_).first(reference.size()), isolated_).energy;
    if (rule == Preload::Linear)
    {
        for (std::size_t i = 0; i < reference.size(); ++i)
            preload_[i] = isolated_[i].force;
        return;
    }

    // Freeze (dE/dr)/r on isolated reference bonds. The current list can lose or gain bonds.
    reference_bonds_.resize(reference.size());
    for (const auto& [i, j, delta] : fixed)
    {
        const double r = std::sqrt(delta.norm_squared());
        const auto [w, dw] = switching(cutoff_ - r, width_);
        const double pair = w * potential_.dphi(r) + dw * (potential_.phi(r) - shift_);
        const double density = w * potential_.df(r) + dw * potential_.f(r);
        const double slope =
            pair + (potential_.dF(isolated_[i].density) + potential_.dF(isolated_[j].density)) * density;
        const double alpha = slope / r;
        if (!std::isfinite(alpha) || (alpha == 0 && slope != 0))
            throw std::invalid_argument("EAMDifference: unrepresentable reference bond coefficient");
        reference_bonds_[i].push_back({j, alpha});
        reference_bonds_[j].push_back({i, alpha});
    }
}

std::vector<double> EAMDifference::slow_stiffness(std::span<const double> weights, std::size_t nodes) const
{
    auto stiffness = projected_stiffness(potential_, reference_, weights, nodes, cutoff_, width_);
    if (rule_ == Preload::Linear)
        return stiffness;

    // Each reference bond contributes alpha BᵀB to the preload in each axis,
    // B = H_j - H_i. Use the stored coefficient even if the current bond has broken.
    std::vector<CompensatedSum> geometric(nodes * (nodes + 1) / 2);
    std::vector<long double> jump(nodes);
    for (std::size_t i = 0; i < reference_bonds_.size(); ++i)
    {
        for (const auto& [j, alpha] : reference_bonds_[i])
        {
            if (static_cast<std::size_t>(j) <= i || alpha == 0)
                continue;
            for (std::size_t a = 0; a < nodes; ++a)
                jump[a] = static_cast<long double>(weights[j * nodes + a]) - weights[i * nodes + a];
            for (std::size_t a = 0; a < nodes; ++a)
            {
                if (jump[a] == 0.0)
                    continue;
                CompensatedSum scaled;
                scaled.add_product(alpha, jump[a]);
                for (std::size_t b = 0; b <= a; ++b)
                {
                    if (jump[b] != 0.0)
                        geometric[a * (a + 1) / 2 + b].add(scaled, jump[b]);
                }
            }
        }
    }

    const auto size = 3 * nodes;
    for (std::size_t a = 0; a < nodes; ++a)
    {
        for (std::size_t b = 0; b <= a; ++b)
        {
            for (int d = 0; d < 3; ++d)
            {
                const auto row = 3 * a + d;
                const auto column = 3 * b + d;
                CompensatedSum entry;
                entry.add(stiffness[row * size + column]);
                entry.add(geometric[a * (a + 1) / 2 + b], -1);
                stiffness[row * size + column] = stiffness[column * size + row] = entry.value();
            }
        }
    }
    return stiffness;
}

void EAMDifference::objective(std::span<const Vec3> displacement, CompensatedSum& work, CompensatedSum& geometric)
{
    const bool split = split_products();
    // -work + geometric = sum alpha (|R + delta|² - |R|²) / 2. Keep both terms
    // for the initial heat balance, but combine forces per bond before adding cross forces.
    for (int i = 0; i < static_cast<int>(reference_bonds_.size()); ++i)
    {
        // Gather by endpoint so opposing repulsions cannot erase a weaker bond between them.
        std::array<CompensatedSum, 3> force;
        for (const auto& [j, alpha] : reference_bonds_[i])
        {
            CompensatedSum projection;
            CompensatedSum square;
            for (int d = 0; d < 3; ++d)
            {
                const long double base = static_cast<long double>(reference_[j][d]) - reference_[i][d];
                const long double delta = static_cast<long double>(displacement[j][d]) - displacement[i][d];
                bond_product(force[d], alpha, base, split);
                bond_product(force[d], alpha, delta, split);
                if (i < j)
                {
                    bond_product(projection, base, delta, split);
                    bond_product(square, delta, delta, split);
                }
            }
            if (i < j)
            {
                work.add(projection, -alpha);
                geometric.add(square, .5L * alpha);
            }
        }
        for (int d = 0; d < 3; ++d)
            preload_[i][d] = force[d].value();
    }
}

std::span<SiteBond> EAMDifference::bonds(std::span<const Vec3> positions)
{
    const int count = static_cast<int>(positions.size());
    std::size_t size = 0;
    for (int i = 0; i < count; ++i)
    {
        for (int j = i + 1; j < count; ++j)
        {
            const Vec3 delta = positions[j] - positions[i];
            const double r2 = delta.norm_squared();
            if (!(r2 > 0) || !std::isfinite(r2))
                throw std::invalid_argument("EAMDifference: expected finite positive squared site distances");
            if (r2 >= cutoff_squared_)
                continue;
            if (size == pairs_.size())
                throw std::invalid_argument("EAMDifference: insufficient bond capacity");
            pairs_[size++] = {i, j, delta};
        }
    }
    return std::span(pairs_).first(size);
}

RemapPotential EAMDifference::remap(std::span<const Vec3> original, std::span<const Vec3> displacement,
                                    std::span<const Vec3> upper)
{
    const auto n = reference_.size();
    if (original.size() != n || displacement.size() != n || upper.size() != positions_.size() - n)
        throw std::invalid_argument("EAMDifference: expected two lower fields and unchanged upper positions");
    std::ranges::copy(original, positions_.begin());
    std::ranges::copy(upper, std::span(positions_).subspan(n).begin());
    const double before = full_.evaluate(bonds(positions_), weights_, sites_).energy;

    CompensatedSum work;
    CompensatedSum geometric;
    for (std::size_t i = 0; i < n; ++i)
        positions_[i] = reference_[i] + displacement[i];
    if (rule_ == Preload::Objective)
    {
        objective(displacement, work, geometric);
    }
    else
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            for (int d = 0; d < 3; ++d)
                work.add_product(preload_[i][d], displacement[i][d]);
        }
    }
    const double mapped = full_.evaluate(bonds(positions_), weights_, sites_).energy;
    const auto lower = std::span(positions_).first(n);
    const double isolated = lower_.evaluate(bonds(lower), std::span(weights_).first(n), isolated_).energy;
    return {before, mapped, isolated, reference_energy_, work.value(), geometric.value(), rule_};
}

double EAMDifference::evaluate(std::span<const Vec3> displacement, std::span<const Vec3> upper, std::span<Vec3> forces)
{
    const auto n = reference_.size();
    if (displacement.size() != n || upper.size() != positions_.size() - n || forces.size() != positions_.size())
        throw std::invalid_argument("EAMDifference: expected one displacement or position and one force per site");

    for (std::size_t i = 0; i < n; ++i)
        positions_[i] = reference_[i] + displacement[i];
    std::ranges::copy(upper, std::span(positions_).subspan(n).begin());
    auto active = bonds(positions_);
    (void)full_.evaluate(active, weights_, sites_);

    // The upper sites retain their full energy and force. A large common lower repulsion could erase a
    // cross force before the two site totals are subtracted. Cancel that repulsion analytically instead.
    CompensatedSum energy;
    for (std::size_t i = n; i < sites_.size(); ++i)
        energy.add(sites_[i].energy);

    std::ranges::fill(change_, LowerChange{});
    std::size_t common = 0;
    for (const auto& bond : active)
    {
        const auto& [i, j, delta] = bond;
        if (i >= static_cast<int>(n))
            break;
        if (j < static_cast<int>(n))
        {
            // Stable compaction preserves the isolated cluster's sorted half list.
            pairs_[common++] = bond;
            continue;
        }
        const double r = std::sqrt(delta.norm_squared());
        const auto [w, dw] = switching(cutoff_ - r, width_);
        const double pair = potential_.phi(r) - shift_;
        energy.add_product(.5 * w, pair); // The other half belongs to the upper site.
        const double density = potential_.f(r);
        change_[i].density += w * density;
        const double slope = w * potential_.dphi(r) + dw * pair +
                             (potential_.dF(sites_[i].density) + potential_.dF(sites_[j].density)) *
                                 (w * potential_.df(r) + dw * density);
        for (int d = 0; d < 3; ++d)
            change_[i].force[d] += (delta[d] / r) * slope;
    }

    (void)lower_.evaluate(active.first(common), std::span(weights_).first(n), isolated_);
    for (std::size_t i = 0; i < n; ++i)
    {
        if (change_[i].density == 0)
            continue;
        // For isolated density A and cross density B, rationalize sqrt(A+B)-sqrt(A).
        // The same difference determines the change in embedding slope on shared bonds.
        const long double full_root = std::sqrt(static_cast<long double>(sites_[i].density));
        const long double root_change =
            change_[i].density / (full_root + std::sqrt(static_cast<long double>(isolated_[i].density)));
        energy.add_product(-potential_.eps() * potential_.c(), root_change);
        change_[i].slope = -potential_.dF(isolated_[i].density) * root_change / full_root;
    }
    for (const auto& [i, j, delta] : active.first(common))
    {
        const long double slope = change_[i].slope + change_[j].slope;
        if (slope == 0)
            continue;
        const double r = std::sqrt(delta.norm_squared());
        const auto [w, dw] = switching(cutoff_ - r, width_);
        const long double force = slope * (w * potential_.df(r) + dw * potential_.f(r));
        for (int d = 0; d < 3; ++d)
        {
            const long double component = (delta[d] / r) * force;
            change_[i].force[d] += component;
            change_[j].force[d] -= component;
        }
    }
    if (rule_ == Preload::Objective)
    {
        CompensatedSum work;
        objective(displacement, work, energy);
        energy.add(work, -1);
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        for (int d = 0; d < 3; ++d)
        {
            if (rule_ == Preload::Linear)
                energy.add_product(-preload_[i][d], displacement[i][d]);
            CompensatedSum force;
            force.add(change_[i].force[d]);
            force.add(preload_[i][d]);
            sites_[i].force[d] = force.value();
        }
    }
    const double result = energy.value();
    for (std::size_t i = 0; i < forces.size(); ++i)
        forces[i] = sites_[i].force;
    return result;
}

} // namespace ATV::cpu::multiscale::internal
